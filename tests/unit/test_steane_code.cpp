////////////////////////////////////////////////////////////
/// @file test_steane_code.cpp
/// @brief Unit tests for SteaneCode encoding, syndromes, decoding, and MWPM plumbing.
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <gtest/gtest.h>
#include <test_paths.hpp>

#include <cmath>
#include <filesystem>

namespace {

constexpr std::tuple<double, double, std::size_t> TEST_NOISE_RANGE = {1e-5, 1e-3, 3};
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

CircuitLayout BuildSingleQubitIdentityBody() {
  return {{{"I", {{0}}}}};
}

void InitializeSteaneEncoding(
    Encoding& encoding,
    Noise& noise,
    const CircuitLayout& body,
    const std::string& circuitIdentifier = "Memory(+Z)") {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  circuitLayouts[circuitIdentifier] = body;

  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;
  initObs[PauliEigenstate{{{0}, {'Z', true}}}] = {
      {PauliOperator{false, {}}, circuitIdentifier}};

  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  logicalQubits[circuitIdentifier] = {{0}};

  std::unordered_map<std::string, int> circuitInfo;
  circuitInfo[circuitIdentifier] = 1;

  encoding().Initialize(
      circuitLayouts,
      initObs,
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
}

void InitializeSteaneDecoding(
    Encoding& encoding,
    Noise& noise,
    Decoding& decoding,
    const std::string& circuitId = "Memory(+Z)") {
  if (!encoding().CheckDecoderSupport(decoding.GetDecoderIdentifiers())) {
    return;
  }
  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
  decoding.Initialize(faultEvents, noise);
}

std::size_t CountMzMeasurements(
    const CircuitLayout& layout) {
  std::size_t measurementCount = 0;
  for (const InstructionCycle& cycle : layout) {
    const auto mzIt = cycle.find("MZ");
    if (mzIt != cycle.end()) {
      measurementCount += mzIt->second.size();
    }
  }
  return measurementCount;
}

std::size_t CountMeasurementOperations(
    const CircuitLayout& layout) {
  std::size_t measurementCount = 0;
  for (const InstructionCycle& cycle : layout) {
    for (const auto& [operation, qubits] : cycle) {
      if (!operation.empty() && operation[0] == 'M') {
        measurementCount += qubits.size();
      }
    }
  }
  return measurementCount;
}

const std::vector<std::string>& MemoryPauliEigenstates() {
  static const std::vector<std::string> eigenstates = {
      "+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  return eigenstates;
}

class SteaneBodyOnlyDecodeAccessor : public SteaneCode {
 public:
  using SteaneCode::SteaneCode;

  std::unordered_map<QubitCoordinates, std::int8_t> RunBodyOnlyNativeDecode(
      Noise& noise,
      Decoding& decoding,
      const PauliEigenstate& initialization,
      const PauliOperator& observable) {
    (void)(initialization);
    Simulator state("StabilizerState", encodedQubitCount);
    state().SetCycleIndex(1000);

    const SampledFaultConfiguration emptyFaultConfiguration;
    for (const std::vector<CircuitLayout>& encodedCycle : encodedCircuit) {
      state().Evolve(encodedCycle, emptyFaultConfiguration, noise);
    }

    const int blockId = 0;
    SetDestructiveReadoutBasisForBlock(blockId, 'Z');
    CircuitLayout measurementCircuit(1);
    for (std::size_t dataIndex = 0; dataIndex < STEANE_DATA_QUBIT_COUNT; ++dataIndex) {
      measurementCircuit.back()["MZ"].push_back({
          static_cast<std::uint16_t>(dataIndex),
          static_cast<std::uint16_t>(blockId)});
    }
    state().Evolve({measurementCircuit});

    return DecodeLogicalRegisters(decoding, state, observable).at(NATIVE_DECODER_IDENTIFIER);
  }
};

class SteaneExactObservableAccessor : public SteaneCode {
 public:
  using SteaneCode::SteaneCode;

  const std::vector<std::vector<CircuitLayout>>& IdealObservableCircuits(
      const PauliEigenstate& initialization,
      const PauliOperator& observable) const {
    return encodedIdealObservableCircuits.at({initialization, observable});
  }

  double RunExactIdealObservableWithPhysicalError(
      Noise& noise,
      Decoding& decoding,
      const PauliEigenstate& initialization,
      const PauliOperator& observable,
      const std::string& errorOperation,
      const QubitCoordinates& errorQubit,
      const std::string& simulatorIdentifier) {
    (void)(simulatorIdentifier);
    Simulator state = encodedIdealInitalizationStates.at(initialization);

    const SampledFaultConfiguration emptyFaultConfiguration;
    for (const std::vector<CircuitLayout>& encodedCycle : encodedCircuit) {
      state().Evolve(encodedCycle, emptyFaultConfiguration, noise);
    }

    if (!errorOperation.empty()) {
      CircuitLayout errorCircuit(1);
      errorCircuit.back()[errorOperation].push_back(errorQubit);
      state().Evolve({errorCircuit});
    }

    const auto expectations = DecodeObservableExpectations(
        decoding,
        state,
        initialization,
        observable);
    const double expectation = expectations.at(NATIVE_DECODER_IDENTIFIER);
    if (observable.second.empty()) {
      return expectation;
    }
    const int eigenspaceSign = observable.first ? -1 : 1;
    return std::abs(1.0 + eigenspaceSign * expectation) / 2.0;
  }

  bool RunNoisyObservableRecordsMeasurement(
      Noise& noise,
      const PauliEigenstate& initialization) {
    Simulator state = encodedIdealInitalizationStates.at(initialization);
    const SampledFaultConfiguration emptyFaultConfiguration;
    for (const std::vector<CircuitLayout>& encodedCycle : encodedCircuit) {
      state().Evolve(encodedCycle, emptyFaultConfiguration, noise);
    }
    return !state().GetMeasurementRegister().empty();
  }
};

double RunSteaneUnitaryMemoryExpectation(
    const std::string& simulatorIdentifier) {
  constexpr double coherentInfidelity = 1e-2;
  const std::string circuitId = "Memory(+X|+Y)";
  Memory memory(
      circuitId,
      "Unitary(Z)[CodeCapacity]",
      {coherentInfidelity, coherentInfidelity, 1},
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {NATIVE_DECODER_IDENTIFIER},
      simulatorIdentifier,
      true);
  const auto results = memory.Run(simulatorIdentifier);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).trialExpectation;
}

}  // namespace

class SteaneCodeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    savedLogging_ = LOGGING;
    LOGGING = Logging::NONE;
  }

  void TearDown() override {
    LOGGING = savedLogging_;
  }

 private:
  Logging savedLogging_ = Logging::INFO;
};

TEST_F(SteaneCodeTest, ConstructSteaneEncoding) {
  EXPECT_NO_THROW({ Encoding encoding("SteaneCode(1|1)", "StabilizerState"); });
}

TEST_F(SteaneCodeTest, EncodingIdentifierIncludesNormalizedArguments) {
  Encoding encoding("SteaneCode", "StabilizerState");
  EXPECT_EQ(encoding().GetEncodingIdentifier(), "SteaneCode(1|3)");
  EXPECT_EQ(encoding().GetEncodingIdentifier(true), "SteaneCode_1_3_");
}

TEST_F(SteaneCodeTest, InitializeEncodedPipeline) {
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  EXPECT_NO_THROW({
    InitializeSteaneEncoding(encoding, noise, BuildSingleQubitIdentityBody());
  });
}

TEST_F(SteaneCodeTest, IdealInitializationYieldsUnitFidelity) {
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  InitializeSteaneEncoding(encoding, noise, BuildSingleQubitIdentityBody());

  Decoding decoding({"Native"});
  const auto results = encoding().Run(noise, decoding);
  ASSERT_TRUE(results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  ASSERT_TRUE(results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains("Memory(+Z)"));
  EXPECT_DOUBLE_EQ(results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("Memory(+Z)").trialExpectation, 1.0);
}

TEST_F(SteaneCodeTest, IdealObservableCircuitsAppendMeasurementsOnlyForEmptyObservable) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator emptyObservable{false, {}};
  const PauliOperator zObservable{false, {{{0}, 'Z'}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildSingleQubitIdentityBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initObs = {{initialization, {{emptyObservable, circuitId}, {zObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  SteaneExactObservableAccessor steane("1|1", "StabilizerState");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");

  const auto& emptyIdealCircuits = steane.IdealObservableCircuits(initialization, emptyObservable);
  ASSERT_EQ(emptyIdealCircuits.size(), 1U);
  ASSERT_EQ(emptyIdealCircuits.front().size(), 1U);
  EXPECT_GT(CountMeasurementOperations(emptyIdealCircuits.front().front()), 0)
      << "Empty ideal observables should measure in the initialization basis for sample fidelity.";

  const auto& zIdealCircuits = steane.IdealObservableCircuits(initialization, zObservable);
  ASSERT_EQ(zIdealCircuits.size(), 1U);
  ASSERT_EQ(zIdealCircuits.front().size(), 1U);
  EXPECT_EQ(CountMeasurementOperations(zIdealCircuits.front().front()), 0)
      << "Non-empty ideal observables should remain exact Pauli-expectation peeks.";
}

TEST_F(SteaneCodeTest, EmptyIdealObservableCorrectsResidualSinglePauliBeforePeeking) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator emptyObservable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildSingleQubitIdentityBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initObs = {{initialization, {{emptyObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  SteaneExactObservableAccessor steane("1|1", "StabilizerState");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});

  const double fidelity = steane.RunExactIdealObservableWithPhysicalError(
      noise,
      decoding,
      initialization,
      emptyObservable,
      "X",
      {0, 0},
      "StabilizerState");
  EXPECT_NEAR(fidelity, 1.0, 1e-12);
}

TEST_F(SteaneCodeTest, NonemptyIdealObservableCorrectsResidualSinglePauliBeforePeeking) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator zObservable{false, {{{0}, 'Z'}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildSingleQubitIdentityBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initObs = {{initialization, {{zObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  SteaneExactObservableAccessor steane("1|1", "StabilizerState");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});

  const double projectedExpectation = steane.RunExactIdealObservableWithPhysicalError(
      noise,
      decoding,
      initialization,
      zObservable,
      "X",
      {0, 0},
      "StabilizerState");
  EXPECT_NEAR(projectedExpectation, 1.0, 1e-12);
}

TEST_F(SteaneCodeTest, CoherentUnitaryIdealObservableReturnsFractionalExactExpectation) {
  const double stateVectorExpectation = RunSteaneUnitaryMemoryExpectation("StateVector");
  const double densityMatrixExpectation = RunSteaneUnitaryMemoryExpectation("DensityMatrix");

  EXPECT_TRUE(std::isfinite(stateVectorExpectation));
  EXPECT_TRUE(std::isfinite(densityMatrixExpectation));
  EXPECT_GT(stateVectorExpectation, 0.0);
  EXPECT_LT(stateVectorExpectation, 1.0);
  EXPECT_GT(densityMatrixExpectation, 0.0);
  EXPECT_LT(densityMatrixExpectation, 1.0);
  EXPECT_NEAR(stateVectorExpectation, densityMatrixExpectation, 1e-10);
}

TEST_F(SteaneCodeTest, NoisyObservablePathStillRecordsDestructiveMeasurements) {
  const std::string circuitId = "NoisyObservable(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator zObservable{false, {{{0}, 'Z'}}};
  const CircuitLayout noisyReadoutCircuit = {
      {{"I", {{0}}}},
      {{"MZ", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, noisyReadoutCircuit}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initObs = {{initialization, {{zObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  SteaneExactObservableAccessor steane("1|1", "StabilizerState");
  steane.Initialize(circuitLayouts, initObs, noise, false, true, "StabilizerState");

  EXPECT_TRUE(steane.RunNoisyObservableRecordsMeasurement(noise, initialization));
}

TEST_F(SteaneCodeTest, NativeMeasuredBodyDecodeToleratesMissingInitializationMeasurements) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildSingleQubitIdentityBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initObs = {{initialization, {{observable, circuitId}}}};

  Noise noise("Depolarizing[Phenomenological]", TEST_NOISE_RANGE);
  SteaneBodyOnlyDecodeAccessor steane("1|1", "StabilizerState");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto logicalRegister =
      steane.RunBodyOnlyNativeDecode(noise, decoding, initialization, observable);

  const QubitCoordinates logicalQubit{0};
  ASSERT_TRUE(logicalRegister.contains(logicalQubit));
  EXPECT_EQ(std::abs(logicalRegister.at(logicalQubit)), 1);
}

TEST_F(SteaneCodeTest, SyndromeScheduleUsesZThenXOrdering) {
  Encoding encoding("SteaneCode(1|3)", "StabilizerState");
  Noise noise("Depolarizing[GateLevel]", TEST_NOISE_RANGE);
  InitializeSteaneEncoding(encoding, noise, {{{"H", {{0}}}}});

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  ASSERT_FALSE(encodedCircuit.empty());
  ASSERT_FALSE(encodedCircuit[0].empty());

  const CircuitLayout& firstOperation = encodedCircuit[0].front();
  const std::size_t totalMz = CountMzMeasurements(firstOperation);

  bool seenZCheck = false;
  bool seenXCheck = false;
  for (const InstructionCycle& cycle : firstOperation) {
    if (cycle.contains("H") && cycle.at("H").size() == 4) {
      if (!seenZCheck) {
        seenZCheck = true;
      } else if (!seenXCheck) {
        seenXCheck = true;
      }
    }
  }

  EXPECT_TRUE(seenZCheck);
  EXPECT_TRUE(seenXCheck);
  EXPECT_EQ(totalMz, 72);
}

TEST_F(SteaneCodeTest, GateLevelMemoryPauliComponentsExposeAppendixFaultLocationCount) {
  constexpr int expectedFaultLocations = 223;

  for (const std::string& eigenstate : MemoryPauliEigenstates()) {
    Memory memory(
        "Memory(" + eigenstate + ")",
        "Depolarizing[GateLevel]",
        TEST_NOISE_RANGE,
        DEFAULT_PHYSICAL_METRIC,
        "SteaneCode(1|3)",
        {"Native"},
        "StabilizerState",
        true);
    EXPECT_EQ(memory.noise.localization().GetFaultLocationCount(), expectedFaultLocations)
        << "Unexpected Steane gate-level fault count for Memory(" << eigenstate << ")";
  }

  Memory averagedMemory(
      "Memory(AVG)",
      "Depolarizing[GateLevel]",
      TEST_NOISE_RANGE,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      true);
  EXPECT_EQ(averagedMemory.noise.localization().GetFaultLocationCount(), expectedFaultLocations);

  const auto& idealExpectations = averagedMemory.GetIdealCircuitObservableExpectation();
  ASSERT_EQ(idealExpectations.size(), MemoryPauliEigenstates().size());
  for (const std::string& eigenstate : MemoryPauliEigenstates()) {
    const std::string circuitId = "Memory(" + eigenstate + ")";
    ASSERT_TRUE(idealExpectations.contains(circuitId));
    EXPECT_DOUBLE_EQ(idealExpectations.at(circuitId), 1.0);
  }
}

TEST_F(SteaneCodeTest, MwpmInitializesFromFaultOutcomes) {
  ApplyTestPathRedirects();
  constexpr const char* circuitIdentifier =
      "AffineBranchAggregationTest";
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise("Depolarizing[Phenomenological]", TEST_NOISE_RANGE);
  InitializeSteaneEncoding(
      encoding,
      noise,
      BuildSingleQubitIdentityBody(),
      circuitIdentifier);

  ASSERT_GT(
      noise.localization().GetEncodedLocalizedSchedule().size(),
      0U)
      << "Localization should register encoded fault sites before fault-outcome generation";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  const std::filesystem::path cachePath = BuildFaultOutcomeCachePath(
      encoding(),
      noise,
      circuitIdentifier,
      initialization,
      observable);
  std::filesystem::remove(cachePath);
  const std::vector<FaultEvent>& faultEvents =
      encoding().GetFaultOutcomes(noise, circuitIdentifier);
  ASSERT_FALSE(faultEvents.empty()) << "Expected phenomenological localized fault sites on the encoded Steane circuit";
  for (const FaultEvent& event : faultEvents) {
    double totalProbability = 0.0;
    for (std::size_t outcomeIndex = 0;
         outcomeIndex < event.outcomes.size();
         ++outcomeIndex) {
      totalProbability += event.outcomes[outcomeIndex].probability;
      EXPECT_EQ(event.outcomes[outcomeIndex].branchId, outcomeIndex);
    }
    if (totalProbability > 1e-11) {
      EXPECT_NEAR(totalProbability, 1.0, 1e-12);
    }
  }

  Decoding decoding({"MWPM"});
  EXPECT_NO_THROW({ decoding.Initialize(faultEvents, noise); });

  std::size_t outcomeColumns = 0;
  for (const FaultEvent& faultEvent : faultEvents) {
    outcomeColumns += faultEvent.outcomes.size();
  }
  EXPECT_GT(outcomeColumns, 0U);
}

TEST_F(SteaneCodeTest, DecodeObservablesIncludesMwpmDecoder) {
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise("Depolarizing[Phenomenological]", TEST_NOISE_RANGE);
  InitializeSteaneEncoding(encoding, noise, BuildSingleQubitIdentityBody());

  ASSERT_GT(
      noise.localization().GetEncodedLocalizedSchedule().size(),
      0U)
      << "Localization should register encoded fault sites before fault-outcome generation";
  Decoding decoding({"Native", "MWPM"});
  InitializeSteaneDecoding(encoding, noise, decoding);
  ASSERT_FALSE(encoding().GetFaultOutcomes(noise, "Memory(+Z)").empty())
      << "Expected phenomenological localized fault sites on the encoded Steane circuit";
  const auto results = encoding().Run(noise, decoding);

  EXPECT_TRUE(results.acceptedTrials.contains("MWPM"));
  EXPECT_TRUE(results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  EXPECT_FALSE(results.acceptedTrials.at("MWPM").empty());
}
