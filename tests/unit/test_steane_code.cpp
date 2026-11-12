////////////////////////////////////////////////////////////
/// @file test_steane_code.cpp
/// @brief Unit tests for SteaneCode encoding, syndromes, decoding, and minimum-weight perfect matching (MWPM) plumbing.
///
/// Checks Steane block construction, preparation, syndrome extraction and
/// logical correction. Native and matching-decoder cases exercise the same
/// encoded execution and diagnostic interfaces.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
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
/// @brief Total outcome probability at or below which a fault event counts as empty and is not checked for
///        normalization.
////////////////////////////////////////////////////////////
constexpr double EMPTY_EVENT_PROBABILITY_CEILING = 1e-11;

////////////////////////////////////////////////////////////
/// @brief Minimum physical metric, maximum physical metric, and resolution for Steane tests.
////////////////////////////////////////////////////////////
constexpr std::tuple<double, double, std::size_t> TEST_NOISE_RANGE = {1e-5, 1e-3, 3};

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by these tests.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Builds an identity cycle on logical qubit {0}.
///
/// @return One-cycle identity body.
////////////////////////////////////////////////////////////
static CircuitLayout TestSteaneCodeBuildSingleQubitIdentityBody() {
  return {{{"I", {{0}}}}};
}

////////////////////////////////////////////////////////////
/// @brief Initializes a Steane encoding and its localization on a memory body.
///
/// @param encoding Encoding wrapper to initialize.
/// @param noise Noise object whose localization is initialized.
/// @param body Logical circuit body.
/// @param circuitIdentifier Circuit identifier.
////////////////////////////////////////////////////////////
static void TestSteaneCodeInitializeSteaneEncoding(
    Encoding& encoding,
    Noise& noise,
    const CircuitLayout& body,
    const std::string& circuitIdentifier = "Memory(+Z)") {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  circuitLayouts[circuitIdentifier] = body;

  CircuitConfigurationMap initObs;
  initObs[PauliEigenstate{{{0}, {'Z', true}}}] = {{PauliOperator{false, {}}, circuitIdentifier}};

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Initializes the decoder from the Steane encoding's geometry and fault outcomes.
///
/// @param encoding Encoding wrapper that supplies the fault outcomes.
/// @param noise Noise object used to compute the fault outcomes.
/// @param decoding Decoder collection to initialize.
/// @param circuitId Circuit identifier.
////////////////////////////////////////////////////////////
static void TestSteaneCodeInitializeSteaneDecoding(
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

////////////////////////////////////////////////////////////
/// @brief Counts target entries of MZ operations in a circuit layout.
///
/// @param layout Instruction layout to inspect or construct.
/// @return Number of recorded Z-measurement applications.
////////////////////////////////////////////////////////////
static std::size_t TestSteaneCodeCountMzMeasurements(const CircuitLayout& layout) {
  std::size_t measurementCount = 0;
  for (const InstructionCycle& cycle : layout) {
    const auto mzIt = cycle.find("MZ");
    if (mzIt != cycle.end()) {
      measurementCount += mzIt->second.size();
    }
  }
  return measurementCount;
}

////////////////////////////////////////////////////////////
/// @brief Counts target entries of measurement operations in a circuit layout.
///
/// @param layout Instruction layout to inspect or construct.
/// @return Number of single-qubit measurement applications.
////////////////////////////////////////////////////////////
static std::size_t TestSteaneCodeCountMeasurementOperations(const CircuitLayout& layout) {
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

////////////////////////////////////////////////////////////
/// @brief Exposes the six signed Pauli labels used by memory tests.
///
/// @return Persistent list of signed X, Y, and Z eigenstate labels.
////////////////////////////////////////////////////////////
static const std::vector<std::string>& MemoryPauliEigenstates() {
  ////////////////////////////////////////////////////////////
  /// @brief Six signed Pauli eigenstate labels used for logical-memory checks.
  ////////////////////////////////////////////////////////////
  static const std::vector<std::string> eigenstates = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  return eigenstates;
}

////////////////////////////////////////////////////////////
/// @class TestSteaneCodeSteaneBodyOnlyDecodeAccessor
/// @brief Probe exposing native decoding after encoded-body evolution.
////////////////////////////////////////////////////////////
class TestSteaneCodeSteaneBodyOnlyDecodeAccessor : public SteaneCode {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherits Steane-code construction for body-only decoding tests.
    ///
    /// @copydetails SteaneCode::SteaneCode
    ////////////////////////////////////////////////////////////
    using SteaneCode::SteaneCode;

    ////////////////////////////////////////////////////////////
    /// @brief Runs the encoded body on a fresh stabilizer state and decodes natively; initialization is unused.
    ///
    /// @param noise Noise object applied during encoded evolution.
    /// @param decoding Decoder collection used for native decoding.
    /// @param initialization Logical preparation map. Unused.
    /// @param observable Signed logical Pauli observable.
    /// @return Logical-coordinate-to-measurement-sign map.
    ////////////////////////////////////////////////////////////
    QubitOutcomes RunBodyOnlyNativeDecode(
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
        measurementCircuit.back()["MZ"].push_back(
            {static_cast<std::uint16_t>(dataIndex), static_cast<std::uint16_t>(blockId)});
      }
      state().Evolve(measurementCircuit);

      return DecodeLogicalRegisters(decoding, state, observable).at(NATIVE_DECODER_IDENTIFIER);
    }
};

////////////////////////////////////////////////////////////
/// @class TestSteaneCodeSteaneExactObservableAccessor
/// @brief Probe exposing ideal observable circuits and physical-error readout diagnostics.
////////////////////////////////////////////////////////////
class TestSteaneCodeSteaneExactObservableAccessor : public SteaneCode {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherits Steane-code construction for observable diagnostics.
    ///
    /// @copydetails SteaneCode::SteaneCode
    ////////////////////////////////////////////////////////////
    using SteaneCode::SteaneCode;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes encoded ideal readout circuits without running them.
    ///
    /// @param initialization Logical preparation map.
    /// @param observable Signed logical Pauli observable.
    /// @return Ideal observable layouts from the protected encoding helper.
    ////////////////////////////////////////////////////////////
    const std::vector<std::vector<CircuitLayout>>& IdealObservableCircuits(
        const PauliEigenstate& initialization,
        const PauliOperator& observable) const {
      return encodedIdealObservableCircuits.at({initialization, observable});
    }

    ////////////////////////////////////////////////////////////
    /// @brief Evolves the fault-free encoded body, injects a physical error, and evaluates ideal readout.
    ///
    /// @param noise Noise object applied during encoded evolution.
    /// @param decoding Decoder collection used to decode the observable.
    /// @param initialization Logical preparation map.
    /// @param observable Signed logical Pauli observable.
    /// @param errorOperation Physical operation label to inject.
    /// @param errorQubit Target coordinate for the injected error.
    /// @param simulatorIdentifier Simulator backend identifier. Unused.
    /// @return Signed-projector probability for a nonempty observable, or fidelity for an empty observable.
    ////////////////////////////////////////////////////////////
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
        state().Evolve(errorCircuit);
      }

      const auto expectations = DecodeObservableExpectations(decoding, state, initialization, observable);
      const double expectation = expectations.at(NATIVE_DECODER_IDENTIFIER);
      if (observable.second.empty()) {
        return expectation;
      }
      const int eigenspaceSign = (observable.first ? -1 : 1);
      return std::abs(1.0 + eigenspaceSign * expectation) / 2.0;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Executes noisy readout and checks that it records measurements.
    ///
    /// @param noise Noise object applied during encoded evolution.
    /// @param initialization Logical preparation map.
    /// @return True when the observable workflow leaves measurement records.
    ////////////////////////////////////////////////////////////
    bool RunNoisyObservableRecordsMeasurement(Noise& noise, const PauliEigenstate& initialization) {
      Simulator state = encodedIdealInitalizationStates.at(initialization);
      const SampledFaultConfiguration emptyFaultConfiguration;
      for (const std::vector<CircuitLayout>& encodedCycle : encodedCircuit) {
        state().Evolve(encodedCycle, emptyFaultConfiguration, noise);
      }
      return !state().GetMeasurementRegister().empty();
    }
};

////////////////////////////////////////////////////////////
/// @brief Executes +X preparation/+Y readout Steane memory with coherent Z noise.
///
/// @param simulatorIdentifier Simulator backend identifier.
/// @return Native-decoder accepted trial expectation.
////////////////////////////////////////////////////////////
static double TestSteaneCodeRunSteaneUnitaryMemoryExpectation(const std::string& simulatorIdentifier) {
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
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @class SteaneCodeTest
/// @brief Steane encoding and readout fixture with per-test logging restoration.
////////////////////////////////////////////////////////////
class SteaneCodeTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Saves the logging level and silences this test.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      savedLogging = LOGGING;
      LOGGING = Logging::NONE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the logging level saved by SetUp.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      LOGGING = savedLogging;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging savedLogging = Logging::INFO;
};

////////////////////////////////////////////////////////////
/// @brief Verifies construct Steane encoding.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, ConstructSteaneEncoding) {
  EXPECT_NO_THROW({ Encoding encoding("SteaneCode(1|1)"); });
}

////////////////////////////////////////////////////////////
/// @brief Verifies encoding identifier includes normalized arguments.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, EncodingIdentifierIncludesNormalizedArguments) {
  Encoding encoding("SteaneCode");
  EXPECT_EQ(encoding().GetEncodingIdentifier(), "SteaneCode(1|3)");
  EXPECT_EQ(encoding().GetEncodingIdentifier(true), "SteaneCode_1_3_");
}

////////////////////////////////////////////////////////////
/// @brief Verifies initialize encoded pipeline.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, InitializeEncodedPipeline) {
  Encoding encoding("SteaneCode(1|1)");
  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  EXPECT_NO_THROW(
      { TestSteaneCodeInitializeSteaneEncoding(encoding, noise, TestSteaneCodeBuildSingleQubitIdentityBody()); });
}

////////////////////////////////////////////////////////////
/// @brief Verifies ideal initialization yields unit fidelity.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, IdealInitializationYieldsUnitFidelity) {
  Encoding encoding("SteaneCode(1|1)");
  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  TestSteaneCodeInitializeSteaneEncoding(encoding, noise, TestSteaneCodeBuildSingleQubitIdentityBody());

  Decoding decoding({"Native"});
  const auto results = encoding().Run(noise, decoding);
  ASSERT_TRUE(results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  ASSERT_TRUE(results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains("Memory(+Z)"));
  EXPECT_DOUBLE_EQ(results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("Memory(+Z)").at(0).trialExpectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies ideal observable circuits append measurements only for empty observable.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, IdealObservableCircuitsAppendMeasurementsOnlyForEmptyObservable) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator emptyObservable{false, {}};
  const PauliOperator zObservable{false, {{{0}, 'Z'}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneCodeBuildSingleQubitIdentityBody()}};
  const CircuitConfigurationMap initObs = {{initialization, {{emptyObservable, circuitId}, {zObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  TestSteaneCodeSteaneExactObservableAccessor steane("1|1");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");

  const auto& emptyIdealCircuits = steane.IdealObservableCircuits(initialization, emptyObservable);
  ASSERT_EQ(emptyIdealCircuits.size(), 1U);
  ASSERT_EQ(emptyIdealCircuits.front().size(), 1U);
  EXPECT_GT(TestSteaneCodeCountMeasurementOperations(emptyIdealCircuits.front().front()), 0)
      << "Empty ideal observables should measure in the initialization basis for sample fidelity.";

  const auto& zIdealCircuits = steane.IdealObservableCircuits(initialization, zObservable);
  ASSERT_EQ(zIdealCircuits.size(), 1U);
  ASSERT_EQ(zIdealCircuits.front().size(), 1U);
  EXPECT_EQ(TestSteaneCodeCountMeasurementOperations(zIdealCircuits.front().front()), 0)
      << "Non-empty ideal observables should remain exact Pauli-expectation peeks.";
}

////////////////////////////////////////////////////////////
/// @brief Verifies empty ideal observable corrects residual single Pauli before peeking.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, EmptyIdealObservableCorrectsResidualSinglePauliBeforePeeking) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator emptyObservable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneCodeBuildSingleQubitIdentityBody()}};
  const CircuitConfigurationMap initObs = {{initialization, {{emptyObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  TestSteaneCodeSteaneExactObservableAccessor steane("1|1");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});

  const double fidelity = steane.RunExactIdealObservableWithPhysicalError(
      noise, decoding, initialization, emptyObservable, "X", {0, 0}, "StabilizerState");
  EXPECT_NEAR(fidelity, 1.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verifies nonempty ideal observable corrects residual single Pauli before peeking.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, NonemptyIdealObservableCorrectsResidualSinglePauliBeforePeeking) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator zObservable{false, {{{0}, 'Z'}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneCodeBuildSingleQubitIdentityBody()}};
  const CircuitConfigurationMap initObs = {{initialization, {{zObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  TestSteaneCodeSteaneExactObservableAccessor steane("1|1");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});

  const double projectedExpectation = steane.RunExactIdealObservableWithPhysicalError(
      noise, decoding, initialization, zObservable, "X", {0, 0}, "StabilizerState");
  EXPECT_NEAR(projectedExpectation, 1.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verifies coherent unitary ideal observable returns fractional exact expectation.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, CoherentUnitaryIdealObservableReturnsFractionalExactExpectation) {
  const double stateVectorExpectation = TestSteaneCodeRunSteaneUnitaryMemoryExpectation("StateVector");
  const double densityMatrixExpectation = TestSteaneCodeRunSteaneUnitaryMemoryExpectation("DensityMatrix");

  EXPECT_TRUE(std::isfinite(stateVectorExpectation));
  EXPECT_TRUE(std::isfinite(densityMatrixExpectation));
  EXPECT_GT(stateVectorExpectation, 0.0);
  EXPECT_LT(stateVectorExpectation, 1.0);
  EXPECT_GT(densityMatrixExpectation, 0.0);
  EXPECT_LT(densityMatrixExpectation, 1.0);
  EXPECT_NEAR(stateVectorExpectation, densityMatrixExpectation, ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verifies the noisy observable path records measurements.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, NoisyObservablePathRecordsMeasurements) {
  const std::string circuitId = "NoisyObservable(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator zObservable{false, {{{0}, 'Z'}}};
  const CircuitLayout noisyReadoutCircuit = {{{"I", {{0}}}}, {{"MZ", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, noisyReadoutCircuit}};
  const CircuitConfigurationMap initObs = {{initialization, {{zObservable, circuitId}}}};

  Noise noise("Depolarizing[CodeCapacity]", TEST_NOISE_RANGE);
  TestSteaneCodeSteaneExactObservableAccessor steane("1|1");
  steane.Initialize(circuitLayouts, initObs, noise, false, true, "StabilizerState");

  EXPECT_TRUE(steane.RunNoisyObservableRecordsMeasurement(noise, initialization));
}

////////////////////////////////////////////////////////////
/// @brief Verifies native measured body decode tolerates missing initialization measurements.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, NativeMeasuredBodyDecodeToleratesMissingInitializationMeasurements) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneCodeBuildSingleQubitIdentityBody()}};
  const CircuitConfigurationMap initObs = {{initialization, {{observable, circuitId}}}};

  Noise noise("Depolarizing[Phenomenological]", TEST_NOISE_RANGE);
  TestSteaneCodeSteaneBodyOnlyDecodeAccessor steane("1|1");
  steane.Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto logicalRegister = steane.RunBodyOnlyNativeDecode(noise, decoding, initialization, observable);

  const QubitCoordinates logicalQubit{0};
  ASSERT_TRUE(logicalRegister.contains(logicalQubit));
  EXPECT_EQ(std::abs(logicalRegister.at(logicalQubit)), 1);
}

////////////////////////////////////////////////////////////
/// @brief Checks the syndrome schedule's four-qubit H layers and total Z-measurement count.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, SyndromeScheduleHasTwoHadamardLayersAndMeasurements) {
  Encoding encoding("SteaneCode(1|3)");
  Noise noise("Depolarizing[GateLevel]", TEST_NOISE_RANGE);
  TestSteaneCodeInitializeSteaneEncoding(encoding, noise, {{{"H", {{0}}}}});

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  ASSERT_FALSE(encodedCircuit.empty());
  ASSERT_FALSE(encodedCircuit[0].empty());

  const CircuitLayout& firstOperation = encodedCircuit[0].front();
  const std::size_t totalMz = TestSteaneCodeCountMzMeasurements(firstOperation);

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

////////////////////////////////////////////////////////////
/// @brief Gate-level Steane memory has 223 fault locations for each Pauli eigenstate and for Memory(AVG), whose six
/// components have ideal expectation one.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, GateLevelMemoryHas223FaultLocationsForEveryPauliComponent) {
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

////////////////////////////////////////////////////////////
/// @brief Verifies MWPM initializes from fault outcomes.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, MwpmInitializesFromFaultOutcomes) {
  ApplyTestPathRedirects();
  constexpr const char* circuitIdentifier = "AffineBranchAggregationTest";
  Encoding encoding("SteaneCode(1|1)");
  Noise noise("Depolarizing[Phenomenological]", TEST_NOISE_RANGE);
  TestSteaneCodeInitializeSteaneEncoding(
      encoding, noise, TestSteaneCodeBuildSingleQubitIdentityBody(), circuitIdentifier);

  ASSERT_GT(noise.localization().GetEncodedLocalizedSchedule().size(), 0U)
      << "Localization should register encoded fault sites before fault-outcome generation";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  const std::filesystem::path cachePath =
      BuildFaultOutcomeCachePath(encoding(), noise, circuitIdentifier, initialization, observable);
  std::filesystem::remove(cachePath);
  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitIdentifier);
  ASSERT_FALSE(faultEvents.empty()) << "Expected phenomenological localized fault sites on the encoded Steane circuit";
  for (const FaultEvent& event : faultEvents) {
    double totalProbability = 0.0;
    for (std::size_t outcomeIndex = 0; outcomeIndex < event.outcomes.size(); ++outcomeIndex) {
      totalProbability += event.outcomes[outcomeIndex].probability;
      EXPECT_EQ(event.outcomes[outcomeIndex].branchId, outcomeIndex);
    }
    if (totalProbability > EMPTY_EVENT_PROBABILITY_CEILING) {
      EXPECT_NEAR(totalProbability, 1.0, ROUNDING_TOLERANCE);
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

////////////////////////////////////////////////////////////
/// @brief Verifies decode observables includes MWPM decoder.
////////////////////////////////////////////////////////////
TEST_F(SteaneCodeTest, DecodeObservablesIncludesMwpmDecoder) {
  Encoding encoding("SteaneCode(1|1)");
  Noise noise("Depolarizing[Phenomenological]", TEST_NOISE_RANGE);
  TestSteaneCodeInitializeSteaneEncoding(encoding, noise, TestSteaneCodeBuildSingleQubitIdentityBody());

  ASSERT_GT(noise.localization().GetEncodedLocalizedSchedule().size(), 0U)
      << "Localization should register encoded fault sites before fault-outcome generation";
  Decoding decoding({"Native", "MWPM"});
  TestSteaneCodeInitializeSteaneDecoding(encoding, noise, decoding);
  ASSERT_FALSE(encoding().GetFaultOutcomes(noise, "Memory(+Z)").empty())
      << "Expected phenomenological localized fault sites on the encoded Steane circuit";
  const auto results = encoding().Run(noise, decoding);

  EXPECT_TRUE(results.acceptedTrials.contains("MWPM"));
  EXPECT_TRUE(results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  EXPECT_FALSE(results.acceptedTrials.at("MWPM").empty());
}
