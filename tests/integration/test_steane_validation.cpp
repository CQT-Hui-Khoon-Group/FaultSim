////////////////////////////////////////////////////////////
/// @file test_steane_validation.cpp
/// @brief Steane end-to-end validation: fault-free detectors and memory fault-count sweep.
///
/// Exercises fault-free memory and brickwork circuits, then sampled memory
/// fault-count sweeps. Detector and fidelity assertions distinguish ideal
/// execution, correctable single faults and higher-weight failures.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <string>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Logical register width for the brickwork validation.
////////////////////////////////////////////////////////////
constexpr int BRICKWORK_NUM_QUBITS = 5;

////////////////////////////////////////////////////////////
/// @brief Number of cycles in the brickwork validation body.
////////////////////////////////////////////////////////////
constexpr int BRICKWORK_DEPTH = 5;

////////////////////////////////////////////////////////////
/// @brief Trials averaged at each fault count.
////////////////////////////////////////////////////////////
constexpr int SHOTS_PER_FAULT_COUNT = 80;

////////////////////////////////////////////////////////////
/// @brief Physical parameter used by phenomenological-noise validation.
////////////////////////////////////////////////////////////
constexpr double PHENOMENOLOGICAL_NOISE_PARAMETER = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for ideal unit expectations.
////////////////////////////////////////////////////////////
constexpr double EXPECTATION_UNITY_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Permitted deviation of the corrected single-fault sample mean from one.
////////////////////////////////////////////////////////////
constexpr double SINGLE_FAULT_MEAN_TOLERANCE = 0.02;

////////////////////////////////////////////////////////////
/// @brief Minimum observed fidelity drop used by the fault-sweep assertion.
////////////////////////////////////////////////////////////
constexpr double FAULT_SWEEP_DROP_TOLERANCE = 0.05;

////////////////////////////////////////////////////////////
/// @brief Decoded expectation, measurement, and detector diagnostics for one Steane trial.
////////////////////////////////////////////////////////////
struct TestSteaneValidationSteaneTrialResult {
    ////////////////////////////////////////////////////////////
    /// @brief Decoded trial fidelity or requested projector expectation.
    ////////////////////////////////////////////////////////////
    double expectation = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Decoder selected for this trial's diagnostics.
    ////////////////////////////////////////////////////////////
    std::string decoderIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief First decoded logical measurement sign; zero when not populated.
    ////////////////////////////////////////////////////////////
    std::int8_t decoderLogicalOutcome = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal-readout Pauli expectation, or fidelity for an empty observable; zero on measured readout.
    ////////////////////////////////////////////////////////////
    double rawEncodedPauliExpectation = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Detector incidences extracted from the trial.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> detectorFlips;

    ////////////////////////////////////////////////////////////
    /// @brief Six latest body CSS syndrome parity signs for the first logical block.
    ////////////////////////////////////////////////////////////
    std::array<std::int8_t, 6> latestBodySyndromeSigns{};
};

////////////////////////////////////////////////////////////
/// @brief Probe exposing sampled/forced fault execution with Steane syndrome diagnostics.
////////////////////////////////////////////////////////////
class TestSteaneValidationSteaneValidationAccessor : public SteaneCode {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherit Steane-code construction for sampled and conditioned fault validation.
    ///
    /// @copydetails SteaneCode::SteaneCode
    ////////////////////////////////////////////////////////////
    using SteaneCode::SteaneCode;

    ////////////////////////////////////////////////////////////
    /// @brief Execute forced or sampled faults and record decoded expectations and syndrome diagnostics.
    ///
    /// @param noise Noise object used by the fixture.
    /// @param decoding Decoder collection used by the fixture.
    /// @param initialization Logical preparation map.
    /// @param observable Signed logical Pauli observable.
    /// @param forcedFaultConfiguration Explicit fault configuration, or nullopt to sample a new one.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @return Diagnostics selected under the MWPM result key when present, otherwise the native key.
    ////////////////////////////////////////////////////////////
    TestSteaneValidationSteaneTrialResult RunConfiguredTrial(
        Noise& noise,
        Decoding& decoding,
        const PauliEigenstate& initialization,
        const PauliOperator& observable,
        const std::optional<SampledFaultConfiguration>& forcedFaultConfiguration,
        const std::string& simulatorIdentifier = "StabilizerState") {
      if (uninitialized) {
        throw std::runtime_error("SteaneValidationAccessor::RunConfiguredTrial: encoding not initialized");
      }

      Simulator state(simulatorIdentifier, encodedQubitCount);
      if (!noisyInitalization) {
        state = encodedIdealInitalizationStates.at(initialization);
        state.ReseedMeasurementRNG();
      }

      SampledFaultConfiguration faultConfiguration;
      if (forcedFaultConfiguration.has_value()) {
        faultConfiguration = forcedFaultConfiguration.value();
      } else {
        faultConfiguration = noise.localization().SampleCircuit().first;
      }

      std::size_t endingCycleIndex = encodedCircuit.size();
      if (noisyObservables && endingCycleIndex > 0) {
        --endingCycleIndex;
      }

      for (std::size_t cycle = 0; cycle < endingCycleIndex; ++cycle) {
        state().Evolve(encodedCircuit[cycle], faultConfiguration, noise);
      }

      if (noisyObservables) {
        state().Evolve(encodedCircuit.back(), faultConfiguration, noise);
      }

      TestSteaneValidationSteaneTrialResult trialResult;
      if (!logicalQubits.empty()) {
        const std::size_t logicalBlockId = logicalQubitID.at(logicalQubits.front());
        trialResult.latestBodySyndromeSigns = ReadLatestBodySyndromeParitySigns(state, logicalBlockId);
      }
      if (noisyObservables) {
        trialResult.detectorFlips = ExtractDetectorFlips(state);
        const auto logicalRegisters = DecodeLogicalRegisters(decoding, state, observable);
        const std::string decoderIdentifier = (logicalRegisters.contains("MWPM") ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
        const auto& logicalRegister = logicalRegisters.at(decoderIdentifier);
        trialResult.decoderIdentifier = decoderIdentifier;
        if (!logicalRegister.empty()) {
          trialResult.decoderLogicalOutcome = logicalRegister.begin()->second;
        }
        if (observable.second.empty()) {
          trialResult.expectation = ComputeSampleFidelity(initialization, logicalQubits, logicalRegister);
        } else {
          const double sampleExpectation = ComputeSampleObservableExpectation(observable, logicalRegister);
          const int eigenspaceSign = (observable.first ? -1 : 1);
          trialResult.expectation = (1.0 + eigenspaceSign * sampleExpectation) / 2.0;
        }
      } else {
        trialResult.detectorFlips = ExtractDetectorFlips(state);
        const auto expectations = DecodeObservableExpectations(decoding, state, initialization, observable);
        const std::string decoderIdentifier = (expectations.contains("MWPM") ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
        trialResult.decoderIdentifier = decoderIdentifier;
        const double expectation = expectations.at(decoderIdentifier);
        trialResult.rawEncodedPauliExpectation = expectation;
        if (observable.second.empty()) {
          trialResult.expectation = expectation;
        } else {
          const int eigenspaceSign = (observable.first ? -1 : 1);
          trialResult.expectation = (1.0 + eigenspaceSign * expectation) / 2.0;
        }
      }
      return trialResult;
    }
};

////////////////////////////////////////////////////////////
/// @brief Build alternating register-wide H and staggered nearest-neighbor CNOT cycles.
///
/// @param numQubits Number of qubits in the test register.
/// @param depth Number of circuit cycles.
/// @return Deterministic Clifford body with the requested number of cycles.
////////////////////////////////////////////////////////////
static CircuitLayout TestSteaneValidationBuildDeterministicBrickworkClifford(
    const std::size_t numQubits,
    const std::size_t depth) {
  const std::size_t qubitCount = numQubits;
  const std::size_t circuitDepth = depth;

  std::vector<QubitCoordinates> registerQubits;
  registerQubits.reserve(qubitCount);
  for (std::size_t qubitIndex = 0; qubitIndex < qubitCount; ++qubitIndex) {
    registerQubits.push_back({static_cast<std::uint16_t>(qubitIndex)});
  }

  CircuitLayout circuitLayout;
  circuitLayout.reserve(circuitDepth);
  for (std::size_t layer = 0; layer < circuitDepth; ++layer) {
    if (layer % 2 == 0) {
      circuitLayout.push_back({{"H", registerQubits}});
    } else {
      InstructionCycle cnotCycle;
      const std::size_t startQubit = (((layer / 2) % 2 == 0) ? 0U : 1U);
      for (std::size_t qubitIndex = startQubit; qubitIndex < qubitCount; qubitIndex += 2) {
        if (startQubit == 0 && (qubitCount % 2 == 1) && qubitIndex == qubitCount - 1) {
          continue;
        }
        const std::size_t targetQubit = (qubitIndex + 1) % qubitCount;
        cnotCycle["CNOT"].push_back(registerQubits[qubitIndex]);
        cnotCycle["CNOT"].push_back(registerQubits[targetQubit]);
      }
      circuitLayout.push_back(std::move(cnotCycle));
    }
  }
  return circuitLayout;
}

////////////////////////////////////////////////////////////
/// @brief Build an identity cycle on logical qubit {0}.
///
/// @return One-cycle memory body.
////////////////////////////////////////////////////////////
static CircuitLayout TestSteaneValidationBuildSingleQubitMemoryBody() {
  return {{{"I", {{0}}}}};
}

////////////////////////////////////////////////////////////
/// @brief Use the empty initialization map for implicit all-zero preparation.
///
/// @return Empty PauliEigenstate map.
////////////////////////////////////////////////////////////
static PauliEigenstate TestSteaneValidationBuildPlusZLogicalInitialization() {
  return PauliEigenstate{};
}

////////////////////////////////////////////////////////////
/// @brief Build a positive Z observable on logical qubit {0}.
///
/// @return Signed Pauli operator with positive global sign.
////////////////////////////////////////////////////////////
static PauliOperator TestSteaneValidationBuildPlusZLogicalObservable() {
  PauliOperator observable{false, {}};
  observable.second[{0}] = 'Z';
  return observable;
}

////////////////////////////////////////////////////////////
/// @brief Expose the six signed Pauli labels used by memory tests.
///
/// @return Persistent list +X, -X, +Y, -Y, +Z, -Z.
////////////////////////////////////////////////////////////
const std::vector<std::string>& SteaneMemoryPauliEigenstates() {
  ////////////////////////////////////////////////////////////
  /// @brief Six signed Pauli eigenstate labels covered by the validation fixture.
  ////////////////////////////////////////////////////////////
  static const std::vector<std::string> eigenstates = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  return eigenstates;
}

////////////////////////////////////////////////////////////
/// @brief Encode a signed Pauli preparation label, omitting the implicit +Z entry.
///
/// @param eigenstate Signed Pauli eigenstate label.
/// @return Preparation map for logical qubit {0}.
////////////////////////////////////////////////////////////
static PauliEigenstate TestSteaneValidationBuildLogicalMemoryInitialization(const std::string& eigenstate) {
  PauliEigenstate initialization;
  const char axis = eigenstate[1];
  const bool positiveSign = (eigenstate[0] == '+');
  if (!(axis == 'Z' && positiveSign)) {
    initialization[{0}] = {axis, positiveSign};
  }
  return initialization;
}

////////////////////////////////////////////////////////////
/// @brief Convert a signed Pauli label to a logical observable.
///
/// @param eigenstate Signed Pauli eigenstate label.
/// @return Observable with the label's axis and global sign.
////////////////////////////////////////////////////////////
static PauliOperator TestSteaneValidationBuildLogicalMemoryObservable(const std::string& eigenstate) {
  PauliOperator observable{eigenstate[0] == '-', {}};
  observable.second[{0}] = eigenstate[1];
  return observable;
}

////////////////////////////////////////////////////////////
/// @brief Count stored pre- and post-operation fault locations.
///
/// @param faultConfiguration Sampled pre/post fault locations and operation-label indices.
/// @return Total number of location indices, including any explicitly stored identity labels.
////////////////////////////////////////////////////////////
static std::size_t TestSteaneValidationCountSampledFaultLocations(const SampledFaultConfiguration& faultConfiguration) {
  std::size_t faultLocationCount = 0;
  for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
    (void)(cycleIndex);
    faultLocationCount += cycleFaultConfiguration.first.first.size();
    faultLocationCount += cycleFaultConfiguration.second.first.size();
  }
  return faultLocationCount;
}

////////////////////////////////////////////////////////////
/// @brief Initialize both encoding views with ideal SPAM and construct their localized noise map.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param steaneAccessor Steane validation accessor initialized alongside the wrapper.
/// @param noise Noise object used by the fixture.
/// @param circuitLayouts Circuit identifiers mapped to their instruction layouts.
/// @param initializationObservableConfigs Preparation maps mapped to observable/circuit pairs.
/// @param simulatorIdentifier Simulator backend identifier.
////////////////////////////////////////////////////////////
static void TestSteaneValidationInitializeSteaneExperiment(
    Encoding& encoding,
    TestSteaneValidationSteaneValidationAccessor& steaneAccessor,
    Noise& noise,
    const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>>& initializationObservableConfigs,
    const std::string& simulatorIdentifier) {
  encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, simulatorIdentifier);
  steaneAccessor.Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Count nonidentity labels in the sampled pre/post fault records.
///
/// @param faultConfiguration Sampled pre/post fault locations and operation-label indices.
/// @return Number of stored fault labels other than I.
////////////////////////////////////////////////////////////
static std::size_t TestSteaneValidationCountInjectedFaultOperations(
    const SampledFaultConfiguration& faultConfiguration) {
  const auto& labelTable = GetSerializedFaultOperationLabelTable();
  std::size_t faultOperationCount = 0;
  for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
    (void)(cycleIndex);
    const auto CountCycleFaults =
        [&](const std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>& cycleFaults) {
          for (const std::uint16_t labelIndex : cycleFaults.second) {
            if (labelTable[labelIndex] != "I") {
              ++faultOperationCount;
            }
          }
        };
    CountCycleFaults(cycleFaultConfiguration.first);
    CountCycleFaults(cycleFaultConfiguration.second);
  }
  return faultOperationCount;
}

////////////////////////////////////////////////////////////
/// @brief Average the expectation returned by repeated trial calls.
///
/// @param trialSampler Callable returning one trial result.
/// @param numShots Number of shots; must be positive for averaging.
/// @return Arithmetic mean; numShots must be positive.
////////////////////////////////////////////////////////////
static double TestSteaneValidationSampleMeanExpectation(
    const std::function<TestSteaneValidationSteaneTrialResult()>& trialSampler,
    const std::size_t numShots) {
  double sum = 0.0;
  for (std::size_t shot = 0; shot < numShots; ++shot) {
    sum += trialSampler().expectation;
  }
  return sum / numShots;
}

////////////////////////////////////////////////////////////
/// @brief Construct a zero-strength code-capacity depolarizing fixture.
///
/// @return Noise object with physical parameter and sampled fault count set to zero.
////////////////////////////////////////////////////////////
static Noise TestSteaneValidationMakeCodeCapacityNoise() {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing[CodeCapacity]", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);
  return noise;
}

////////////////////////////////////////////////////////////
/// @brief Run the encoding and retrieve the native decoder's accepted trial.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param decoding Decoder collection used by the fixture.
/// @param circuitId Circuit identifier.
/// @return Accepted trial expectation for the requested circuit.
////////////////////////////////////////////////////////////
static double TestSteaneValidationRunTrialExpectationViaEncoding(
    Encoding& encoding,
    Noise& noise,
    Decoding& decoding,
    const std::string& circuitId) {
  const auto results = encoding().Run(noise, decoding);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @class TestSteaneValidationScopedQuietLogging
/// @brief RAII guard that sets `LOGGING` to `NONE` and restores the previous level on destruction.
///
/// Suppresses `ProgressBar` output during Steane validation tests that enumerate fault outcomes.
////////////////////////////////////////////////////////////
class TestSteaneValidationScopedQuietLogging {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Save and replace the logging level for this scope.
    ////////////////////////////////////////////////////////////
    TestSteaneValidationScopedQuietLogging() : savedLogging_(LOGGING) {
      LOGGING = Logging::NONE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restore the previous logging level.
    ////////////////////////////////////////////////////////////
    ~TestSteaneValidationScopedQuietLogging() {
      LOGGING = savedLogging_;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging savedLogging_;
};

////////////////////////////////////////////////////////////
/// @brief End-to-end Steane memory and fault-count validation fixture.
////////////////////////////////////////////////////////////
class SteaneValidationTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Redirect shared test paths before this suite runs.
    ////////////////////////////////////////////////////////////
    static void SetUpTestSuite() {
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @brief Verify fault free single qubit memory ideal observable expectation unity.
////////////////////////////////////////////////////////////
TEST_F(SteaneValidationTest, FaultFreeSingleQubitMemory_IdealObservableExpectationUnity) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization = TestSteaneValidationBuildPlusZLogicalInitialization();
  const PauliOperator observable = TestSteaneValidationBuildPlusZLogicalObservable();
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneValidationBuildSingleQubitMemoryBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Noise noise = TestSteaneValidationMakeCodeCapacityNoise();
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  TestSteaneValidationSteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  TestSteaneValidationInitializeSteaneExperiment(
      encoding, steaneAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const TestSteaneValidationSteaneTrialResult trialResult =
      steaneAccessor.RunConfiguredTrial(noise, decoding, initialization, observable, std::nullopt, "StabilizerState");

  EXPECT_NEAR(
      TestSteaneValidationRunTrialExpectationViaEncoding(encoding, noise, decoding, circuitId),
      1.0,
      EXPECTATION_UNITY_TOLERANCE);
  EXPECT_NEAR(trialResult.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verify memory ideal spam sampled single faults corrected by native decoder.
////////////////////////////////////////////////////////////
TEST_F(SteaneValidationTest, MemoryIdealSpam_SampledSingleFaultsCorrectedByNativeDecoder) {
  const TestSteaneValidationScopedQuietLogging quietLogging;

  constexpr std::size_t sampledSingleFaultShots = 120;
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization = TestSteaneValidationBuildPlusZLogicalInitialization();
  const PauliOperator observable = TestSteaneValidationBuildPlusZLogicalObservable();
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneValidationBuildSingleQubitMemoryBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  TestSteaneValidationSteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  std::tuple<double, double, std::size_t> noiseRange{
      PHENOMENOLOGICAL_NOISE_PARAMETER, PHENOMENOLOGICAL_NOISE_PARAMETER, 1};
  Noise noise("Depolarizing[Phenomenological]", noiseRange);
  noise.localization().UpdateNoiseParameter(PHENOMENOLOGICAL_NOISE_PARAMETER, 1);

  TestSteaneValidationInitializeSteaneExperiment(
      encoding, steaneAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
  ASSERT_FALSE(faultEvents.empty()) << "Expected phenomenological single-fault branches on encoded memory.";
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      for (const Detector& detector : outcome.detectors) {
        EXPECT_TRUE(detector.family == DetectorFamily::XCheck || detector.family == DetectorFamily::ZCheck);
      }
    }
  }

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  decoding.Initialize(faultEvents, noise);

  std::size_t correctedFaultEvents = 0;
  for (std::size_t shot = 0; shot < sampledSingleFaultShots; ++shot) {
    const SampledFaultConfiguration faultConfiguration = noise.localization().SampleCircuit().first;
    ASSERT_EQ(TestSteaneValidationCountSampledFaultLocations(faultConfiguration), 1)
        << "Sampled phenomenological trial should localize exactly one fault."
        << " shot=" << shot;
    ASSERT_EQ(TestSteaneValidationCountInjectedFaultOperations(faultConfiguration), 1)
        << "Sampled phenomenological trial should inject exactly one non-identity fault."
        << " shot=" << shot;

    const TestSteaneValidationSteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
        noise, decoding, initialization, observable, faultConfiguration, "StabilizerState");

    if (std::abs(trialResult.expectation - 1.0) <= SINGLE_FAULT_MEAN_TOLERANCE) {
      ++correctedFaultEvents;
    } else {
      ADD_FAILURE() << "Single-fault trial expectation=" << trialResult.expectation
                    << " detectorFlipCount=" << trialResult.detectorFlips.size() << " shot=" << shot;
    }
  }

  RecordProperty("single_fault_correction_rate", static_cast<double>(correctedFaultEvents) / sampledSingleFaultShots);
  EXPECT_EQ(correctedFaultEvents, sampledSingleFaultShots)
      << "Native Steane decoder should correct sampled single-fault shots on ideal memory.";
}

////////////////////////////////////////////////////////////
/// @brief Verify memory ideal spam fault count sweep corrects weight one then drops.
////////////////////////////////////////////////////////////
TEST_F(SteaneValidationTest, MemoryIdealSpam_FaultCountSweep_CorrectsWeightOneThenDrops) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization = TestSteaneValidationBuildPlusZLogicalInitialization();
  const PauliOperator observable = TestSteaneValidationBuildPlusZLogicalObservable();
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneValidationBuildSingleQubitMemoryBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  TestSteaneValidationSteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  std::tuple<double, double, std::size_t> noiseRange{
      PHENOMENOLOGICAL_NOISE_PARAMETER, PHENOMENOLOGICAL_NOISE_PARAMETER, 1};
  Noise noise("Depolarizing[Phenomenological]", noiseRange);

  TestSteaneValidationInitializeSteaneExperiment(
      encoding, steaneAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  const std::size_t maxFaultCount = noise.localization().GetFaultLocationCount();
  ASSERT_GT(maxFaultCount, 0) << "Encoded memory must expose at least one fault location.";

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
  decoding.Initialize(faultEvents, noise);

  std::vector<std::size_t> sampledFaultCounts;
  sampledFaultCounts.push_back(0);
  for (std::size_t faultCount = 1; faultCount <= std::min(std::size_t{10}, maxFaultCount); ++faultCount) {
    sampledFaultCounts.push_back(faultCount);
  }
  for (std::size_t step = 1; step < 8; ++step) {
    const std::size_t faultCount = (step * maxFaultCount) / 8;
    if (faultCount > 0 &&
        std::find(sampledFaultCounts.begin(), sampledFaultCounts.end(), faultCount) == sampledFaultCounts.end()) {
      sampledFaultCounts.push_back(faultCount);
    }
  }
  std::sort(sampledFaultCounts.begin(), sampledFaultCounts.end());

  std::vector<double> meanExpectations;
  meanExpectations.reserve(sampledFaultCounts.size());

  bool observedDrop = false;
  double previousMean = 1.0;
  for (const std::size_t faultCount : sampledFaultCounts) {
    SCOPED_TRACE("faultCount=" + std::to_string(faultCount));
    noise.localization().UpdateNoiseParameter(PHENOMENOLOGICAL_NOISE_PARAMETER, faultCount);
    noise.localization().ConstructNoiseMap(encoding, noise);

    int shotIndex = 0;
    const double meanExpectation = TestSteaneValidationSampleMeanExpectation(
        [&]() {
          const TestSteaneValidationSteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
              noise, decoding, initialization, observable, std::nullopt, "StabilizerState");
          ++shotIndex;
          return trialResult;
        },
        SHOTS_PER_FAULT_COUNT);
    meanExpectations.push_back(meanExpectation);

    EXPECT_GE(meanExpectation, 0.0);
    EXPECT_LE(meanExpectation, 1.0);

    if (faultCount == 0) {
      EXPECT_NEAR(meanExpectation, 1.0, SINGLE_FAULT_MEAN_TOLERANCE)
          << "Zero injected faults should preserve ideal memory readout.";
    }
    if (faultCount == 1) {
      EXPECT_NEAR(meanExpectation, 1.0, SINGLE_FAULT_MEAN_TOLERANCE)
          << "Steane should correct all weight-1 fault draws on average.";
    }

    if (faultCount > 1 && meanExpectation + FAULT_SWEEP_DROP_TOLERANCE < previousMean) {
      observedDrop = true;
    }
    previousMean = meanExpectation;

    if (observedDrop && faultCount > 1) {
      break;
    }
  }

  ASSERT_GE(meanExpectations.size(), 2U);
  EXPECT_NEAR(meanExpectations.front(), 1.0, SINGLE_FAULT_MEAN_TOLERANCE);
  EXPECT_TRUE(observedDrop) << "Average logical +Z expectation should decrease once multiple faults are injected.";
}

////////////////////////////////////////////////////////////
/// @brief Verify gate level memory Pauli components native fault counts correct one then drop at two.
////////////////////////////////////////////////////////////
TEST_F(SteaneValidationTest, GateLevelMemoryPauliComponentsNativeFaultCountsCorrectOneThenDropAtTwo) {
  const TestSteaneValidationScopedQuietLogging quietLogging;

  constexpr double gateLevelNoiseParameter = 1e-3;
  constexpr int zeroFaultShots = 4;
  constexpr int oneFaultShots = 120;
  constexpr std::size_t twoFaultShots = 240;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{gateLevelNoiseParameter, gateLevelNoiseParameter, 1};

  for (const std::string& eigenstate : SteaneMemoryPauliEigenstates()) {
    const std::string circuitId = "Memory(" + eigenstate + ")";
    const PauliEigenstate initialization = TestSteaneValidationBuildLogicalMemoryInitialization(eigenstate);
    const PauliOperator observable = TestSteaneValidationBuildLogicalMemoryObservable(eigenstate);
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {circuitId, TestSteaneValidationBuildSingleQubitMemoryBody()}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

    Encoding encoding("SteaneCode(1|3)", "StabilizerState");
    TestSteaneValidationSteaneValidationAccessor steaneAccessor("1|3", "StabilizerState");
    Noise noise("Depolarizing[GateLevel]", fixedNoiseRange);
    noise.localization().UpdateNoiseParameter(gateLevelNoiseParameter, 1);
    TestSteaneValidationInitializeSteaneExperiment(
        encoding, steaneAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

    const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
    ASSERT_FALSE(faultEvents.empty()) << "Expected gate-level fault branches for " << circuitId;

    Decoding decoding({NATIVE_DECODER_IDENTIFIER});
    decoding.Initialize(faultEvents, noise);

    for (const std::size_t faultCount : {std::size_t{0}, std::size_t{1}}) {
      const std::size_t shots = ((faultCount == 0) ? zeroFaultShots : oneFaultShots);
      noise.localization().UpdateNoiseParameter(gateLevelNoiseParameter, faultCount);
      noise.localization().ConstructNoiseMap(encoding, noise);

      for (std::size_t shot = 0; shot < shots; ++shot) {
        const SampledFaultConfiguration faultConfiguration = noise.localization().SampleCircuit().first;
        ASSERT_EQ(TestSteaneValidationCountSampledFaultLocations(faultConfiguration), faultCount)
            << circuitId << " sampled the wrong number of gate-level fault locations."
            << " faultCount=" << faultCount << " shot=" << shot;
        ASSERT_EQ(TestSteaneValidationCountInjectedFaultOperations(faultConfiguration), faultCount)
            << circuitId << " sampled a depolarizing identity inside the fixed fault-count stratum."
            << " faultCount=" << faultCount << " shot=" << shot;

        const TestSteaneValidationSteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
            noise, decoding, initialization, observable, faultConfiguration, "StabilizerState");
        if (faultCount == 0) {
          EXPECT_TRUE(trialResult.detectorFlips.empty())
              << circuitId << " zero-fault gate-level memory should not report detector flips."
              << " shot=" << shot;
          for (const std::int8_t syndromeSign : trialResult.latestBodySyndromeSigns) {
            EXPECT_EQ(syndromeSign, 1) << circuitId << " zero-fault body syndrome should remain in the +1 codespace."
                                       << " shot=" << shot;
          }
        }
        ASSERT_NEAR(trialResult.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE)
            << circuitId << " native decoder should preserve the ideal observable with " << faultCount
            << " sampled gate-level faults."
            << " shot=" << shot << " decoder=" << trialResult.decoderIdentifier
            << " decoderLogicalOutcome=" << static_cast<int>(trialResult.decoderLogicalOutcome)
            << " rawEncodedPauliExpectation=" << trialResult.rawEncodedPauliExpectation
            << " detectorFlipCount=" << trialResult.detectorFlips.size();
      }
    }

    noise.localization().UpdateNoiseParameter(gateLevelNoiseParameter, 2);
    noise.localization().ConstructNoiseMap(encoding, noise);
    double twoFaultExpectationSum = 0.0;
    int twoFaultDeviationCount = 0;
    for (std::size_t shot = 0; shot < twoFaultShots; ++shot) {
      const SampledFaultConfiguration faultConfiguration = noise.localization().SampleCircuit().first;
      ASSERT_EQ(TestSteaneValidationCountSampledFaultLocations(faultConfiguration), 2)
          << circuitId << " sampled the wrong number of two-fault locations.";
      ASSERT_EQ(TestSteaneValidationCountInjectedFaultOperations(faultConfiguration), 2)
          << circuitId << " sampled a depolarizing identity inside the two-fault stratum.";

      const TestSteaneValidationSteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
          noise, decoding, initialization, observable, faultConfiguration, "StabilizerState");
      twoFaultExpectationSum += trialResult.expectation;
      if (std::abs(trialResult.expectation - 1.0) > EXPECTATION_UNITY_TOLERANCE) {
        ++twoFaultDeviationCount;
      }
    }
    const double twoFaultMean = twoFaultExpectationSum / twoFaultShots;
    EXPECT_GT(twoFaultDeviationCount, 0)
        << circuitId << " should expose native-decoded two-fault logical deviations over sampled shots.";
    EXPECT_LT(twoFaultMean, 1.0) << circuitId
                                 << " two-fault mean should not match the ideal zero- and one-fault expectation.";
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify fault-free single-qubit brickwork has unit fidelity and no detector flips.
////////////////////////////////////////////////////////////
TEST_F(SteaneValidationTest, ZZ_FaultFreeSingleQubitBrickwork_NoDetectorFlips) {
  const std::string circuitId = "BrickworkClifford_1x5";
  const PauliEigenstate initialization = PauliEigenstate{};
  const PauliOperator observable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneValidationBuildDeterministicBrickworkClifford(1, BRICKWORK_DEPTH)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Noise noise = TestSteaneValidationMakeCodeCapacityNoise();
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  TestSteaneValidationSteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  TestSteaneValidationInitializeSteaneExperiment(
      encoding, steaneAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const TestSteaneValidationSteaneTrialResult trialResult =
      steaneAccessor.RunConfiguredTrial(noise, decoding, initialization, observable, std::nullopt, "StabilizerState");

  EXPECT_NEAR(
      TestSteaneValidationRunTrialExpectationViaEncoding(encoding, noise, decoding, circuitId),
      1.0,
      EXPECTATION_UNITY_TOLERANCE);
  EXPECT_NEAR(trialResult.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE);
  EXPECT_TRUE(trialResult.detectorFlips.empty());
}

////////////////////////////////////////////////////////////
/// @brief Verify fault-free five-qubit brickwork has unit fidelity and no detector flips.
////////////////////////////////////////////////////////////
TEST_F(SteaneValidationTest, ZZ_FaultFreeFiveQubitBrickworkClifford_NoDetectorFlips) {
  const std::string circuitId = "BrickworkClifford_5x5";
  const PauliEigenstate initialization = PauliEigenstate{};
  const PauliOperator registerFidelityObservable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestSteaneValidationBuildDeterministicBrickworkClifford(BRICKWORK_NUM_QUBITS, BRICKWORK_DEPTH)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initializationObservableConfigs = {{initialization, {{registerFidelityObservable, circuitId}}}};

  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  TestSteaneValidationSteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  Noise noise = TestSteaneValidationMakeCodeCapacityNoise();

  TestSteaneValidationInitializeSteaneExperiment(
      encoding, steaneAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const TestSteaneValidationSteaneTrialResult brickworkTrial = steaneAccessor.RunConfiguredTrial(
      noise, decoding, initialization, registerFidelityObservable, std::nullopt, "StabilizerState");

  RecordProperty("five_qubit_brickwork_detector_flip_count", std::to_string(brickworkTrial.detectorFlips.size()));
  RecordProperty("five_qubit_brickwork_expectation", brickworkTrial.expectation);
  EXPECT_NEAR(brickworkTrial.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE);
  EXPECT_TRUE(brickworkTrial.detectorFlips.empty());
}
