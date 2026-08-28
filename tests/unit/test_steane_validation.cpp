////////////////////////////////////////////////////////////
/// @file test_steane_validation.cpp
/// @brief Steane end-to-end validation: fault-free detectors and memory fault-count sweep.
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <gtest/gtest.h>
#include <test_paths.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int BRICKWORK_NUM_QUBITS = 5;
constexpr int BRICKWORK_DEPTH = 5;
constexpr int SHOTS_PER_FAULT_COUNT = 80;
constexpr double PHENOMENOLOGICAL_NOISE_PARAMETER = 1e-3;
constexpr double EXPECTATION_UNITY_TOLERANCE = 1e-9;
constexpr double SINGLE_FAULT_MEAN_TOLERANCE = 0.02;
constexpr double FAULT_SWEEP_DROP_TOLERANCE = 0.05;

struct SteaneTrialResult {
  double expectation = 0.0;
  std::string decoderIdentifier;
  std::int8_t decoderLogicalOutcome = 0;
  double rawEncodedPauliExpectation = 0.0;
  std::vector<Detector> detectorFlips;
  std::array<std::int8_t, 6> latestBodySyndromeSigns{};
};

class SteaneValidationAccessor : public SteaneCode {
  public:
    using SteaneCode::SteaneCode;

    SteaneTrialResult RunConfiguredTrial(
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

      SteaneTrialResult trialResult;
      if (!logicalQubits.empty()) {
        const std::size_t logicalBlockId = logicalQubitID.at(logicalQubits.front());
        trialResult.latestBodySyndromeSigns = ReadLatestBodySyndromeParitySigns(state, logicalBlockId);
      }
      if (noisyObservables) {
        trialResult.detectorFlips = ExtractDetectorFlips(state);
        const auto logicalRegisters = DecodeLogicalRegisters(decoding, state, observable);
        const std::string decoderIdentifier =
            logicalRegisters.contains("MWPM") ? "MWPM" : NATIVE_DECODER_IDENTIFIER;
        const auto& logicalRegister = logicalRegisters.at(decoderIdentifier);
        trialResult.decoderIdentifier = decoderIdentifier;
        if (!logicalRegister.empty()) {
          trialResult.decoderLogicalOutcome = logicalRegister.begin()->second;
        }
        if (observable.second.empty()) {
          trialResult.expectation = ComputeSampleFidelity(initialization, logicalQubits, logicalRegister);
        } else {
          const double sampleExpectation = ComputeSampleObservableExpectation(observable, logicalRegister);
          const int eigenspaceSign = observable.first ? -1 : 1;
          trialResult.expectation =
              (1.0 + eigenspaceSign * sampleExpectation) / 2.0;
        }
      } else {
        trialResult.detectorFlips = ExtractDetectorFlips(state);
        const auto expectations = DecodeObservableExpectations(decoding, state, initialization, observable);
        const std::string decoderIdentifier = expectations.contains("MWPM") ? "MWPM" : NATIVE_DECODER_IDENTIFIER;
        trialResult.decoderIdentifier = decoderIdentifier;
        const double expectation = expectations.at(decoderIdentifier);
        trialResult.rawEncodedPauliExpectation = expectation;
        if (observable.second.empty()) {
          trialResult.expectation = expectation;
        } else {
          const int eigenspaceSign = observable.first ? -1 : 1;
          trialResult.expectation =
              (1.0 + eigenspaceSign * expectation) / 2.0;
        }
      }
      return trialResult;
    }
};

CircuitLayout BuildDeterministicBrickworkClifford(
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
      const std::size_t startQubit = ((layer / 2) % 2 == 0) ? 0U : 1U;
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

CircuitLayout BuildSingleQubitMemoryBody() {
  return {{{"I", {{0}}}}};
}

PauliEigenstate BuildPlusZLogicalInitialization() {
  return PauliEigenstate{};
}

PauliOperator BuildPlusZLogicalObservable() {
  PauliOperator observable{false, {}};
  observable.second[{0}] = 'Z';
  return observable;
}

const std::vector<std::string>& SteaneMemoryPauliEigenstates() {
  static const std::vector<std::string> eigenstates = {
      "+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  return eigenstates;
}

PauliEigenstate BuildLogicalMemoryInitialization(
    const std::string& eigenstate) {
  PauliEigenstate initialization;
  const char axis = eigenstate[1];
  const bool positiveSign = eigenstate[0] == '+';
  if (!(axis == 'Z' && positiveSign)) {
    initialization[{0}] = {axis, positiveSign};
  }
  return initialization;
}

PauliOperator BuildLogicalMemoryObservable(
    const std::string& eigenstate) {
  PauliOperator observable{eigenstate[0] == '-', {}};
  observable.second[{0}] = eigenstate[1];
  return observable;
}

std::size_t CountSampledFaultLocations(
    const SampledFaultConfiguration& faultConfiguration) {
  std::size_t faultLocationCount = 0;
  for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
    (void)(cycleIndex);
    faultLocationCount += cycleFaultConfiguration.first.first.size();
    faultLocationCount += cycleFaultConfiguration.second.first.size();
  }
  return faultLocationCount;
}

void InitializeSteaneExperiment(
    Encoding& encoding,
    SteaneValidationAccessor& steaneAccessor,
    Noise& noise,
    const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>&
        initializationObservableConfigs,
    const std::string& simulatorIdentifier) {
  encoding().Initialize(
      circuitLayouts,
      initializationObservableConfigs,
      noise,
      false,
      false,
      simulatorIdentifier);
  steaneAccessor.Initialize(
      circuitLayouts,
      initializationObservableConfigs,
      noise,
      false,
      false,
      simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
}

std::size_t CountInjectedFaultOperations(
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

double SampleMeanExpectation(
    const std::function<SteaneTrialResult()>& trialSampler,
    const std::size_t numShots) {
  double sum = 0.0;
  for (std::size_t shot = 0; shot < numShots; ++shot) {
    sum += trialSampler().expectation;
  }
  return sum / numShots;
}

Noise MakeCodeCapacityNoise() {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing[CodeCapacity]", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);
  return noise;
}

double RunTrialExpectationViaEncoding(
    Encoding& encoding,
    Noise& noise,
    Decoding& decoding,
    const std::string& circuitId) {
  const auto results = encoding().Run(noise, decoding);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @class ScopedQuietLogging
/// @brief RAII guard that sets `LOGGING` to `NONE` and restores the previous level on destruction.
///
/// Suppresses `ProgressBar` output during Steane validation tests that enumerate fault outcomes.
////////////////////////////////////////////////////////////
class ScopedQuietLogging {
 public:
  ScopedQuietLogging() : savedLogging_(LOGGING) { LOGGING = Logging::NONE; }

  ~ScopedQuietLogging() { LOGGING = savedLogging_; }

 private:
  Logging savedLogging_;
};

}  // namespace

class SteaneValidationTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
      ApplyTestPathRedirects();
    }
};

TEST_F(SteaneValidationTest, FaultFreeSingleQubitMemory_IdealObservableExpectationUnity) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization = BuildPlusZLogicalInitialization();
  const PauliOperator observable = BuildPlusZLogicalObservable();
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildSingleQubitMemoryBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Noise noise = MakeCodeCapacityNoise();
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  SteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  InitializeSteaneExperiment(
      encoding,
      steaneAccessor,
      noise,
      circuitLayouts,
      initializationObservableConfigs,
      "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const SteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
      noise,
      decoding,
      initialization,
      observable,
      std::nullopt,
      "StabilizerState");

  EXPECT_NEAR(RunTrialExpectationViaEncoding(encoding, noise, decoding, circuitId), 1.0, EXPECTATION_UNITY_TOLERANCE);
  EXPECT_NEAR(trialResult.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE);
}

TEST_F(SteaneValidationTest, MemoryIdealSpam_SampledSingleFaultsCorrectedByNativeDecoder) {
  const ScopedQuietLogging quietLogging;

  constexpr std::size_t sampledSingleFaultShots = 120;
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization = BuildPlusZLogicalInitialization();
  const PauliOperator observable = BuildPlusZLogicalObservable();
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildSingleQubitMemoryBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs = {
          {initialization, {{observable, circuitId}}}};

  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  SteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  std::tuple<double, double, std::size_t> noiseRange{PHENOMENOLOGICAL_NOISE_PARAMETER, PHENOMENOLOGICAL_NOISE_PARAMETER, 1};
  Noise noise("Depolarizing[Phenomenological]", noiseRange);
  noise.localization().UpdateNoiseParameter(PHENOMENOLOGICAL_NOISE_PARAMETER, 1);

  InitializeSteaneExperiment(
      encoding,
      steaneAccessor,
      noise,
      circuitLayouts,
      initializationObservableConfigs,
      "StabilizerState");

  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
  ASSERT_FALSE(faultEvents.empty()) << "Expected phenomenological single-fault branches on encoded memory.";
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      for (const Detector& detector : outcome.detectors) {
        EXPECT_TRUE(
            detector.family == DetectorFamily::XCheck ||
            detector.family == DetectorFamily::ZCheck);
      }
    }
  }

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  decoding.Initialize(faultEvents, noise);

  std::size_t correctedFaultEvents = 0;
  for (std::size_t shot = 0; shot < sampledSingleFaultShots; ++shot) {
    const SampledFaultConfiguration faultConfiguration =
        noise.localization().SampleCircuit().first;
    ASSERT_EQ(CountSampledFaultLocations(faultConfiguration), 1)
        << "Sampled phenomenological trial should localize exactly one fault."
        << " shot=" << shot;
    ASSERT_EQ(CountInjectedFaultOperations(faultConfiguration), 1)
        << "Sampled phenomenological trial should inject exactly one non-identity fault."
        << " shot=" << shot;

    const SteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
        noise,
        decoding,
        initialization,
        observable,
        faultConfiguration,
        "StabilizerState");

    if (std::abs(trialResult.expectation - 1.0) <= SINGLE_FAULT_MEAN_TOLERANCE) {
      ++correctedFaultEvents;
    } else {
      ADD_FAILURE() << "Single-fault trial expectation=" << trialResult.expectation
                    << " detectorFlipCount=" << trialResult.detectorFlips.size()
                    << " shot=" << shot;
    }
  }

  RecordProperty(
      "single_fault_correction_rate",
      static_cast<double>(correctedFaultEvents) /
          sampledSingleFaultShots);
  EXPECT_EQ(correctedFaultEvents, sampledSingleFaultShots)
      << "Native Steane decoder should correct sampled single-fault shots on ideal memory.";
}

TEST_F(SteaneValidationTest, MemoryIdealSpam_FaultCountSweep_CorrectsWeightOneThenDrops) {
  const std::string circuitId = "Memory(+Z)";
  const PauliEigenstate initialization = BuildPlusZLogicalInitialization();
  const PauliOperator observable = BuildPlusZLogicalObservable();
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildSingleQubitMemoryBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs = {
          {initialization, {{observable, circuitId}}}};

  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  SteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  std::tuple<double, double, std::size_t> noiseRange{PHENOMENOLOGICAL_NOISE_PARAMETER, PHENOMENOLOGICAL_NOISE_PARAMETER, 1};
  Noise noise("Depolarizing[Phenomenological]", noiseRange);

  InitializeSteaneExperiment(
      encoding,
      steaneAccessor,
      noise,
      circuitLayouts,
      initializationObservableConfigs,
      "StabilizerState");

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
        std::find(sampledFaultCounts.begin(), sampledFaultCounts.end(), faultCount) ==
            sampledFaultCounts.end()) {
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
    const double meanExpectation = SampleMeanExpectation(
        [&]() {
          const SteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
              noise,
              decoding,
              initialization,
              observable,
              std::nullopt,
              "StabilizerState");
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
  EXPECT_TRUE(observedDrop)
      << "Average logical +Z expectation should decrease once multiple faults are injected.";
}

TEST_F(SteaneValidationTest, GateLevelMemoryPauliComponentsNativeFaultCountsCorrectOneThenDropAtTwo) {
  const ScopedQuietLogging quietLogging;

  constexpr double gateLevelNoiseParameter = 1e-3;
  constexpr int zeroFaultShots = 4;
  constexpr int oneFaultShots = 120;
  constexpr std::size_t twoFaultShots = 240;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{
      gateLevelNoiseParameter,
      gateLevelNoiseParameter,
      1};

  for (const std::string& eigenstate : SteaneMemoryPauliEigenstates()) {
    const std::string circuitId = "Memory(" + eigenstate + ")";
    const PauliEigenstate initialization = BuildLogicalMemoryInitialization(eigenstate);
    const PauliOperator observable = BuildLogicalMemoryObservable(eigenstate);
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {circuitId, BuildSingleQubitMemoryBody()}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        initializationObservableConfigs = {
            {initialization, {{observable, circuitId}}}};

    Encoding encoding("SteaneCode(1|3)", "StabilizerState");
    SteaneValidationAccessor steaneAccessor("1|3", "StabilizerState");
    Noise noise("Depolarizing[GateLevel]", fixedNoiseRange);
    noise.localization().UpdateNoiseParameter(gateLevelNoiseParameter, 1);
    InitializeSteaneExperiment(
        encoding,
        steaneAccessor,
        noise,
        circuitLayouts,
        initializationObservableConfigs,
        "StabilizerState");

    const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
    ASSERT_FALSE(faultEvents.empty()) << "Expected gate-level fault branches for " << circuitId;

    Decoding decoding({NATIVE_DECODER_IDENTIFIER});
    decoding.Initialize(faultEvents, noise);

    for (const std::size_t faultCount : {std::size_t{0}, std::size_t{1}}) {
      const std::size_t shots = faultCount == 0 ? zeroFaultShots : oneFaultShots;
      noise.localization().UpdateNoiseParameter(gateLevelNoiseParameter, faultCount);
      noise.localization().ConstructNoiseMap(encoding, noise);

      for (std::size_t shot = 0; shot < shots; ++shot) {
        const SampledFaultConfiguration faultConfiguration =
            noise.localization().SampleCircuit().first;
        ASSERT_EQ(CountSampledFaultLocations(faultConfiguration), faultCount)
            << circuitId << " sampled the wrong number of gate-level fault locations."
            << " faultCount=" << faultCount << " shot=" << shot;
        ASSERT_EQ(CountInjectedFaultOperations(faultConfiguration), faultCount)
            << circuitId << " sampled a depolarizing identity inside the fixed fault-count stratum."
            << " faultCount=" << faultCount << " shot=" << shot;

        const SteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
            noise,
            decoding,
            initialization,
            observable,
            faultConfiguration,
            "StabilizerState");
        if (faultCount == 0) {
          EXPECT_TRUE(trialResult.detectorFlips.empty())
              << circuitId << " zero-fault gate-level memory should not report detector flips."
              << " shot=" << shot;
          for (const std::int8_t syndromeSign : trialResult.latestBodySyndromeSigns) {
            EXPECT_EQ(syndromeSign, 1)
                << circuitId << " zero-fault body syndrome should remain in the +1 codespace."
                << " shot=" << shot;
          }
        }
        ASSERT_NEAR(trialResult.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE)
            << circuitId << " native decoder should preserve the ideal observable with "
            << faultCount << " sampled gate-level faults."
            << " shot=" << shot
            << " decoder=" << trialResult.decoderIdentifier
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
      const SampledFaultConfiguration faultConfiguration =
          noise.localization().SampleCircuit().first;
      ASSERT_EQ(CountSampledFaultLocations(faultConfiguration), 2)
          << circuitId << " sampled the wrong number of two-fault locations.";
      ASSERT_EQ(CountInjectedFaultOperations(faultConfiguration), 2)
          << circuitId << " sampled a depolarizing identity inside the two-fault stratum.";

      const SteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
          noise,
          decoding,
          initialization,
          observable,
          faultConfiguration,
          "StabilizerState");
      twoFaultExpectationSum += trialResult.expectation;
      if (std::abs(trialResult.expectation - 1.0) > EXPECTATION_UNITY_TOLERANCE) {
        ++twoFaultDeviationCount;
      }
    }
    const double twoFaultMean = twoFaultExpectationSum / twoFaultShots;
    EXPECT_GT(twoFaultDeviationCount, 0)
        << circuitId << " should expose native-decoded two-fault logical deviations over sampled shots.";
    EXPECT_LT(twoFaultMean, 1.0)
        << circuitId << " two-fault mean should not match the ideal zero- and one-fault expectation.";
  }
}

TEST_F(SteaneValidationTest, ZZ_FaultFreeSingleQubitBrickwork_NoDetectorFlips) {
  const std::string circuitId = "BrickworkClifford_1x5";
  const PauliEigenstate initialization = PauliEigenstate{};
  const PauliOperator observable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildDeterministicBrickworkClifford(1, BRICKWORK_DEPTH)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Noise noise = MakeCodeCapacityNoise();
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  SteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  InitializeSteaneExperiment(
      encoding,
      steaneAccessor,
      noise,
      circuitLayouts,
      initializationObservableConfigs,
      "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const SteaneTrialResult trialResult = steaneAccessor.RunConfiguredTrial(
      noise,
      decoding,
      initialization,
      observable,
      std::nullopt,
      "StabilizerState");

  EXPECT_NEAR(RunTrialExpectationViaEncoding(encoding, noise, decoding, circuitId), 1.0, EXPECTATION_UNITY_TOLERANCE);
  EXPECT_NEAR(trialResult.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE);
  EXPECT_TRUE(trialResult.detectorFlips.empty());
}

TEST_F(SteaneValidationTest, ZZ_FaultFreeFiveQubitBrickworkClifford_NoDetectorFlips) {
  const std::string circuitId = "BrickworkClifford_5x5";
  const PauliEigenstate initialization = PauliEigenstate{};
  const PauliOperator registerFidelityObservable{false, {}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, BuildDeterministicBrickworkClifford(BRICKWORK_NUM_QUBITS, BRICKWORK_DEPTH)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs = {
          {initialization, {{registerFidelityObservable, circuitId}}}};

  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  SteaneValidationAccessor steaneAccessor("1|1", "StabilizerState");
  Noise noise = MakeCodeCapacityNoise();

  InitializeSteaneExperiment(
      encoding,
      steaneAccessor,
      noise,
      circuitLayouts,
      initializationObservableConfigs,
      "StabilizerState");

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const SteaneTrialResult brickworkTrial = steaneAccessor.RunConfiguredTrial(
      noise,
      decoding,
      initialization,
      registerFidelityObservable,
      std::nullopt,
      "StabilizerState");

  RecordProperty("five_qubit_brickwork_detector_flip_count", std::to_string(brickworkTrial.detectorFlips.size()));
  RecordProperty("five_qubit_brickwork_expectation", brickworkTrial.expectation);
  EXPECT_NEAR(brickworkTrial.expectation, 1.0, EXPECTATION_UNITY_TOLERANCE);
  EXPECT_TRUE(brickworkTrial.detectorFlips.empty());
}
