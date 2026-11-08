////////////////////////////////////////////////////////////
/// @file test_encoding_bell_observable.cpp
/// @brief Bell preparation, fidelity and correlation execution across encodings and backends.
///
/// Covers BellPair readouts, SPAM layouts, injected Paulis and depolarizing noise,
/// plus direct signed-ZZ encoding fixtures for None and CliNR.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <test_paths.hpp>
#include <tuple>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief All Bell targets/readouts return one at zero noise on each selectable simulator.
///
/// Uses None encoding, including target-signed negative-parity projectors.
////////////////////////////////////////////////////////////
TEST(BellPairIntegration, IdealTargetsAcrossDirectBackends) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    for (const std::string target : {"Phi+", "Phi-", "Psi+", "Psi-"}) {
      for (const std::string suffix : {"", "|XX", "|YY", "|ZZ"}) {
        const auto id = "BellPair(" + target + suffix + ")";
        SCOPED_TRACE(id + " " + backend);
        Circuit circuit(
            id,
            "Depolarizing[CircuitLevel(0)]",
            {0, 0, 1},
            "ChannelInfidelity(WRST)",
            "None",
            {NATIVE_DECODER_IDENTIFIER},
            backend,
            false);
        circuit().noise.localization().UpdateNoiseParameter(0, 0);
        circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
        for (int shot = 0; shot < 4; ++shot) {
          const auto result = circuit().Run(backend);
          EXPECT_NEAR(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).at(0).trialExpectation, 1, 1e-12);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Encoded fidelity and YY readout preserve all four signed Bell inputs.
///
/// Checks Native on CliNR, Steane and FourTwoTwo, and MWPM on surface d=3 at zero noise.
/// Empty-fault Phi+/Psi- MWPM traces test context handling; correction performance is untested.
////////////////////////////////////////////////////////////
TEST(BellPairIntegration, EncodedSignedTargetsAndSurfaceMwpm) {
  for (const std::string encoding : {"CliNR(2|1)", "SteaneCode(1|3)", "FourTwoTwoCode(1)", "RotatedSurfaceCode(3)"}) {
    for (const std::string target : {"Phi+", "Phi-", "Psi+", "Psi-"}) {
      for (const std::string suffix : {"", "|YY"}) {
        const auto id = "BellPair(" + target + suffix + ")";
        SCOPED_TRACE(encoding + " " + id);
        const std::string decoder = (encoding.starts_with("RotatedSurfaceCode") ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
        Circuit circuit(
            id,
            "Depolarizing[CodeCapacity]",
            {0, 0, 1},
            "ChannelInfidelity(WRST)",
            encoding,
            {decoder},
            "StabilizerState",
            false);
        circuit().noise.localization().UpdateNoiseParameter(0, 0);
        circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
        for (int shot = 0; shot < 4; ++shot) {
          const auto result = circuit().Run("StabilizerState");
          EXPECT_NEAR(result.acceptedTrials.at(decoder).at(id).at(0).trialExpectation, 1, 1e-12);
        }
      }
    }
  }
  for (const std::string target : {"Phi+", "Psi-"}) {
    const auto id = "BellPair(" + target + ")";
    Circuit circuit(
        id,
        "Depolarizing[CodeCapacity]",
        {1e-3, 1e-3, 1},
        "ChannelInfidelity(WRST)",
        "RotatedSurfaceCode(3)",
        {"MWPM"},
        "StabilizerState",
        false);
    circuit().noise.localization().UpdateNoiseParameter(1e-3, 0);
    circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
    const auto trace = circuit().encoding().TraceFaultConfiguration(
        id, {}, circuit().noise, circuit().decoding, "StabilizerState", 731);
    ASSERT_TRUE(trace.accepted);
    EXPECT_DOUBLE_EQ(trace.expectations.at("MWPM"), 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief A final Pauli changes Bell fidelity and two correlations, preserving the third.
///
/// Inserts X/Y/Z on qubit 0 after CNOT for every unencoded target. Checks
/// F = (q_XX + q_YY + q_ZZ - 1)/2 against joint fidelity; one correct parity
/// alone does not establish Bell fidelity.
////////////////////////////////////////////////////////////
TEST(BellPairIntegration, FinalPauliErrorsDistinguishFidelityFromParity) {
  for (const std::string target : {"Phi+", "Phi-", "Psi+", "Psi-"}) {
    for (const std::string fault : {"X", "Y", "Z"}) {
      double fidelity = 0;
      double successes = 0;
      for (const std::string suffix : {"", "|XX", "|YY", "|ZZ"}) {
        const auto id = "BellPair(" + target + suffix + ")";
        SCOPED_TRACE(id + " fault=" + fault);
        Circuit circuit(
            id,
            "Depolarizing[CircuitLevel(0)]",
            {0.01, 0.01, 1},
            "ChannelInfidelity(WRST)",
            "None",
            {NATIVE_DECODER_IDENTIFIER},
            "StabilizerState",
            false);
        const auto& schedule = circuit().noise.localization().GetEncodedLocalizedSchedule();
        circuit().noise.localization().UpdateNoiseParameter(0.01, 1);
        circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
        const auto found = std::find_if(schedule.begin(), schedule.end(), [](const auto& site) {
          return site.first.operationType == "CNOT" && site.first.qubits == std::vector<QubitCoordinates>{{0}};
        });
        ASSERT_NE(found, schedule.end());
        SampledFaultConfiguration faults;
        auto& slot = faults[found->first.cycleIndex].second;
        slot.first.push_back(static_cast<std::size_t>(found - schedule.begin()));
        slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at(fault));
        const auto trace = circuit().encoding().TraceFaultConfiguration(
            id, faults, circuit().noise, circuit().decoding, "StabilizerState", 42);
        ASSERT_TRUE(trace.accepted);
        const double result = trace.expectations.at(NATIVE_DECODER_IDENTIFIER);
        if (suffix.empty()) {
          fidelity = result;
          EXPECT_DOUBLE_EQ(result, 0);
        } else {
          successes += result;
          EXPECT_DOUBLE_EQ(result, (suffix[1] == fault[0]) ? 1 : 0);
        }
      }
      EXPECT_DOUBLE_EQ(fidelity, (successes - 1) / 2);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Explicit SPAM layouts preserve target fidelity and YY success at zero noise.
///
/// Enables noisy logical endpoints at zero physical strength, testing explicit
/// boundary execution and joint return to nonzero inputs. SPAM robustness is untested.
////////////////////////////////////////////////////////////
TEST(BellPairIntegration, ExplicitPreparationAndAnalysisAcrossBackends) {
  const auto noiseId = WriteTestNoiseConfigFile("bell_spam_execution.json", R"({
    "useTwoQubitChannels": false, "relativePhysicalMetricValues": true,
    "logicalNoise": {"gates":"ALL", "initialization":true, "measurement":true},
    "physicalNoise": [{"gateType":"I", "channel":"Depolarizing", "channelInfidelity":1.0}]
  })");
  for (const auto& [encoding, backend] : std::vector<std::pair<std::string, std::string>>{
           {"None", "StabilizerState"},
           {"None", "StateVector"},
           {"None", "DensityMatrix"},
           {"CliNR(2|1)", "StabilizerState"},
           {"SteaneCode(1|3)", "StabilizerState"},
           {"FourTwoTwoCode(1)", "StabilizerState"},
           {"RotatedSurfaceCode(3)", "StabilizerState"},
           {"None", "FrameFactoredStateVector"},
           {"CliNR(2|1)", "FrameFactoredStateVector"},
           {"SteaneCode(1|3)", "FrameFactoredStateVector"},
           {"FourTwoTwoCode(1)", "FrameFactoredStateVector"},
           {"RotatedSurfaceCode(3)", "FrameFactoredStateVector"}}) {
    for (const std::string target : {"Phi+", "Phi-", "Psi+", "Psi-"}) {
      for (const std::string suffix : {"", "|YY"}) {
        const auto id = "BellPair(" + target + suffix + ")";
        SCOPED_TRACE(id + " " + encoding + " " + backend);
        // Surface preparation/readout is checked through the internal uncorrected
        // baseline; this zero-fault test does not require decoder calibration.
        const std::vector<std::string> decoders =
            (encoding.starts_with("RotatedSurfaceCode") ? std::vector<std::string>{}
                                                        : std::vector<std::string>{NATIVE_DECODER_IDENTIFIER});
        Circuit circuit(id, noiseId, {0, 0, 1}, "ChannelInfidelity(WRST)", encoding, decoders, backend, false);
        circuit().noise.localization().UpdateNoiseParameter(0, 0);
        circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
        const auto result = circuit().Run(backend);
        EXPECT_NEAR(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).at(0).trialExpectation, 1, 1e-12);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Stratified stabilizer sampling and trajectories agree with density-matrix Bell fidelity.
///
/// Density-matrix correlations give F = (q_XX + q_YY + q_ZZ - 1)/2 without sampled
/// terminal measurements. Stabilizer strata are mixed with their physical fault
/// probabilities. For the same None-encoded preparation, sampled fidelity must
/// agree within six binomial standard errors plus one-shot resolution.
////////////////////////////////////////////////////////////
TEST(BellPairIntegration, DepolarizingFidelityMatchesDensityReference) {
  constexpr std::size_t shots = 4096;
  for (const double strength : {0.02, 0.1}) {
    for (const std::string target : {"Phi+", "Psi-"}) {
      double reference = -0.5;
      for (const std::string axis : {"XX", "YY", "ZZ"}) {
        const auto id = "BellPair(" + target + "|" + axis + ")";
        Circuit circuit(
            id,
            "Depolarizing[CircuitLevel(0)]",
            {strength, strength, 1},
            "ChannelInfidelity(WRST)",
            "None",
            {NATIVE_DECODER_IDENTIFIER},
            "DensityMatrix",
            false);
        circuit().noise.localization().UpdateNoiseParameter(strength, 0);
        circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
        reference += 0.5 *
            circuit().Run("DensityMatrix").acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).at(0).trialExpectation;
      }
      ASSERT_GT(reference, 0.25);
      ASSERT_LT(reference, 1.0);
      for (const std::string backend :
           {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
        SCOPED_TRACE(target + " " + backend + " p=" + std::to_string(strength));
        const auto id = "BellPair(" + target + ")";
        Circuit circuit(
            id,
            "Depolarizing[CircuitLevel(0)]",
            {strength, strength, 1},
            "ChannelInfidelity(WRST)",
            "None",
            {NATIVE_DECODER_IDENTIFIER},
            backend,
            false);
        circuit().noise.localization().UpdateNoiseParameter(strength, 0);
        const auto distribution = circuit().noise.localization().CalculateFaultDistribution(circuit().noise, strength);
        circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
        std::vector<double> probabilities;
        for (const auto& [k, probability] : distribution) {
          probabilities.push_back(probability);
        }
        std::discrete_distribution<std::size_t> sample(probabilities.begin(), probabilities.end());
        std::mt19937_64 rng(731);
        double sum = 0;
        for (std::size_t shot = 0; shot < shots; ++shot) {
          const auto k = ((backend == "StabilizerState") ? distribution.at(sample(rng)).first : 0);
          circuit().noise.localization().UpdateNoiseParameter(strength, k);
          const auto result = circuit().Run(backend);
          const auto& trial = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).at(0);
          EXPECT_DOUBLE_EQ(trial.trialWeight, 1.0);
          sum += trial.trialExpectation;
        }
        EXPECT_NEAR(sum / shots, reference, 6 * std::sqrt(reference * (1 - reference) / shots) + 1.0 / shots);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Circuit key used for the positive Bell/ZZ fixture.
////////////////////////////////////////////////////////////
constexpr const char* BELL_PLUS_ZZ_CIRCUIT_ID = "BellPhiPlus_PlusZZ";

////////////////////////////////////////////////////////////
/// @brief Build H on qubit {0} followed by CNOT from {0} to {1}.
///
/// @return Bell-preparation circuit body.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingBellObservableBuildLogicalBellPrepBody() {
  CircuitLayout layout;
  layout.push_back({{"H", {{0}}}});
  layout.push_back({{"CNOT", {{0}, {1}}}});
  return layout;
}

////////////////////////////////////////////////////////////
/// @brief Build positive ZZ on the two logical qubits.
///
/// @return Pauli operator with a positive global sign.
////////////////////////////////////////////////////////////
static PauliOperator TestEncodingBellObservableMakeObservablePlusZZ() {
  return PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
}

////////////////////////////////////////////////////////////
/// @brief Build negative ZZ on the two logical qubits.
///
/// @return Pauli operator with a negative global sign.
////////////////////////////////////////////////////////////
static PauliOperator TestEncodingBellObservableMakeObservableMinusZZ() {
  return PauliOperator{true, {{{0}, 'Z'}, {{1}, 'Z'}}};
}

////////////////////////////////////////////////////////////
/// @brief Build the two logical coordinates {0} and {1}.
///
/// @return Two-coordinate register.
////////////////////////////////////////////////////////////
static std::vector<QubitCoordinates> TestEncodingBellObservableMakeTwoLogicalQubits() {
  return {{{0}}, {{1}}};
}

////////////////////////////////////////////////////////////
/// @brief Populate circuit, initialization/observable, register, and count maps for the Bell fixture.
///
/// @param circuitLayouts Circuit identifiers mapped to their instruction layouts.
/// @param initObs Preparation maps mapped to observable/circuit pairs.
/// @param logicalQubits Logical register coordinates keyed by circuit identifier.
/// @param circuitInfo Circuit identifiers mapped to declared logical-qubit counts.
/// @param body Logical circuit body.
////////////////////////////////////////////////////////////
static void TestEncodingBellObservableBuildBellPlusZZInitializeInputs(
    std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    CircuitConfigurationMap& initObs,
    std::unordered_map<std::string, std::vector<QubitCoordinates>>& logicalQubits,
    std::unordered_map<std::string, int>& circuitInfo,
    const CircuitLayout& body) {
  circuitLayouts.clear();
  initObs.clear();
  logicalQubits.clear();
  circuitInfo.clear();

  circuitLayouts[BELL_PLUS_ZZ_CIRCUIT_ID] = body;
  initObs[PauliEigenstate{}] = {{TestEncodingBellObservableMakeObservablePlusZZ(), BELL_PLUS_ZZ_CIRCUIT_ID}};
  logicalQubits[BELL_PLUS_ZZ_CIRCUIT_ID] = TestEncodingBellObservableMakeTwoLogicalQubits();
  circuitInfo[BELL_PLUS_ZZ_CIRCUIT_ID] = 2;
}

////////////////////////////////////////////////////////////
/// @brief Construct the fixture's depolarizing noise with a zero physical parameter and zero faults.
///
/// @return Zero-strength noise object.
////////////////////////////////////////////////////////////
static Noise TestEncodingBellObservableMakeNoiselessDepolarizing() {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);
  return noise;
}

////////////////////////////////////////////////////////////
/// @brief Run one accepted native-decoder trial and require its circuit entry to exist.
///
/// @param enc Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param circuitConfig Circuit configuration identifier.
/// @param simulatorIdentifier Simulator backend identifier.
/// @return Accepted trial's signed-observable +1 outcome probability.
////////////////////////////////////////////////////////////
static double TestEncodingBellObservableRunSingleShot(
    Encoding& enc,
    Noise& noise,
    const std::string& circuitConfig,
    const std::string& simulatorIdentifier = "StabilizerState") {
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto results = enc().Run(noise, decoding, simulatorIdentifier);
  if (!results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER)) {
    throw std::runtime_error("RunSingleShot: missing native decoder key");
  }
  const auto& byCircuit = results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
  if (!byCircuit.contains(circuitConfig)) {
    throw std::runtime_error("RunSingleShot: missing circuit result for config: " + circuitConfig);
  }
  return byCircuit.at(circuitConfig).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Remove the encoding/circuit fixture path beneath the encoding resource directory.
///
/// @param encodingScheme Encoding identifier.
/// @param circuitConfigName Circuit configuration identifier used in the resource path.
////////////////////////////////////////////////////////////
static void TestEncodingBellObservableRemoveCliNRStabilizerCache(
    const std::string& encodingScheme,
    const std::string& circuitConfigName) {
  const std::filesystem::path path =
      GetEncodingsPath() / FilesystemPathSanitizer(encodingScheme) / FilesystemPathSanitizer(circuitConfigName);
  std::error_code ec;
  (void)std::filesystem::remove_all(path, ec);
}

////////////////////////////////////////////////////////////
/// @brief Verify unit probability for the +ZZ projector on a noiseless Bell state.
////////////////////////////////////////////////////////////
TEST(NoneEncodingBellObservable, PhiPlus_PlusZZ_NoiselessExpectationOne) {
  Noise noise = TestEncodingBellObservableMakeNoiselessDepolarizing();
  Encoding enc("None");

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  TestEncodingBellObservableBuildBellPlusZZInitializeInputs(
      circuitLayouts, initObs, logicalQubits, circuitInfo, TestEncodingBellObservableBuildLogicalBellPrepBody());

  enc().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(enc, noise);
  noise.localization().ConstructNoiseMap(enc, noise);

  for (std::size_t shot = 0; shot < 30; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    const double expectation = TestEncodingBellObservableRunSingleShot(enc, noise, BELL_PLUS_ZZ_CIRCUIT_ID);
    EXPECT_DOUBLE_EQ(expectation, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify zero probability for the -ZZ projector on a noiseless Bell state.
////////////////////////////////////////////////////////////
TEST(NoneEncodingBellObservable, PhiPlus_MinusZZ_NoiselessExpectationZero) {
  Noise noise = TestEncodingBellObservableMakeNoiselessDepolarizing();
  Encoding enc("None");

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;

  circuitLayouts[BELL_PLUS_ZZ_CIRCUIT_ID] = TestEncodingBellObservableBuildLogicalBellPrepBody();
  initObs[PauliEigenstate{}] = {{TestEncodingBellObservableMakeObservableMinusZZ(), BELL_PLUS_ZZ_CIRCUIT_ID}};
  logicalQubits[BELL_PLUS_ZZ_CIRCUIT_ID] = TestEncodingBellObservableMakeTwoLogicalQubits();
  circuitInfo[BELL_PLUS_ZZ_CIRCUIT_ID] = 2;

  enc().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(enc, noise);
  noise.localization().ConstructNoiseMap(enc, noise);

  for (std::size_t shot = 0; shot < 10; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    const double expectation = TestEncodingBellObservableRunSingleShot(enc, noise, BELL_PLUS_ZZ_CIRCUIT_ID);
    EXPECT_DOUBLE_EQ(expectation, 0.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Bell-observable tests parameterized by the CliNR encoding identifier.
////////////////////////////////////////////////////////////
class CliNREncodingBellObservableTest : public ::testing::TestWithParam<std::string> {};

////////////////////////////////////////////////////////////
/// @brief Verify CliNR preserves the noiseless Bell state's +ZZ probability.
////////////////////////////////////////////////////////////
TEST_P(CliNREncodingBellObservableTest, PhiPlus_PlusZZ_NoiselessExpectationOne) {
  const std::string& encodingScheme = GetParam();
  SCOPED_TRACE("encodingScheme=" + encodingScheme);
  TestEncodingBellObservableRemoveCliNRStabilizerCache(encodingScheme, BELL_PLUS_ZZ_CIRCUIT_ID);

  Noise noise = TestEncodingBellObservableMakeNoiselessDepolarizing();
  Encoding enc(encodingScheme);

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  TestEncodingBellObservableBuildBellPlusZZInitializeInputs(
      circuitLayouts, initObs, logicalQubits, circuitInfo, TestEncodingBellObservableBuildLogicalBellPrepBody());

  enc().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(enc, noise);
  noise.localization().ConstructNoiseMap(enc, noise);

  for (std::size_t shot = 0; shot < 50; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    const double expectation = TestEncodingBellObservableRunSingleShot(enc, noise, BELL_PLUS_ZZ_CIRCUIT_ID);
    EXPECT_DOUBLE_EQ(expectation, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Register the CliNR identifiers used by the Bell-observable tests.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    SubcircuitCount,
    CliNREncodingBellObservableTest,
    ::testing::Values("CliNR(2.0|1)", "CliNR(4.0|1)"),
    [](const ::testing::TestParamInfo<std::string>& info) {
      std::string label = info.param;
      for (char& c : label) {
        if (c == '(' || c == ')' || c == '|' || c == '.') {
          c = '_';
        }
      }
      return label;
    });
