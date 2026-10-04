////////////////////////////////////////////////////////////
/// @file test_encoding_bell_observable.cpp
/// @brief Bell-state signed-ZZ probability tests for None and CliNR.
///
/// Verifies trialExpectation == 1.0 for the +ZZ projector on |Phi+>, and 0.0
/// for the -ZZ projector in the direct-encoding case.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <filesystem>
#include <gtest/gtest.h>
#include <string>
#include <tuple>
#include <vector>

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
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>>& initObs,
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
  return byCircuit.at(circuitConfig).trialExpectation;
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
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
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
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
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
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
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
