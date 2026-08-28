////////////////////////////////////////////////////////////
/// @file test_encoding_bell_observable.cpp
/// @brief Bell-state preparation with +ZZ observable expectation tests for None and CliNR.
///
/// Verifies that noiseless runs return trialExpectation == 1.0 when the logical
/// circuit prepares |Phi+> and the observable is +Z0 Z1.
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <filesystem>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr const char* BELL_PLUS_ZZ_CIRCUIT_ID = "BellPhiPlus_PlusZZ";

CircuitLayout BuildLogicalBellPrepBody() {
  CircuitLayout layout;
  layout.push_back({{"H", {{0}}}});
  layout.push_back({{"CNOT", {{0}, {1}}}});
  return layout;
}

PauliOperator MakeObservablePlusZZ() {
  return PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
}

PauliOperator MakeObservableMinusZZ() {
  return PauliOperator{true, {{{0}, 'Z'}, {{1}, 'Z'}}};
}

std::vector<QubitCoordinates> MakeTwoLogicalQubits() {
  return {{{0}}, {{1}}};
}

void BuildBellPlusZZInitializeInputs(
    std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>& initObs,
    std::unordered_map<std::string, std::vector<QubitCoordinates>>& logicalQubits,
    std::unordered_map<std::string, int>& circuitInfo,
    const CircuitLayout& body) {
  circuitLayouts.clear();
  initObs.clear();
  logicalQubits.clear();
  circuitInfo.clear();

  circuitLayouts[BELL_PLUS_ZZ_CIRCUIT_ID] = body;
  initObs[PauliEigenstate{}] = {{MakeObservablePlusZZ(), BELL_PLUS_ZZ_CIRCUIT_ID}};
  logicalQubits[BELL_PLUS_ZZ_CIRCUIT_ID] = MakeTwoLogicalQubits();
  circuitInfo[BELL_PLUS_ZZ_CIRCUIT_ID] = 2;
}

Noise MakeNoiselessDepolarizing() {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);
  return noise;
}

double RunSingleShot(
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

void RemoveCliNRStabilizerCache(
    const std::string& encodingScheme,
    const std::string& circuitConfigName) {
  const std::filesystem::path path = GetEncodingsPath() / FilesystemPathSanitizer(encodingScheme) /
      FilesystemPathSanitizer(circuitConfigName);
  std::error_code ec;
  (void)std::filesystem::remove_all(path, ec);
}

}  // namespace

TEST(NoneEncodingBellObservable, PhiPlus_PlusZZ_NoiselessExpectationOne) {
  Noise noise = MakeNoiselessDepolarizing();
  Encoding enc("None");

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  BuildBellPlusZZInitializeInputs(
      circuitLayouts, initObs, logicalQubits, circuitInfo, BuildLogicalBellPrepBody());

  enc().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(enc, noise);
  noise.localization().ConstructNoiseMap(enc, noise);

  for (std::size_t shot = 0; shot < 30; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    const double expectation = RunSingleShot(enc, noise, BELL_PLUS_ZZ_CIRCUIT_ID);
    EXPECT_DOUBLE_EQ(expectation, 1.0);
  }
}

TEST(NoneEncodingBellObservable, PhiPlus_MinusZZ_NoiselessExpectationZero) {
  Noise noise = MakeNoiselessDepolarizing();
  Encoding enc("None");

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;

  circuitLayouts[BELL_PLUS_ZZ_CIRCUIT_ID] = BuildLogicalBellPrepBody();
  initObs[PauliEigenstate{}] = {{MakeObservableMinusZZ(), BELL_PLUS_ZZ_CIRCUIT_ID}};
  logicalQubits[BELL_PLUS_ZZ_CIRCUIT_ID] = MakeTwoLogicalQubits();
  circuitInfo[BELL_PLUS_ZZ_CIRCUIT_ID] = 2;

  enc().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(enc, noise);
  noise.localization().ConstructNoiseMap(enc, noise);

  for (std::size_t shot = 0; shot < 10; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    const double expectation = RunSingleShot(enc, noise, BELL_PLUS_ZZ_CIRCUIT_ID);
    EXPECT_DOUBLE_EQ(expectation, 0.0);
  }
}

class CliNREncodingBellObservableTest : public ::testing::TestWithParam<std::string> {};

TEST_P(CliNREncodingBellObservableTest, PhiPlus_PlusZZ_NoiselessExpectationOne) {
  const std::string& encodingScheme = GetParam();
  SCOPED_TRACE("encodingScheme=" + encodingScheme);
  RemoveCliNRStabilizerCache(encodingScheme, BELL_PLUS_ZZ_CIRCUIT_ID);

  Noise noise = MakeNoiselessDepolarizing();
  Encoding enc(encodingScheme);

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  BuildBellPlusZZInitializeInputs(
      circuitLayouts, initObs, logicalQubits, circuitInfo, BuildLogicalBellPrepBody());

  enc().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(enc, noise);
  noise.localization().ConstructNoiseMap(enc, noise);

  for (std::size_t shot = 0; shot < 50; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    const double expectation = RunSingleShot(enc, noise, BELL_PLUS_ZZ_CIRCUIT_ID);
    EXPECT_DOUBLE_EQ(expectation, 1.0);
  }
}

INSTANTIATE_TEST_SUITE_P(
    GateOverhead,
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
