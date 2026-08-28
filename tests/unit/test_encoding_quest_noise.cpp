////////////////////////////////////////////////////////////
/// @file test_encoding_quest_noise.cpp
/// @brief Integration tests: None encoding runs with localized noise on QuEST simulators.
///
/// Exercises StateVector and DensityMatrix (not StabilizerState) under multiple noise schemes
/// with random brickwork logical bodies at qubit budgets suited to each backend.
///
/// CliNR on QuEST backends is covered by `CliNRSimulatorBackendTest` in
/// `test_encoding_clinr.cpp` (StateVector/DensityMatrix can spin in `CliNR::Run`'s reject loop
/// when combined with gate-level noise maps on the full encoded circuit).
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cstdint>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* BRICKWORK_CIRCUIT_ID = "BrickworkLogical";
constexpr std::size_t SHOTS_PER_CASE = 3;

struct QuestEncodingNoiseCase {
  std::string encodingScheme;
  std::string simulatorIdentifier;
  std::string noiseScheme;
  int logicalQubits = 0;
  int brickworkDepth = 0;

  std::string Label() const {
    std::ostringstream label;
    label << encodingScheme << "__" << simulatorIdentifier << "__" << noiseScheme << "__n"
          << logicalQubits << "__d" << brickworkDepth;
    return label.str();
  }
};

std::vector<QuestEncodingNoiseCase> BuildQuestEncodingNoiseCases() {
  std::vector<QuestEncodingNoiseCase> cases;

  const std::vector<std::string> stateVectorNoiseSchemes = {
      "Unitary(Z)[GateLevel]",
      "Unitary(X)[GateLevel]"};
  const std::vector<std::string> densityMatrixNoiseSchemes = {
      "Unitary(Z)[GateLevel]",
      "Depolarizing(X:1|Y:1|Z:1)[GateLevel]",
      "AmplitudeDamping[GateLevel]"};

  for (const auto& noiseScheme : stateVectorNoiseSchemes) {
    cases.push_back({"None", "StateVector", noiseScheme, 11, 4});
  }
  for (const auto& noiseScheme : densityMatrixNoiseSchemes) {
    cases.push_back({"None", "DensityMatrix", noiseScheme, 8, 4});
  }

  return cases;
}

PauliEigenstate BuildPlusZRegister(const std::size_t numQubits) {
  PauliEigenstate init;
  for (std::size_t q = 0; q < numQubits; ++q) {
    init[{static_cast<std::uint16_t>(q)}] = {'Z', true};
  }
  return init;
}

void BuildBrickworkInitializeInputs(
    const CircuitLayout& body,
    const std::size_t numQubits,
    std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>& initObs,
    std::unordered_map<std::string, std::vector<QubitCoordinates>>& logicalQubits,
    std::unordered_map<std::string, int>& circuitInfo) {
  circuitLayouts.clear();
  initObs.clear();
  logicalQubits.clear();
  circuitInfo.clear();

  circuitLayouts[BRICKWORK_CIRCUIT_ID] = body;
  const PauliEigenstate init = BuildPlusZRegister(numQubits);
  initObs[init] = {{PauliOperator{false, {}}, BRICKWORK_CIRCUIT_ID}};

  logicalQubits[BRICKWORK_CIRCUIT_ID].reserve(numQubits);
  for (std::size_t q = 0; q < numQubits; ++q) {
    logicalQubits[BRICKWORK_CIRCUIT_ID].push_back({{static_cast<std::uint16_t>(q)}});
  }
  circuitInfo[BRICKWORK_CIRCUIT_ID] = numQubits;
}

double RunNativeExpectation(
    Encoding& encoding,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto results = encoding().Run(noise, decoding, simulatorIdentifier);
  if (!results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER)) {
    throw std::runtime_error("RunNativeExpectation: missing native decoder key");
  }
  const auto& byCircuit = results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
  if (!byCircuit.contains(BRICKWORK_CIRCUIT_ID)) {
    throw std::runtime_error("RunNativeExpectation: missing brickwork circuit result");
  }
  return byCircuit.at(BRICKWORK_CIRCUIT_ID).trialExpectation;
}

void InitializeEncodingRun(
    Encoding& encoding,
    Noise& noise,
    const QuestEncodingNoiseCase& testCase,
    const CircuitLayout& body) {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  BuildBrickworkInitializeInputs(
      body,
      testCase.logicalQubits,
      circuitLayouts,
      initObs,
      logicalQubits,
      circuitInfo);

  encoding().Initialize(
      circuitLayouts,
      initObs,
      noise,
      false,
      false,
      testCase.simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(5e-3, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
}

std::string QuestEncodingNoiseCaseName(
    const testing::TestParamInfo<QuestEncodingNoiseCase>& info) {
  return FilesystemPathSanitizer(info.param.Label());
}

}  // namespace

class QuestEncodingNoiseIntegrationTest
    : public ::testing::TestWithParam<QuestEncodingNoiseCase> {};

TEST_P(QuestEncodingNoiseIntegrationTest, BrickworkEncodingRunCompletesWithValidExpectation) {
  const QuestEncodingNoiseCase testCase = GetParam();
  SCOPED_TRACE(testCase.Label());

  const CircuitLayout body = Random::GenerateBrickworkCliffordCircuit(
      static_cast<std::uint64_t>(testCase.logicalQubits),
      static_cast<std::uint64_t>(testCase.brickworkDepth));

  const std::tuple<double, double, std::size_t> noiseRange = {5e-3, 5e-3, 1};
  Noise noise(testCase.noiseScheme, noiseRange);
  Encoding encoding(testCase.encodingScheme, testCase.simulatorIdentifier);

  ASSERT_NO_THROW({ InitializeEncodingRun(encoding, noise, testCase, body); });

  for (std::size_t shot = 0; shot < SHOTS_PER_CASE; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    double expectation = 0.0;
    ASSERT_NO_THROW({ expectation = RunNativeExpectation(encoding, noise, testCase.simulatorIdentifier); });
    EXPECT_TRUE(std::isfinite(expectation)) << "Expectation must be finite";
    EXPECT_GE(expectation, 0.0);
    EXPECT_LE(expectation, 1.0);
  }
}

INSTANTIATE_TEST_SUITE_P(
    QuestEncodingNoiseMatrix,
    QuestEncodingNoiseIntegrationTest,
    ::testing::ValuesIn(BuildQuestEncodingNoiseCases()),
    QuestEncodingNoiseCaseName);

TEST(QuestEncodingNoiseCrossSimulator, NoneBrickworkUnitaryNoiseRunsOnBothQuestBackends) {
  constexpr int logicalQubits = 5;
  constexpr int brickworkDepth = 4;
  const CircuitLayout body = Random::GenerateBrickworkCliffordCircuit(
      logicalQubits,
      brickworkDepth);

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-4, 1};
  const std::string noiseScheme = "Unitary(Z)[GateLevel]";

  Noise noiseStateVector(noiseScheme, noiseRange);
  Noise noiseDensityMatrix(noiseScheme, noiseRange);
  Encoding encodingStateVector("None", "StateVector");
  Encoding encodingDensityMatrix("None", "DensityMatrix");

  const QuestEncodingNoiseCase stateVectorCase{
      "None", "StateVector", noiseScheme, logicalQubits, brickworkDepth};
  const QuestEncodingNoiseCase densityMatrixCase{
      "None", "DensityMatrix", noiseScheme, logicalQubits, brickworkDepth};

  ASSERT_NO_THROW({ InitializeEncodingRun(encodingStateVector, noiseStateVector, stateVectorCase, body); });
  ASSERT_NO_THROW({ InitializeEncodingRun(encodingDensityMatrix, noiseDensityMatrix, densityMatrixCase, body); });

  constexpr std::size_t comparisonShots = 5;
  for (std::size_t shot = 0; shot < comparisonShots; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    const double svExpectation =
        RunNativeExpectation(encodingStateVector, noiseStateVector, "StateVector");
    const double dmExpectation =
        RunNativeExpectation(encodingDensityMatrix, noiseDensityMatrix, "DensityMatrix");
    EXPECT_TRUE(std::isfinite(svExpectation));
    EXPECT_TRUE(std::isfinite(dmExpectation));
    EXPECT_GE(svExpectation, 0.0);
    EXPECT_LE(svExpectation, 1.0);
    EXPECT_GE(dmExpectation, 0.0);
    EXPECT_LE(dmExpectation, 1.0);
  }
}
