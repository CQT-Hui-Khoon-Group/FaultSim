////////////////////////////////////////////////////////////
/// @file test_encoding_quest_noise.cpp
/// @brief Integration tests: None encoding runs with localized noise on QuEST simulators.
///
/// Exercises StateVector, FrameFactoredStateVector, and DensityMatrix under multiple noise schemes
/// with random brickwork logical bodies at qubit budgets suited to each backend.
/// Those larger-register cases are execution smoke tests. A separate fixed-circuit comparison
/// checks deterministic Pauli expectations across the two direct backends under unitary noise.
///
/// CliNR on QuEST backends is covered by `CliNRSimulatorBackendTest` in
/// `test_encoding_clinr.cpp`; this file exercises only direct encoding.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Circuit key shared by the brickwork test inputs and expected results.
////////////////////////////////////////////////////////////
constexpr const char* BRICKWORK_CIRCUIT_ID = "BrickworkLogical";

////////////////////////////////////////////////////////////
/// @brief Number of accepted trials requested per parameterized case.
////////////////////////////////////////////////////////////
constexpr std::size_t SHOTS_PER_CASE = 3;

////////////////////////////////////////////////////////////
/// @brief Absolute roundoff allowance for direct-backend probability bounds.
///
/// Unitary products and Pauli contractions can differ from an exact endpoint
/// by a few floating-point ulps. This tolerance accounts only for floating-point error;
/// finite-value checks and the independent backend comparison remain separate.
////////////////////////////////////////////////////////////
constexpr double QUEST_PROBABILITY_ROUNDOFF_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Backend, encoding, noise, and circuit dimensions for one QuEST workload.
////////////////////////////////////////////////////////////
struct TestEncodingQuestNoiseQuestEncodingNoiseCase {
    ////////////////////////////////////////////////////////////
    /// @brief Encoding identifier for this parameterized case.
    ////////////////////////////////////////////////////////////
    std::string encodingScheme;

    ////////////////////////////////////////////////////////////
    /// @brief Simulator backend identifier for this parameterized case.
    ////////////////////////////////////////////////////////////
    std::string simulatorIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Noise identifier for this parameterized case.
    ////////////////////////////////////////////////////////////
    std::string noiseScheme;

    ////////////////////////////////////////////////////////////
    /// @brief Logical register width for this workload.
    ////////////////////////////////////////////////////////////
    int logicalQubits = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Number of generated brickwork cycles.
    ////////////////////////////////////////////////////////////
    int brickworkDepth = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Build a readable label for a backend, encoding, and noise test case.
    ///
    /// @return Combined case label.
    ////////////////////////////////////////////////////////////
    std::string Label() const {
      std::ostringstream label;
      label << encodingScheme << "__" << simulatorIdentifier << "__" << noiseScheme << "__n" << logicalQubits << "__d"
            << brickworkDepth;
      return label.str();
    }
};

////////////////////////////////////////////////////////////
/// @brief Enumerate direct-encoding workloads supported by the dense and factored backends.
///
/// @return Unitary and Kraus-trajectory statevector cases and matching density-matrix channels.
////////////////////////////////////////////////////////////
static std::vector<TestEncodingQuestNoiseQuestEncodingNoiseCase> TestEncodingQuestNoiseBuildQuestEncodingNoiseCases() {
  std::vector<TestEncodingQuestNoiseQuestEncodingNoiseCase> cases;

  const std::vector<std::string> stateVectorNoiseSchemes = {
      "Unitary(Z)[GateLevel]", "Unitary(X)[GateLevel]", "AmplitudeDamping[GateLevel]", "Depolarizing[GateLevel]"};
  const std::vector<std::string> densityMatrixNoiseSchemes = {
      "Unitary(Z)[GateLevel]", "Depolarizing(X:1|Y:1|Z:1)[GateLevel]", "AmplitudeDamping[GateLevel]"};

  for (const auto& noiseScheme : stateVectorNoiseSchemes) {
    cases.push_back({"None", "StateVector", noiseScheme, 11, 4});
    cases.push_back({"None", "FrameFactoredStateVector", noiseScheme, 11, 4});
  }
  for (const auto& noiseScheme : densityMatrixNoiseSchemes) {
    cases.push_back({"None", "DensityMatrix", noiseScheme, 8, 4});
  }

  return cases;
}

////////////////////////////////////////////////////////////
/// @brief Build explicit +Z preparations on consecutive logical coordinates.
///
/// @param numQubits Number of qubits in the test register.
/// @return Register-wide preparation map.
////////////////////////////////////////////////////////////
static PauliEigenstate TestEncodingQuestNoiseBuildPlusZRegister(const std::size_t numQubits) {
  PauliEigenstate init;
  for (std::size_t q = 0; q < numQubits; ++q) {
    init[{static_cast<std::uint16_t>(q)}] = {'Z', true};
  }
  return init;
}

////////////////////////////////////////////////////////////
/// @brief Clear and populate circuit, preparation/readout, register, and count maps for the brickwork fixture.
///
/// @param body Logical circuit body.
/// @param numQubits Number of qubits in the test register.
/// @param circuitLayouts Circuit identifiers mapped to their instruction layouts.
/// @param initObs Preparation maps mapped to observable/circuit pairs.
/// @param logicalQubits Logical register coordinates, keyed by circuit when a map is supplied.
/// @param circuitInfo Circuit identifiers mapped to declared logical-qubit counts.
////////////////////////////////////////////////////////////
static void TestEncodingQuestNoiseBuildBrickworkInitializeInputs(
    const CircuitLayout& body,
    const std::size_t numQubits,
    std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>>& initObs,
    std::unordered_map<std::string, std::vector<QubitCoordinates>>& logicalQubits,
    std::unordered_map<std::string, int>& circuitInfo) {
  circuitLayouts.clear();
  initObs.clear();
  logicalQubits.clear();
  circuitInfo.clear();

  circuitLayouts[BRICKWORK_CIRCUIT_ID] = body;
  const PauliEigenstate init = TestEncodingQuestNoiseBuildPlusZRegister(numQubits);
  initObs[init] = {{PauliOperator{false, {}}, BRICKWORK_CIRCUIT_ID}};

  logicalQubits[BRICKWORK_CIRCUIT_ID].reserve(numQubits);
  for (std::size_t q = 0; q < numQubits; ++q) {
    logicalQubits[BRICKWORK_CIRCUIT_ID].push_back({{static_cast<std::uint16_t>(q)}});
  }
  circuitInfo[BRICKWORK_CIRCUIT_ID] = numQubits;
}

////////////////////////////////////////////////////////////
/// @brief Run the fixture and require its native decoder/circuit result to exist.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param simulatorIdentifier Simulator backend identifier.
/// @return Accepted brickwork trial expectation.
////////////////////////////////////////////////////////////
static double TestEncodingQuestNoiseRunNativeExpectation(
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
  return byCircuit.at(BRICKWORK_CIRCUIT_ID).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Initialize the QuEST fixture with ideal SPAM and construct its noise map at 5e-3.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param testCase Parameterized backend/encoding/noise workload.
/// @param body Logical circuit body.
////////////////////////////////////////////////////////////
static void TestEncodingQuestNoiseInitializeEncodingRun(
    Encoding& encoding,
    Noise& noise,
    const TestEncodingQuestNoiseQuestEncodingNoiseCase& testCase,
    const CircuitLayout& body) {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  TestEncodingQuestNoiseBuildBrickworkInitializeInputs(
      body, testCase.logicalQubits, circuitLayouts, initObs, logicalQubits, circuitInfo);

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, testCase.simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(5e-3, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Convert a parameterized noise case to a filesystem-safe test suffix.
///
/// @param info GoogleTest parameter descriptor.
/// @return Sanitized case label.
////////////////////////////////////////////////////////////
static std::string TestEncodingQuestNoiseQuestEncodingNoiseCaseName(
    const testing::TestParamInfo<TestEncodingQuestNoiseQuestEncodingNoiseCase>& info) {
  return FilesystemPathSanitizer(info.param.Label());
}

////////////////////////////////////////////////////////////
/// @brief Parameterized QuEST encoding/noise execution fixture.
////////////////////////////////////////////////////////////
class QuestEncodingNoiseIntegrationTest
    : public ::testing::TestWithParam<TestEncodingQuestNoiseQuestEncodingNoiseCase> {};

////////////////////////////////////////////////////////////
/// @brief Verify brickwork encoding run completes with valid expectation.
////////////////////////////////////////////////////////////
TEST_P(QuestEncodingNoiseIntegrationTest, BrickworkEncodingRunCompletesWithValidExpectation) {
  const TestEncodingQuestNoiseQuestEncodingNoiseCase testCase = GetParam();
  SCOPED_TRACE(testCase.Label());

  const CircuitLayout body = Random::GenerateBrickworkCliffordCircuit(
      static_cast<std::uint64_t>(testCase.logicalQubits), static_cast<std::uint64_t>(testCase.brickworkDepth));

  const std::tuple<double, double, std::size_t> noiseRange = {5e-3, 5e-3, 1};
  Noise noise(testCase.noiseScheme, noiseRange);
  Encoding encoding(testCase.encodingScheme, testCase.simulatorIdentifier);

  ASSERT_NO_THROW({ TestEncodingQuestNoiseInitializeEncodingRun(encoding, noise, testCase, body); });

  for (std::size_t shot = 0; shot < SHOTS_PER_CASE; ++shot) {
    SCOPED_TRACE("shot=" + std::to_string(shot));
    double expectation = 0.0;
    ASSERT_NO_THROW(
        { expectation = TestEncodingQuestNoiseRunNativeExpectation(encoding, noise, testCase.simulatorIdentifier); });
    EXPECT_TRUE(std::isfinite(expectation)) << "Expectation must be finite";
    EXPECT_GE(expectation, -QUEST_PROBABILITY_ROUNDOFF_TOLERANCE);
    EXPECT_LE(expectation, 1.0 + QUEST_PROBABILITY_ROUNDOFF_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Register the supported QuEST backend/noise workloads and their readable names.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    QuestEncodingNoiseMatrix,
    QuestEncodingNoiseIntegrationTest,
    ::testing::ValuesIn(TestEncodingQuestNoiseBuildQuestEncodingNoiseCases()),
    TestEncodingQuestNoiseQuestEncodingNoiseCaseName);

////////////////////////////////////////////////////////////
/// @brief Direct unitary-noise Pauli expectations agree across QuEST backends without sampled readout.
////////////////////////////////////////////////////////////
TEST(QuestEncodingNoiseCrossSimulator, NoneUnitaryNoiseExpectationsAgreeAcrossQuestBackends) {
  constexpr int logicalQubits = 5;
  const CircuitLayout body = {{{"H", {{0}, {2}}}}, {{"CNOT", {{0}, {1}, {2}, {3}}}},
                             {{"S", {{1}}}}, {{"CZ", {{1}, {4}}}}};
  constexpr double infidelity = 5e-3;
  const std::tuple<double, double, std::size_t> noiseRange = {infidelity, infidelity, 1};
  const std::string noiseScheme = "Unitary(Z)[GateLevel]";
  const PauliEigenstate initialization = TestEncodingQuestNoiseBuildPlusZRegister(logicalQubits);
  for (const PauliOperator& observable : std::vector<PauliOperator>{
           {false, {{{0}, 'X'}, {{1}, 'Y'}}}, {false, {{{0}, 'Y'}, {{1}, 'X'}}},
           {false, {{{0}, 'Z'}, {{1}, 'Z'}}}}) {
    std::vector<double> expectations;
    for (const std::string backend : {"StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
      SCOPED_TRACE(backend);
      Noise noise(noiseScheme, noiseRange);
      Encoding encoding("None", backend);
      encoding().Initialize(
          {{BRICKWORK_CIRCUIT_ID, body}}, {{initialization, {{observable, BRICKWORK_CIRCUIT_ID}}}},
          noise, false, false, backend);
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(infidelity, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      const double expectation = TestEncodingQuestNoiseRunNativeExpectation(encoding, noise, backend);
      EXPECT_TRUE(std::isfinite(expectation));
      EXPECT_GE(expectation, -QUEST_PROBABILITY_ROUNDOFF_TOLERANCE);
      EXPECT_LE(expectation, 1.0 + QUEST_PROBABILITY_ROUNDOFF_TOLERANCE);
      expectations.push_back(expectation);
    }
    ASSERT_EQ(expectations.size(), 3U);
    EXPECT_NEAR(expectations[0], expectations[1], 1e-10);
    EXPECT_NEAR(expectations[0], expectations[2], 1e-10);
  }
}
