////////////////////////////////////////////////////////////
/// @file test_steane_css_initialization.cpp
/// @brief Verifies CSS-style Steane logical initialization (product prep + dual syndromes).
///
/// Checks product-state preparation followed by complementary CSS syndrome
/// measurements. The resulting logical states are validated through stabilizers
/// and observables beyond their computational-basis probabilities.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <string>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Logical block identifier used by the Steane fixture.
////////////////////////////////////////////////////////////
constexpr int STEANE_BLOCK_ID = 0;

////////////////////////////////////////////////////////////
/// @brief Seven data qubits plus four syndrome ancillas.
////////////////////////////////////////////////////////////
constexpr std::uint64_t STEANE_PHYSICAL_QUBIT_COUNT = 11;

////////////////////////////////////////////////////////////
/// @brief Build an identity cycle on logical qubit {0}.
///
/// @return One-cycle identity body.
////////////////////////////////////////////////////////////
static CircuitLayout TestSteaneCssInitializationBuildSingleQubitIdentityBody() {
  return {{{"I", {{0}}}}};
}

////////////////////////////////////////////////////////////
/// @brief Build a preparation reset followed by a one-qubit identity cycle.
///
/// @param prepLabel Signed Pauli preparation label.
/// @return Two-cycle logical layout.
////////////////////////////////////////////////////////////
static CircuitLayout TestSteaneCssInitializationBuildLogicalCircuitWithResetAndIdentityBody(
    const std::string& prepLabel) {
  return {{{{INITIALIZATION_OPERATIONS.at(prepLabel), {{0}}}}}, {{{"I", {{0}}}}}};
}

////////////////////////////////////////////////////////////
/// @brief Construct the fixture's depolarizing noise with a zero physical parameter and zero faults.
///
/// @return Zero-strength noise object.
////////////////////////////////////////////////////////////
static Noise TestSteaneCssInitializationMakeNoiselessDepolarizing() {
  const std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing[CodeCapacity]", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);
  return noise;
}

////////////////////////////////////////////////////////////
/// @brief Convert a signed preparation label to the configured Steane block's initialization map.
///
/// @param prepLabel Signed Pauli preparation label.
/// @return Preparation map; +Z uses the implicit empty representation.
////////////////////////////////////////////////////////////
static PauliEigenstate TestSteaneCssInitializationBuildLogicalPrepState(const std::string& prepLabel) {
  PauliEigenstate initializationState;
  if (prepLabel == "+Z") {
    return initializationState;
  }
  const char axis = prepLabel[1];
  const bool plusEigen = (prepLabel[0] == '+');
  initializationState[{static_cast<std::uint16_t>(STEANE_BLOCK_ID)}] = {axis, plusEigen};
  return initializationState;
}

////////////////////////////////////////////////////////////
/// @brief Build a signed logical Pauli observable from its label.
///
/// @param pauliLabel Signed Pauli label.
/// @return Observable acting on the configured Steane block.
////////////////////////////////////////////////////////////
static PauliOperator TestSteaneCssInitializationBuildPauliObservableFromLabel(const std::string& pauliLabel) {
  PauliOperator observable{pauliLabel[0] == '-', {}};
  observable.second[{static_cast<std::uint16_t>(STEANE_BLOCK_ID)}] = pauliLabel[1];
  return observable;
}

////////////////////////////////////////////////////////////
/// @brief Require the encoding wrapper to hold a SteaneCode instance.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @return Reference to that instance; throws for another encoding type.
////////////////////////////////////////////////////////////
SteaneCode& GetSteaneEncoding(Encoding& encoding) {
  SteaneCode* steaneCode = dynamic_cast<SteaneCode*>(&encoding());
  if (steaneCode == nullptr) {
    throw std::runtime_error("GetSteaneEncoding: encoding is not SteaneCode");
  }
  return *steaneCode;
}

////////////////////////////////////////////////////////////
/// @brief Initialize the Steane memory fixture with configurable preparation noise.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param initializationState Logical preparation map.
/// @param logicalBody Logical body layout.
/// @param noisyLogicalInitialization Whether logical preparation is noisy.
////////////////////////////////////////////////////////////
static void TestSteaneCssInitializationInitializeSteaneMemoryEncoding(
    Encoding& encoding,
    Noise& noise,
    const PauliEigenstate& initializationState,
    const CircuitLayout& logicalBody,
    const bool noisyLogicalInitialization) {
  const std::string circuitId = "Memory(+Z)";
  encoding().Initialize(
      {{circuitId, logicalBody}},
      {{initializationState, {{TestSteaneCssInitializationBuildPauliObservableFromLabel("+Z"), circuitId}}}},
      noise,
      noisyLogicalInitialization,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Check all six CSS syndrome eigenvalues.
///
/// @param syndromeParitySigns Six CSS syndrome eigenvalues.
/// @return True only when every sign is +1.
////////////////////////////////////////////////////////////
static bool TestSteaneCssInitializationAllSyndromeSignsPlusOne(const std::array<std::int8_t, 6>& syndromeParitySigns) {
  for (const std::int8_t sign : syndromeParitySigns) {
    if (sign != static_cast<std::int8_t>(1)) {
      return false;
    }
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @brief Prepare an ideal encoded Pauli eigenstate and sample its CSS checks.
///
/// @param prepLabel Signed Pauli preparation label.
/// @return Six syndrome parity signs.
////////////////////////////////////////////////////////////
static std::array<std::int8_t, 6> TestSteaneCssInitializationSampleIdealCssInitializationSyndromes(
    const std::string& prepLabel) {
  const PauliEigenstate initializationState = TestSteaneCssInitializationBuildLogicalPrepState(prepLabel);
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = TestSteaneCssInitializationMakeNoiselessDepolarizing();
  TestSteaneCssInitializationInitializeSteaneMemoryEncoding(
      encoding, noise, initializationState, TestSteaneCssInitializationBuildSingleQubitIdentityBody(), false);
  return GetSteaneEncoding(encoding).ReadIdealInitializationSyndromeParitySigns(initializationState);
}

////////////////////////////////////////////////////////////
/// @brief Count target entries recorded under an operation label.
///
/// @param layout Instruction layout to inspect or construct.
/// @param operation Operation label to count.
/// @return Total target-vector length; intended for the single-qubit preparation operations in these tests.
////////////////////////////////////////////////////////////
static std::size_t TestSteaneCssInitializationCountOperationApplications(
    const CircuitLayout& layout,
    const std::string& operation) {
  std::size_t applicationCount = 0;
  for (const InstructionCycle& cycle : layout) {
    const auto operationIt = cycle.find(operation);
    if (operationIt != cycle.end()) {
      applicationCount += operationIt->second.size();
    }
  }
  return applicationCount;
}

////////////////////////////////////////////////////////////
/// @brief Check for a cycle that prepares all seven Steane data qubits.
///
/// @param layout Instruction layout to inspect or construct.
/// @param prepOperation Single-qubit reset operation to locate.
/// @return True if a complete transversal preparation cycle is present.
////////////////////////////////////////////////////////////
static bool TestSteaneCssInitializationLayoutContainsTransversalDataPrep(
    const CircuitLayout& layout,
    const std::string& prepOperation) {
  for (const InstructionCycle& cycle : layout) {
    const auto prepIt = cycle.find(prepOperation);
    if (prepIt == cycle.end()) {
      continue;
    }
    int dataQubitPrepCount = 0;
    for (const QubitCoordinates& qubit : prepIt->second) {
      if (qubit.size() >= 1 && qubit[0] < 7) {
        ++dataQubitPrepCount;
      }
    }
    if (dataQubitPrepCount == 7) {
      return true;
    }
  }
  return false;
}

////////////////////////////////////////////////////////////
/// @brief CSS preparation checks with redirected test resource paths.
////////////////////////////////////////////////////////////
class SteaneCssInitializationTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Redirect shared test paths before this suite runs.
    ////////////////////////////////////////////////////////////
    static void SetUpTestSuite() {
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @brief Verify ideal encode state all six Pauli labels trivial stabilizer syndromes.
////////////////////////////////////////////////////////////
TEST_F(SteaneCssInitializationTest, IdealEncodeState_AllSixPauliLabels_TrivialStabilizerSyndromes) {
  const std::vector<std::string> pauliLabels = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  for (const std::string& prepLabel : pauliLabels) {
    SCOPED_TRACE("prep=" + prepLabel);
    const std::array<std::int8_t, 6> syndromeSigns =
        TestSteaneCssInitializationSampleIdealCssInitializationSyndromes(prepLabel);
    EXPECT_TRUE(TestSteaneCssInitializationAllSyndromeSignsPlusOne(syndromeSigns))
        << "CSS logical initialization should leave all stabilizer parities +1 in the corrected frame.";
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify ideal run all six Pauli labels same basis fidelity one.
////////////////////////////////////////////////////////////
TEST_F(SteaneCssInitializationTest, IdealRun_AllSixPauliLabels_SameBasisFidelityOne) {
  const std::vector<std::string> pauliLabels = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  for (const std::string& prepLabel : pauliLabels) {
    SCOPED_TRACE("prep=" + prepLabel);
    const PauliEigenstate initializationState = TestSteaneCssInitializationBuildLogicalPrepState(prepLabel);
    const std::string circuitId = "Memory(" + prepLabel + ")";

    Encoding encoding("SteaneCode(1|1)", "StabilizerState");
    Noise noise = TestSteaneCssInitializationMakeNoiselessDepolarizing();
    encoding().Initialize(
        {{circuitId, TestSteaneCssInitializationBuildSingleQubitIdentityBody()}},
        {{initializationState, {{TestSteaneCssInitializationBuildPauliObservableFromLabel(prepLabel), circuitId}}}},
        noise,
        false,
        false,
        "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);

    Decoding decoding({NATIVE_DECODER_IDENTIFIER});
    const auto results = encoding().Run(noise, decoding, "StabilizerState");
    ASSERT_TRUE(results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
    ASSERT_TRUE(results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains(circuitId));
    EXPECT_DOUBLE_EQ(results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).at(0).trialExpectation, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Check that explicit +Z initialization contains transversal RZ preparation and at least six MZ targets.
////////////////////////////////////////////////////////////
TEST_F(SteaneCssInitializationTest, NoisyResetCircuit_PlusZ_HasProductPrepAndSyndromeMeasurements) {
  const PauliEigenstate initializationState = TestSteaneCssInitializationBuildLogicalPrepState("+Z");
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = TestSteaneCssInitializationMakeNoiselessDepolarizing();
  TestSteaneCssInitializationInitializeSteaneMemoryEncoding(
      encoding,
      noise,
      initializationState,
      TestSteaneCssInitializationBuildLogicalCircuitWithResetAndIdentityBody("+Z"),
      true);

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  ASSERT_FALSE(encodedCircuit.empty());
  ASSERT_FALSE(encodedCircuit[0].empty());
  const CircuitLayout& initializationCircuit = encodedCircuit[0].front();

  EXPECT_TRUE(TestSteaneCssInitializationLayoutContainsTransversalDataPrep(initializationCircuit, "RZ"));
  EXPECT_GE(TestSteaneCssInitializationCountOperationApplications(initializationCircuit, "MZ"), 6)
      << "CSS initialization should include X-type and Z-type stabilizer measurements.";
  EXPECT_FALSE(TestSteaneCssInitializationLayoutContainsTransversalDataPrep(initializationCircuit, "R_Z"));
}

////////////////////////////////////////////////////////////
/// @brief Check that explicit +X initialization contains transversal RX preparation and at least six MZ targets, but no
/// transversal RZ.
////////////////////////////////////////////////////////////
TEST_F(SteaneCssInitializationTest, NoisyResetCircuit_PlusX_HasProductPrepAndSyndromeMeasurements) {
  const PauliEigenstate initializationState = TestSteaneCssInitializationBuildLogicalPrepState("+X");
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = TestSteaneCssInitializationMakeNoiselessDepolarizing();
  TestSteaneCssInitializationInitializeSteaneMemoryEncoding(
      encoding,
      noise,
      initializationState,
      TestSteaneCssInitializationBuildLogicalCircuitWithResetAndIdentityBody("+X"),
      true);

  const CircuitLayout& initializationCircuit = encoding().GetEncodedCircuit()[0].front();
  EXPECT_TRUE(TestSteaneCssInitializationLayoutContainsTransversalDataPrep(initializationCircuit, "RX"));
  EXPECT_GE(TestSteaneCssInitializationCountOperationApplications(initializationCircuit, "MZ"), 6);
  EXPECT_FALSE(TestSteaneCssInitializationLayoutContainsTransversalDataPrep(initializationCircuit, "RZ"));
}

////////////////////////////////////////////////////////////
/// @brief Check that explicit +Y initialization contains transversal RX preparation and at least seven St targets.
////////////////////////////////////////////////////////////
TEST_F(SteaneCssInitializationTest, NoisyResetCircuit_PlusY_ContainsXPrepAndStOperations) {
  const PauliEigenstate initializationState = TestSteaneCssInitializationBuildLogicalPrepState("+Y");
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = TestSteaneCssInitializationMakeNoiselessDepolarizing();
  TestSteaneCssInitializationInitializeSteaneMemoryEncoding(
      encoding,
      noise,
      initializationState,
      TestSteaneCssInitializationBuildLogicalCircuitWithResetAndIdentityBody("+Y"),
      true);

  const CircuitLayout& initializationCircuit = encoding().GetEncodedCircuit()[0].front();
  EXPECT_TRUE(TestSteaneCssInitializationLayoutContainsTransversalDataPrep(initializationCircuit, "RX"));
  EXPECT_GE(TestSteaneCssInitializationCountOperationApplications(initializationCircuit, "St"), 7)
      << "|+Y>_L should follow |+X>_L-style CSS prep with a transversal S^\\dagger (St) layer.";
}

////////////////////////////////////////////////////////////
/// @brief Verify minus z uses product one prep not transversal flip after zero.
////////////////////////////////////////////////////////////
TEST_F(SteaneCssInitializationTest, MinusZ_UsesProductOnePrep_NotTransversalFlipAfterZero) {
  const PauliEigenstate initializationState = TestSteaneCssInitializationBuildLogicalPrepState("-Z");
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = TestSteaneCssInitializationMakeNoiselessDepolarizing();
  TestSteaneCssInitializationInitializeSteaneMemoryEncoding(
      encoding,
      noise,
      initializationState,
      TestSteaneCssInitializationBuildLogicalCircuitWithResetAndIdentityBody("-Z"),
      true);

  const CircuitLayout& initializationCircuit = encoding().GetEncodedCircuit()[0].front();
  EXPECT_TRUE(TestSteaneCssInitializationLayoutContainsTransversalDataPrep(initializationCircuit, "R_Z"))
      << "|-Z>_L should start from |1>^{\\otimes 7}, not |0>_L followed by logical X.";
  EXPECT_FALSE(TestSteaneCssInitializationLayoutContainsTransversalDataPrep(initializationCircuit, "RZ"))
      << "|-Z>_L must not reuse the |+Z>_L product |0>^{\\otimes 7} prep.";
}
