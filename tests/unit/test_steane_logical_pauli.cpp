////////////////////////////////////////////////////////////
/// @file test_steane_logical_pauli.cpp
/// @brief Steane logical Pauli preparation and measurement on a single memory qubit.
///
/// Checks that every shot of same-basis readout gives trialExpectation 1 and every shot of cross-basis readout gives
/// exactly 0.5, the ideal expectation of an anticommuting logical observable, under noiseless ideal state preparation
/// and measurement (SPAM) with SteaneCode(1|1).
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <gtest/gtest.h>
#include <string>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Number of shots run for each preparation and readout pair.
////////////////////////////////////////////////////////////
constexpr std::size_t SHOTS_PER_PAIR = 25;

////////////////////////////////////////////////////////////
/// @brief Builds an identity cycle on logical qubit {0}.
///
/// @return One-cycle identity body.
////////////////////////////////////////////////////////////
static CircuitLayout BuildSingleQubitIdentityBody() {
  return {{{"I", {{0}}}}};
}

////////////////////////////////////////////////////////////
/// @brief Constructs a depolarizing noise object with a zero physical parameter and zero faults.
///
/// @return Zero-strength noise object.
////////////////////////////////////////////////////////////
static Noise MakeNoiselessDepolarizing() {
  const std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing[CodeCapacity]", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);
  return noise;
}

////////////////////////////////////////////////////////////
/// @brief Constructs a same-basis or explicit preparation/readout memory identifier.
///
/// @param prepLabel Signed Pauli preparation label.
/// @param obsLabel Signed Pauli readout label.
/// @return Memory identifier for the supplied signed labels.
////////////////////////////////////////////////////////////
static std::string BuildMemoryCircuitId(const std::string& prepLabel, const std::string& obsLabel) {
  if (prepLabel == obsLabel) {
    return "Memory(" + prepLabel + ")";
  }
  return "Memory(" + prepLabel + "|" + obsLabel + ")";
}

////////////////////////////////////////////////////////////
/// @brief Converts a signed preparation label to a one-logical-qubit map, omitting implicit +Z.
///
/// @param prepLabel Signed Pauli preparation label.
/// @return Logical preparation map.
////////////////////////////////////////////////////////////
static PauliEigenstate BuildInitializationState(const std::string& prepLabel) {
  const QubitCoordinates logicalQubit = {0};
  PauliEigenstate initializationState;
  if (prepLabel != "+Z") {
    const char axis = prepLabel[1];
    const bool positiveSign = (prepLabel[0] == '+');
    initializationState[logicalQubit] = {axis, positiveSign};
  }
  return initializationState;
}

////////////////////////////////////////////////////////////
/// @brief Converts a signed readout label to a Pauli operator.
///
/// @param obsLabel Signed Pauli readout label.
/// @return Logical observable with the requested sign and axis.
////////////////////////////////////////////////////////////
static PauliOperator BuildObservableOperator(const std::string& obsLabel) {
  const QubitCoordinates logicalQubit = {0};
  PauliOperator observableOp{false, {}};
  observableOp.first = (obsLabel[0] == '-');
  observableOp.second[logicalQubit] = obsLabel[1];
  return observableOp;
}

////////////////////////////////////////////////////////////
/// @brief Initializes and executes one Steane memory experiment for the supplied Pauli labels.
///
/// @param prepLabel Signed Pauli preparation label.
/// @param obsLabel Signed Pauli readout label.
/// @param simulatorIdentifier Simulator backend identifier.
/// @return Native-decoder trial expectation.
////////////////////////////////////////////////////////////
static double RunSteaneMemoryShot(
    const std::string& prepLabel,
    const std::string& obsLabel,
    const std::string& simulatorIdentifier = "StabilizerState") {
  const std::string circuitId = BuildMemoryCircuitId(prepLabel, obsLabel);
  const PauliEigenstate initializationState = BuildInitializationState(prepLabel);
  const PauliOperator observable = BuildObservableOperator(obsLabel);

  Encoding encoding("SteaneCode(1|1)");
  Noise noise = MakeNoiselessDepolarizing();

  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, BuildSingleQubitIdentityBody()}};
  const CircuitConfigurationMap initObs = {{initializationState, {{observable, circuitId}}}};

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto results = encoding().Run(noise, decoding, simulatorIdentifier);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Expects every shot of one preparation and readout pair to return exactly one half.
///
/// A logical Pauli readout that anticommutes with the prepared logical eigenstate has ideal expectation 0, which the
/// trial reports as the eigenspace fidelity 0.5.
///
/// @param prepLabel Signed Pauli preparation label.
/// @param obsLabel Signed Pauli readout label.
////////////////////////////////////////////////////////////
static void ExpectEveryCrossBasisShotIsHalf(const std::string& prepLabel, const std::string& obsLabel) {
  for (std::size_t shot = 0; shot < SHOTS_PER_PAIR; ++shot) {
    SCOPED_TRACE("prep=" + prepLabel + " obs=" + obsLabel + " shot=" + std::to_string(shot));
    EXPECT_DOUBLE_EQ(RunSteaneMemoryShot(prepLabel, obsLabel), 0.5)
        << "Cross-basis readout returns the ideal expectation of an anticommuting logical observable.";
  }
}

////////////////////////////////////////////////////////////
/// @class SteaneLogicalPauliTest
/// @brief Same- and cross-basis Steane memory expectation checks.
////////////////////////////////////////////////////////////
class SteaneLogicalPauliTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Redirects shared test paths before this suite runs.
    ////////////////////////////////////////////////////////////
    static void SetUpTestSuite() {
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @brief Every shot of same-basis readout returns expectation 1 for all six signed Pauli eigenstates.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, SameBasisAllSixEigenstatesExpectationOneEveryShot) {
  const std::vector<std::string> pauliLabels = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

  for (const std::string& label : pauliLabels) {
    for (std::size_t shot = 0; shot < SHOTS_PER_PAIR; ++shot) {
      SCOPED_TRACE("prep=" + label + " obs=" + label + " shot=" + std::to_string(shot));
      const double expectation = RunSteaneMemoryShot(label, label);
      EXPECT_DOUBLE_EQ(expectation, 1.0) << "Same-basis Steane readout should match the prepared eigenstate sign.";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every shot of a |+X> preparation read out in logical Z returns exactly 0.5.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasisPlusXMeasureZExpectationHalfEveryShot) {
  ExpectEveryCrossBasisShotIsHalf("+X", "+Z");
}

////////////////////////////////////////////////////////////
/// @brief Every shot of a |+X> preparation read out in logical Y returns exactly 0.5.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasisPlusXMeasureYExpectationHalfEveryShot) {
  ExpectEveryCrossBasisShotIsHalf("+X", "+Y");
}

////////////////////////////////////////////////////////////
/// @brief Every shot of each positive preparation read out in each other logical Pauli basis returns exactly 0.5.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasisOffDiagonalPauliPairsExpectationHalfEveryShot) {
  for (const char* prepLabel : {"+X", "+Y", "+Z"}) {
    for (const char measAxis : {'X', 'Y', 'Z'}) {
      if (measAxis == prepLabel[1]) {
        continue;
      }
      ExpectEveryCrossBasisShotIsHalf(prepLabel, std::string("+") + measAxis);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every shot of a |+Z> preparation read out in logical X returns exactly 0.5.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasisPlusZMeasureXExpectationHalfEveryShot) {
  ExpectEveryCrossBasisShotIsHalf("+Z", "+X");
}
