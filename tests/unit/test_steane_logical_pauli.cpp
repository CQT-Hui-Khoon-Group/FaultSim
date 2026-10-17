////////////////////////////////////////////////////////////
/// @file test_steane_logical_pauli.cpp
/// @brief Steane logical Pauli preparation and measurement on a single memory qubit.
///
/// Verifies same-basis readout (trialExpectation == 1) and cross-basis readout (~0.5 mean)
/// under noiseless ideal SPAM with SteaneCode(1|1).
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <gtest/gtest.h>
#include <string>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Build an identity cycle on logical qubit {0}.
///
/// @return One-cycle identity body.
////////////////////////////////////////////////////////////
static CircuitLayout BuildSingleQubitIdentityBody() {
  return {{{"I", {{0}}}}};
}

////////////////////////////////////////////////////////////
/// @brief Construct the fixture's depolarizing noise with a zero physical parameter and zero faults.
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
/// @brief Construct a same-basis or explicit preparation/readout memory identifier.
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
/// @brief Convert a signed preparation label to a one-logical-qubit map, omitting implicit +Z.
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
/// @brief Convert a signed readout label to a Pauli operator.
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
/// @brief Initialize and execute one Steane memory experiment for the supplied Pauli labels.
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

  Encoding encoding("SteaneCode(1|1)", simulatorIdentifier);
  Noise noise = MakeNoiselessDepolarizing();

  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, BuildSingleQubitIdentityBody()}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {initializationState, {{observable, circuitId}}}};

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto results = encoding().Run(noise, decoding, simulatorIdentifier);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Average the expectation returned by repeated trial calls.
///
/// @param prepLabel Signed Pauli preparation label.
/// @param obsLabel Signed Pauli readout label.
/// @param numShots Number of shots; must be positive for averaging.
/// @return Arithmetic mean; numShots must be positive.
////////////////////////////////////////////////////////////
static double SampleMeanExpectation(const std::string& prepLabel, const std::string& obsLabel, std::size_t numShots) {
  double sum = 0.0;
  for (std::size_t shot = 0; shot < numShots; ++shot) {
    sum += RunSteaneMemoryShot(prepLabel, obsLabel);
  }
  return sum / numShots;
}

////////////////////////////////////////////////////////////
/// @brief Same- and cross-basis Steane memory expectation checks.
////////////////////////////////////////////////////////////
class SteaneLogicalPauliTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Redirect shared test paths before this suite runs.
    ////////////////////////////////////////////////////////////
    static void SetUpTestSuite() {
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @brief Verify same basis all six eigenstates expectation one every shot.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, SameBasis_AllSixEigenstates_ExpectationOneEveryShot) {
  const std::vector<std::string> pauliLabels = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  constexpr std::size_t shotsPerState = 25;

  for (const std::string& label : pauliLabels) {
    for (std::size_t shot = 0; shot < shotsPerState; ++shot) {
      SCOPED_TRACE("prep=" + label + " obs=" + label + " shot=" + std::to_string(shot));
      const double expectation = RunSteaneMemoryShot(label, label);
      EXPECT_DOUBLE_EQ(expectation, 1.0) << "Same-basis Steane readout should match the prepared eigenstate sign.";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify cross basis plus x measure z expectation half on average.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasis_PlusX_MeasureZ_ExpectationHalfOnAverage) {
  constexpr std::size_t numShots = 400;
  const double mean = SampleMeanExpectation("+X", "+Z", numShots);
  EXPECT_NEAR(mean, 0.5, 0.08) << "Prepared |+X> with logical +Z measurement should yield 0/1 with mean 0.5.";
}

////////////////////////////////////////////////////////////
/// @brief Verify cross basis plus x measure y expectation half on average.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasis_PlusX_MeasureY_ExpectationHalfOnAverage) {
  constexpr std::size_t numShots = 400;
  const double mean = SampleMeanExpectation("+X", "+Y", numShots);
  EXPECT_NEAR(mean, 0.5, 0.08) << "Prepared |+X> with logical +Y measurement should yield 0/1 with mean 0.5.";
}

////////////////////////////////////////////////////////////
/// @brief Verify cross basis off diagonal Pauli pairs expectation half on average.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasis_OffDiagonalPauliPairs_ExpectationHalfOnAverage) {
  const std::vector<std::string> prepAxes = {"+X", "+Y", "+Z"};
  constexpr std::size_t numShots = 300;

  for (const std::string& prepLabel : prepAxes) {
    const char prepAxis = prepLabel[1];
    for (const char measAxis : {'X', 'Y', 'Z'}) {
      if (measAxis == prepAxis) {
        continue;
      }
      const std::string obsLabel = std::string("+") + measAxis;
      SCOPED_TRACE("prep=" + prepLabel + " obs=" + obsLabel);
      const double mean = SampleMeanExpectation(prepLabel, obsLabel, numShots);
      EXPECT_NEAR(mean, 0.5, 0.09) << "Cross-basis Pauli readout should be uniformly random over +/- eigenvalues.";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify cross basis plus z measure x expectation half on average.
////////////////////////////////////////////////////////////
TEST_F(SteaneLogicalPauliTest, CrossBasis_PlusZ_MeasureX_ExpectationHalfOnAverage) {
  constexpr std::size_t numShots = 400;
  const double mean = SampleMeanExpectation("+Z", "+X", numShots);
  EXPECT_NEAR(mean, 0.5, 0.08);
}
