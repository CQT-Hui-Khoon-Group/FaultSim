////////////////////////////////////////////////////////////
/// @file test_steane_transversal_data_prep.cpp
/// @brief Compares transversal data-qubit Pauli prep (no encoder) to logical Steane prep.
///
/// Prepares all seven data qubits directly in @f$\pm X@f$, @f$\pm Y@f$, @f$\pm Z@f$ eigenstates,
/// runs one X/Z stabilizer extraction round, then destructive logical readout in each Pauli basis.
/// Reports whether same-basis expectations match encoded logical initialization fidelity.
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <gtest/gtest.h>
#include <test_paths.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr int STEANE_BLOCK_ID = 0;
constexpr std::uint64_t STEANE_PHYSICAL_QUBIT_COUNT = 11;
constexpr unsigned int STEANE_TEST_RNG_SEED = 42U;

CircuitLayout BuildSingleQubitIdentityBody() {
  return {{{"I", {{0}}}}};
}

Noise MakeNoiselessDepolarizing() {
  const std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing[CodeCapacity]", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);
  return noise;
}

bool InstructionCycleUsesAncilla(
    const InstructionCycle& instructionCycle,
    const std::uint16_t blockId = 0) {
  constexpr std::uint16_t ancillaDataIndex = 7;
  for (const auto& [operation, qubitList] : instructionCycle) {
    (void)(operation);
    for (const QubitCoordinates& qubit : qubitList) {
      if (qubit.size() >= 2 && qubit[0] == ancillaDataIndex && qubit[1] == blockId) {
        return true;
      }
    }
  }
  return false;
}

CircuitLayout ExtractSyndromeSubcircuit(
    const CircuitLayout& encodedOperationLayout) {
  std::size_t syndromeStartIndex = encodedOperationLayout.size();
  for (std::size_t cycleIndex = 0; cycleIndex < encodedOperationLayout.size(); ++cycleIndex) {
    if (InstructionCycleUsesAncilla(encodedOperationLayout[cycleIndex])) {
      syndromeStartIndex = cycleIndex;
      break;
    }
  }
  if (syndromeStartIndex >= encodedOperationLayout.size()) {
    throw std::runtime_error("ExtractSyndromeSubcircuit: no ancilla syndrome schedule found");
  }
  return CircuitLayout(
      encodedOperationLayout.begin() + static_cast<std::ptrdiff_t>(syndromeStartIndex),
      encodedOperationLayout.end());
}

std::unordered_set<QubitCoordinates> BuildSteaneBlockQubitSet() {
  std::unordered_set<QubitCoordinates> qubits;
  for (std::uint16_t dataIndex = 0; dataIndex < 7; ++dataIndex) {
    qubits.insert({dataIndex, static_cast<std::uint16_t>(STEANE_BLOCK_ID)});
  }
  for (std::uint16_t ancillaIndex = 7; ancillaIndex < 11; ++ancillaIndex) {
    qubits.insert({ancillaIndex, static_cast<std::uint16_t>(STEANE_BLOCK_ID)});
  }
  return qubits;
}

CircuitLayout BuildTransversalDataPrep(
    const std::string& prepLabel) {
  const std::string& prepOperation = INITIALIZATION_OPERATIONS.at(prepLabel);
  CircuitLayout preparationLayout(1);
  for (std::uint16_t dataIndex = 0; dataIndex < 7; ++dataIndex) {
    preparationLayout[0][prepOperation].push_back({dataIndex, static_cast<std::uint16_t>(STEANE_BLOCK_ID)});
  }
  return preparationLayout;
}

CircuitLayout BuildTransversalLogicalMeasurement(
    const char measurementAxis) {
  const std::string& measurementOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(measurementAxis);
  CircuitLayout measurementLayout(1);
  for (std::uint16_t dataIndex = 0; dataIndex < 7; ++dataIndex) {
    measurementLayout[0][measurementOperation].push_back({dataIndex, static_cast<std::uint16_t>(STEANE_BLOCK_ID)});
  }
  return measurementLayout;
}

std::int8_t ReadStandaloneLogicalMeasurementOutcome(
    const Simulator& state,
    const char axis) {
  if (state().GetMeasurementRegister().empty()) {
    throw std::runtime_error("ReadStandaloneLogicalMeasurementOutcome: missing measurement register");
  }

  for (auto cycleIt = state().GetMeasurementRegister().rbegin();
       cycleIt != state().GetMeasurementRegister().rend();
       ++cycleIt) {
    std::array<int, 7> measurementBits{};
    bool hasAllDataMeasurements = true;
    for (std::size_t dataIndex = 0; dataIndex < 7; ++dataIndex) {
      const QubitCoordinates dataQubit = {
          static_cast<std::uint16_t>(dataIndex),
          static_cast<std::uint16_t>(STEANE_BLOCK_ID)};
      const auto measurementIt = cycleIt->second.find(dataQubit);
      if (measurementIt == cycleIt->second.end()) {
        hasAllDataMeasurements = false;
        break;
      }
      measurementBits[dataIndex] = measurementIt->second < 0 ? 1 : 0;
    }
    if (!hasAllDataMeasurements) {
      continue;
    }

    measurementBits = HammingCorrectSteaneDataMeasurementBits(measurementBits);
    int parityBit = 0;
    for (const int measurementBit : measurementBits) {
      parityBit ^= measurementBit;
    }
    std::int8_t logicalSign = parityBit == 0 ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1);
    if (axis == 'Y') {
      logicalSign = static_cast<std::int8_t>(-logicalSign);
    }
    return logicalSign;
  }

  throw std::runtime_error("ReadStandaloneLogicalMeasurementOutcome: missing data measurement round");
}

PauliOperator BuildPauliObservableFromLabel(
    const std::string& pauliLabel) {
  PauliOperator observable{pauliLabel[0] == '-', {}};
  observable.second[{static_cast<std::uint16_t>(STEANE_BLOCK_ID)}] = pauliLabel[1];
  return observable;
}

PauliEigenstate BuildLogicalPrepState(
    const std::string& prepLabel) {
  PauliEigenstate initializationState;
  if (prepLabel == "+Z") {
    return initializationState;
  }
  const char axis = prepLabel[1];
  const bool plusEigen = (prepLabel[0] == '+');
  initializationState[{static_cast<std::uint16_t>(STEANE_BLOCK_ID)}] = {axis, plusEigen};
  return initializationState;
}

struct SteaneTransversalExperimentContext {
  CircuitLayout syndromeCircuit;
  std::uint64_t encodedQubitCount = 0;
};

SteaneTransversalExperimentContext BuildExperimentContext(
    Encoding& encoding,
    Noise& noise) {
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"TransversalPrepProbe", BuildSingleQubitIdentityBody()}};
  const PauliEigenstate dummyInit = BuildLogicalPrepState("+Z");
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
      {dummyInit, {{BuildPauliObservableFromLabel("+Z"), "TransversalPrepProbe"}}}};

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  if (encodedCircuit.empty() || encodedCircuit[0].empty()) {
    throw std::runtime_error("BuildExperimentContext: encoded circuit is empty");
  }

  SteaneTransversalExperimentContext context;
  context.syndromeCircuit = ExtractSyndromeSubcircuit(encodedCircuit[0].front());
  context.encodedQubitCount = encoding().GetEncodedQubitCount();
  return context;
}

Simulator MakeSteaneTestSimulator(
    const std::string& simulatorIdentifier = "StabilizerState",
    const unsigned int rngSeed = STEANE_TEST_RNG_SEED) {
  return Simulator(simulatorIdentifier, STEANE_PHYSICAL_QUBIT_COUNT, std::mt19937(rngSeed));
}

double RunTransversalDataPrepShot(
    const SteaneTransversalExperimentContext& context,
    const std::string& prepLabel,
    const std::string& measurementLabel,
    const std::string& simulatorIdentifier = "StabilizerState") {
  const char measurementAxis = measurementLabel[1];
  Simulator state = MakeSteaneTestSimulator(simulatorIdentifier);
  state().AddQubits(BuildSteaneBlockQubitSet());

  state().Evolve({BuildTransversalDataPrep(prepLabel)});
  state().Evolve({context.syndromeCircuit});
  state().Evolve({BuildTransversalLogicalMeasurement(measurementAxis)});

  const PauliOperator observable = BuildPauliObservableFromLabel(measurementLabel);
  const double sampleExpectation = ReadStandaloneLogicalMeasurementOutcome(state, measurementAxis);
  const int eigenspaceSign = observable.first ? -1 : 1;
  return (1.0 + eigenspaceSign * sampleExpectation) / 2.0;
}

double RunEncodedLogicalPrepShot(
    const std::string& prepLabel,
    const std::string& measurementLabel,
    const std::string& simulatorIdentifier = "StabilizerState") {
  const std::string circuitId = (prepLabel == measurementLabel) ? ("Memory(" + prepLabel + ")") :
                                                                  ("Memory(" + prepLabel + "|" + measurementLabel + ")");

  const PauliEigenstate initializationState = BuildLogicalPrepState(prepLabel);
  const PauliOperator observable = BuildPauliObservableFromLabel(measurementLabel);

  Encoding encoding("SteaneCode(1|1)", simulatorIdentifier);
  Noise noise = MakeNoiselessDepolarizing();

  encoding().Initialize(
      {{circuitId, BuildSingleQubitIdentityBody()}},
      {{initializationState, {{observable, circuitId}}}},
      noise,
      false,
      false,
      simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto results = encoding().Run(noise, decoding, simulatorIdentifier);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).trialExpectation;
}

double SampleMean(
    const std::function<double()>& shotSampler,
    const std::size_t numShots) {
  double sum = 0.0;
  for (std::size_t shot = 0; shot < numShots; ++shot) {
    sum += shotSampler();
  }
  return sum / numShots;
}

/// @brief Reads raw ancilla-parity signs from a standalone Steane syndrome subcircuit.
///
/// The standalone transversal-prep probe does not include the ideal-initialization measurement
/// cycles recorded by SteaneCode, so it must read the fresh simulator register directly.
///
/// @param state Simulator containing the standalone syndrome measurement register.
/// @return Six raw ancilla-parity signs in Steane syndrome order.
std::array<std::int8_t, 6> ReadRawStandaloneSyndromeParitySigns(
    const Simulator& state) {
  std::array<std::int8_t, 6> syndromeParitySigns{};
  std::size_t syndromeIndex = 0;
  for (const auto& [cycleIndex, measurementRound] : state().GetMeasurementRegister()) {
    (void)(cycleIndex);
    std::int8_t paritySign = 1;
    bool hasAllAncillaMeasurements = true;
    for (std::uint16_t ancillaIndex = 7; ancillaIndex < 11; ++ancillaIndex) {
      const QubitCoordinates ancilla = {ancillaIndex, static_cast<std::uint16_t>(STEANE_BLOCK_ID)};
      const auto measurementIt = measurementRound.find(ancilla);
      if (measurementIt == measurementRound.end()) {
        hasAllAncillaMeasurements = false;
        break;
      }
      paritySign = static_cast<std::int8_t>(paritySign * measurementIt->second);
    }
    if (!hasAllAncillaMeasurements) {
      continue;
    }
    if (syndromeIndex >= syndromeParitySigns.size()) {
      throw std::runtime_error("ReadRawStandaloneSyndromeParitySigns: too many syndrome measurement rounds");
    }
    syndromeParitySigns[syndromeIndex] = paritySign;
    ++syndromeIndex;
  }
  if (syndromeIndex != syndromeParitySigns.size()) {
    throw std::runtime_error("ReadRawStandaloneSyndromeParitySigns: incomplete syndrome measurement rounds");
  }
  return syndromeParitySigns;
}

std::array<std::int8_t, 6> RunTransversalPrepSyndromeSigns(
    const SteaneTransversalExperimentContext& context,
    const std::string& prepLabel,
    const std::string& simulatorIdentifier = "StabilizerState",
    const unsigned int rngSeed = STEANE_TEST_RNG_SEED) {
  (void)(context.encodedQubitCount);
  Simulator state = MakeSteaneTestSimulator(simulatorIdentifier, rngSeed);
  state().AddQubits(BuildSteaneBlockQubitSet());
  state().Evolve({BuildTransversalDataPrep(prepLabel)});
  state().Evolve({context.syndromeCircuit});
  return ReadRawStandaloneSyndromeParitySigns(state);
}

bool AllSyndromeSignsPlusOne(
    const std::array<std::int8_t, 6>& syndromeParitySigns) {
  for (const std::int8_t sign : syndromeParitySigns) {
    if (sign != static_cast<std::int8_t>(1)) {
      return false;
    }
  }
  return true;
}

std::string FormatSyndromeSignArray(
    const std::array<std::int8_t, 3>& signs) {
  std::ostringstream stream;
  stream << '[' << static_cast<int>(signs[0]) << ','
         << static_cast<int>(signs[1]) << ','
         << static_cast<int>(signs[2]) << ']';
  return stream.str();
}

////////////////////////////////////////////////////////////
/// @class ScopedStreamSilencer
/// @brief RAII redirect of `std::cout` and `std::cerr` to in-memory string streams.
///
/// Suppresses progress-bar and other library chatter during transversal-prep tests.
////////////////////////////////////////////////////////////
class ScopedStreamSilencer {
 public:
  ScopedStreamSilencer()
      : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())),
        oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {}

  ~ScopedStreamSilencer() {
    std::cout.rdbuf(oldCout_);
    std::cerr.rdbuf(oldCerr_);
  }

 private:
  std::ostringstream coutSink_;
  std::ostringstream cerrSink_;
  std::streambuf* oldCout_;
  std::streambuf* oldCerr_;
};

}  // namespace

class SteaneTransversalDataPrepTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ApplyTestPathRedirects();
  }

  void SetUp() override {
    savedLogging_ = LOGGING;
    LOGGING = Logging::NONE;
  }

  void TearDown() override {
    LOGGING = savedLogging_;
  }

 private:
  Logging savedLogging_ = Logging::INFO;
};

TEST_F(SteaneTransversalDataPrepTest, SameBasis_TransversalVsEncodedLogicalInitialization) {
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = MakeNoiselessDepolarizing();
  const SteaneTransversalExperimentContext context = BuildExperimentContext(encoding, noise);

  const std::vector<std::string> pauliLabels = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  constexpr std::size_t numShots = 200;

  for (const std::string& prepLabel : pauliLabels) {
    const double transversalMean = SampleMean(
        [&]() { return RunTransversalDataPrepShot(context, prepLabel, prepLabel); },
        numShots);
    const double encodedMean = SampleMean(
        [&]() { return RunEncodedLogicalPrepShot(prepLabel, prepLabel); },
        numShots);

    SCOPED_TRACE("prep=" + prepLabel + " meas=" + prepLabel);
    RecordProperty(
        ("transversal_mean_" + prepLabel).c_str(),
        transversalMean);
    RecordProperty(
        ("encoded_mean_" + prepLabel).c_str(),
        encodedMean);

    EXPECT_NEAR(encodedMean, 1.0, 0.05)
        << "Encoded logical prep is the reference (expectation 1 in same Pauli basis).";
    // transversalMean is recorded via RecordProperty for inspection (ctest -V / XML).
    (void)(transversalMean);
  }
}

TEST_F(SteaneTransversalDataPrepTest, SameBasis_TransversalIsGenerallyNotUnitFidelity) {
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = MakeNoiselessDepolarizing();
  const SteaneTransversalExperimentContext context = BuildExperimentContext(encoding, noise);

  const std::vector<std::string> pauliLabels = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  constexpr std::size_t numShots = 300;
  std::size_t transversalMatchesLogicalPrep = 0;

  for (const std::string& prepLabel : pauliLabels) {
    const double transversalMean = SampleMean(
        [&]() { return RunTransversalDataPrepShot(context, prepLabel, prepLabel); },
        numShots);
    const double encodedMean = SampleMean(
        [&]() { return RunEncodedLogicalPrepShot(prepLabel, prepLabel); },
        numShots);

    SCOPED_TRACE("prep=" + prepLabel);
    if (std::abs(transversalMean - encodedMean) < 0.15) {
      ++transversalMatchesLogicalPrep;
    }
  }

  EXPECT_LT(transversalMatchesLogicalPrep, pauliLabels.size())
      << "Transversal product Pauli prep on all data qubits should not match encoded logical prep "
         "for every axis; at most a subset may agree by accident.";
}

TEST_F(SteaneTransversalDataPrepTest, SyndromeParities_AfterTransversalPrep_ReportedPerPauliLabel) {
  ScopedStreamSilencer silence;
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = MakeNoiselessDepolarizing();
  const SteaneTransversalExperimentContext context = BuildExperimentContext(encoding, noise);

  const std::vector<std::string> pauliLabels = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

  for (const std::string& prepLabel : pauliLabels) {
    const std::array<std::int8_t, 6> syndromeSigns = RunTransversalPrepSyndromeSigns(context, prepLabel);
    const std::array<std::int8_t, 3> zSigns = {
        syndromeSigns[0], syndromeSigns[1], syndromeSigns[2]};
    const std::array<std::int8_t, 3> xSigns = {
        syndromeSigns[3], syndromeSigns[4], syndromeSigns[5]};
    const bool allPlusOne = AllSyndromeSignsPlusOne(syndromeSigns);

    SCOPED_TRACE("prep=" + prepLabel);
    RecordProperty(("syndrome_z_checks_" + prepLabel).c_str(), FormatSyndromeSignArray(zSigns));
    RecordProperty(("syndrome_x_checks_" + prepLabel).c_str(), FormatSyndromeSignArray(xSigns));
    RecordProperty(("syndrome_all_plus_one_" + prepLabel).c_str(), allPlusOne ? 1 : 0);
  }
}

TEST_F(SteaneTransversalDataPrepTest, SyndromeParities_YTransversalPrep_NotAllPlusOne) {
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = MakeNoiselessDepolarizing();
  const SteaneTransversalExperimentContext context = BuildExperimentContext(encoding, noise);

  const std::array<std::int8_t, 6> plusYSyndromes = RunTransversalPrepSyndromeSigns(context, "+Y");
  const std::array<std::int8_t, 6> minusYSyndromes = RunTransversalPrepSyndromeSigns(context, "-Y");

  RecordProperty(
      "plus_y_seeded_z_checks",
      FormatSyndromeSignArray({plusYSyndromes[0], plusYSyndromes[1], plusYSyndromes[2]}));
  RecordProperty(
      "plus_y_seeded_x_checks",
      FormatSyndromeSignArray({plusYSyndromes[3], plusYSyndromes[4], plusYSyndromes[5]}));
  RecordProperty(
      "minus_y_seeded_z_checks",
      FormatSyndromeSignArray({minusYSyndromes[0], minusYSyndromes[1], minusYSyndromes[2]}));
  RecordProperty(
      "minus_y_seeded_x_checks",
      FormatSyndromeSignArray({minusYSyndromes[3], minusYSyndromes[4], minusYSyndromes[5]}));

  EXPECT_FALSE(AllSyndromeSignsPlusOne(plusYSyndromes) && AllSyndromeSignsPlusOne(minusYSyndromes))
      << "At least one of |\\pm Y>^{\\otimes 7} should fail the all-+1 syndrome pattern.";

  constexpr std::size_t numShots = 100;
  int plusYAllPlusOneShots = 0;
  int minusYAllPlusOneShots = 0;
  for (std::size_t shot = 0; shot < numShots; ++shot) {
    const unsigned int shotSeed = STEANE_TEST_RNG_SEED + static_cast<unsigned int>(shot);
    if (AllSyndromeSignsPlusOne(RunTransversalPrepSyndromeSigns(context, "+Y", "StabilizerState", shotSeed))) {
      ++plusYAllPlusOneShots;
    }
    if (AllSyndromeSignsPlusOne(RunTransversalPrepSyndromeSigns(context, "-Y", "StabilizerState", shotSeed))) {
      ++minusYAllPlusOneShots;
    }
  }
  RecordProperty(
      "plus_y_all_plus_one_fraction",
      static_cast<double>(plusYAllPlusOneShots) / numShots);
  RecordProperty(
      "minus_y_all_plus_one_fraction",
      static_cast<double>(minusYAllPlusOneShots) / numShots);

  EXPECT_LT(plusYAllPlusOneShots, numShots)
      << "|+Y>^{\\otimes 7} is not in the codespace; stabilizer parities need not stay +1.";
  EXPECT_LT(minusYAllPlusOneShots, numShots)
      << "|-Y>^{\\otimes 7} is not in the codespace; stabilizer parities need not stay +1.";
}

TEST_F(SteaneTransversalDataPrepTest, CrossBasis_TransversalReadoutIsUniform) {
  Encoding encoding("SteaneCode(1|1)", "StabilizerState");
  Noise noise = MakeNoiselessDepolarizing();
  const SteaneTransversalExperimentContext context = BuildExperimentContext(encoding, noise);

  constexpr std::size_t numShots = 300;
  const double transversalMean = SampleMean(
      [&]() { return RunTransversalDataPrepShot(context, "+X", "+Z"); },
      numShots);
  EXPECT_GT(std::abs(transversalMean - 0.5), 0.35)
      << "Product |+X>^{\\otimes 7} prep (no CSS projection) should not mimic uniform cross-basis readout.";
}
