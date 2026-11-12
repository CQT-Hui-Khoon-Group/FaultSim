////////////////////////////////////////////////////////////
/// @file test_steane_run_level_random_clifford.cpp
/// @brief Run-level Steane-vs-None checks for random Clifford circuits.
///
/// Compares complete Steane and unencoded runs of shared random Clifford
/// circuits. These integration cases test the combined preparation, execution
/// and observable-readout path.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <test_paths.hpp>
#include <tuple>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Backend used by this validation fixture.
////////////////////////////////////////////////////////////
constexpr const char* SIMULATOR_IDENTIFIER = "StabilizerState";

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for expectation comparisons.
////////////////////////////////////////////////////////////
constexpr double EXPECTATION_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Formats a coordinate as a brace-delimited list.
///
/// @param qubit Qubit coordinate.
/// @return Diagnostic coordinate string.
////////////////////////////////////////////////////////////
static std::string FormatQubit(const QubitCoordinates& qubit) {
  std::ostringstream out;
  out << "{";
  for (std::size_t index = 0; index < qubit.size(); ++index) {
    if (index > 0) {
      out << ",";
    }
    out << qubit[index];
  }
  out << "}";
  return out.str();
}

////////////////////////////////////////////////////////////
/// @brief Formats circuit cycles, operation labels, and targets for failure messages.
///
/// @param layout Instruction layout to inspect or construct.
/// @return Diagnostic circuit string.
////////////////////////////////////////////////////////////
static std::string FormatCircuit(const CircuitLayout& layout) {
  std::ostringstream out;
  for (std::size_t cycleIndex = 0; cycleIndex < layout.size(); ++cycleIndex) {
    if (cycleIndex > 0) {
      out << " | ";
    }
    out << "cycle" << cycleIndex << ":";
    for (const auto& [operation, qubits] : layout[cycleIndex]) {
      out << operation << "(";
      for (std::size_t qubitIndex = 0; qubitIndex < qubits.size(); ++qubitIndex) {
        if (qubitIndex > 0) {
          out << ",";
        }
        out << FormatQubit(qubits[qubitIndex]);
      }
      out << ")";
    }
  }
  return out.str();
}

////////////////////////////////////////////////////////////
/// @brief Formats preparation axes and signs for failure messages.
///
/// @param initialization Logical preparation map.
/// @return Diagnostic initialization string.
////////////////////////////////////////////////////////////
static std::string FormatInitialization(const PauliEigenstate& initialization) {
  std::ostringstream out;
  for (const auto& [qubit, axisSign] : initialization) {
    out << FormatQubit(qubit) << "=" << (axisSign.second ? "+" : "-") << axisSign.first << " ";
  }
  return out.str();
}

////////////////////////////////////////////////////////////
/// @brief Formats a global Pauli sign and its coordinate/axis terms.
///
/// @param observable Signed logical Pauli observable.
/// @return Diagnostic observable string.
////////////////////////////////////////////////////////////
static std::string FormatObservable(const PauliOperator& observable) {
  std::ostringstream out;
  out << (observable.first ? "-" : "+");
  for (const auto& [qubit, axis] : observable.second) {
    out << axis << FormatQubit(qubit) << " ";
  }
  return out.str();
}

////////////////////////////////////////////////////////////
/// @brief Generates a seeded brickwork circuit using the supported Clifford labels.
///
/// Draws only through DrawIndex() on std::mt19937_64, so a seed gives the same circuit with every standard library;
/// the seeded preparation and observable generators below draw the same way.
///
/// @param numQubits Number of qubits in the test register.
/// @param depth Number of circuit cycles.
/// @param seed Seed for this generated test case.
/// @return Random Clifford layout; rejects zero width or depth.
/// @throws std::invalid_argument If @p numQubits or @p depth is zero.
////////////////////////////////////////////////////////////
static CircuitLayout GenerateSeededBrickworkFullLabelCliffordCircuit(
    const std::size_t numQubits,
    const std::size_t depth,
    const std::uint32_t seed) {
  if (numQubits == 0 || depth == 0) {
    throw std::invalid_argument("GenerateSeededBrickworkFullLabelCliffordCircuit: invalid shape");
  }

  std::mt19937_64 rng(seed);
  std::vector<std::string> singleQubitCliffords(SQ_CLIFFORD_OPERATIONS.begin(), SQ_CLIFFORD_OPERATIONS.end());
  std::sort(singleQubitCliffords.begin(), singleQubitCliffords.end());
  const std::size_t qubitCount = numQubits;
  const std::size_t circuitDepth = depth;

  CircuitLayout layout;
  layout.reserve(circuitDepth);
  for (std::size_t layer = 0; layer < circuitDepth; ++layer) {
    InstructionCycle cycle;
    if (qubitCount > 1 && layer % 2 == 1) {
      const std::size_t start = (((layer / 2) % 2 == 0) ? 0U : 1U);
      std::vector<bool> occupied(qubitCount, false);
      for (std::size_t control = start; control + 1 < qubitCount; control += 2) {
        const std::size_t target = control + 1;
        const bool forward = (DrawIndex(rng, 2) == 1);
        cycle["CNOT"].push_back(EncodeFlatQubitIndex(forward ? control : target));
        cycle["CNOT"].push_back(EncodeFlatQubitIndex(forward ? target : control));
        occupied[control] = true;
        occupied[target] = true;
      }
      for (std::size_t qubit = 0; qubit < qubitCount; ++qubit) {
        if (!occupied[qubit]) {
          cycle[singleQubitCliffords[DrawIndex(rng, singleQubitCliffords.size())]].push_back(
              EncodeFlatQubitIndex(qubit));
        }
      }
    } else {
      for (std::size_t qubit = 0; qubit < qubitCount; ++qubit) {
        cycle[singleQubitCliffords[DrawIndex(rng, singleQubitCliffords.size())]].push_back(EncodeFlatQubitIndex(qubit));
      }
    }
    layout.push_back(std::move(cycle));
  }
  return layout;
}

////////////////////////////////////////////////////////////
/// @brief Builds a fixed two-qubit body with compound single-qubit labels and controlled gates.
///
/// @return Circuit exercising nonprimitive Clifford labels.
////////////////////////////////////////////////////////////
static CircuitLayout BuildCompoundCliffordBody() {
  const QubitCoordinates q0 = EncodeFlatQubitIndex(0);
  const QubitCoordinates q1 = EncodeFlatQubitIndex(1);
  CircuitLayout body;
  body.push_back(InstructionCycle{{"HX", {q0}}, {"WY", {q1}}});
  body.push_back(InstructionCycle{{"CZ", {q0, q1}}});
  body.push_back(InstructionCycle{{"HVX", {q0}}, {"HWZ", {q1}}});
  body.push_back(InstructionCycle{{"CY", {q0, q1}}});
  body.push_back(InstructionCycle{{"XCY", {q0, q1}}});
  body.push_back(InstructionCycle{{"SWAP", {q0, q1}}});
  return body;
}

////////////////////////////////////////////////////////////
/// @brief Samples signed X/Y/Z preparations independently on each logical qubit.
///
/// @param numQubits Number of qubits in the test register.
/// @param seed Seed for this generated test case.
/// @return Seeded product-state initialization map.
////////////////////////////////////////////////////////////
static PauliEigenstate GenerateSeededPauliEigenstate(const std::size_t numQubits, const std::uint32_t seed) {
  std::mt19937_64 rng(seed);
  const std::vector<char> axes = {'X', 'Y', 'Z'};

  PauliEigenstate initialization;
  for (std::size_t qubit = 0; qubit < numQubits; ++qubit) {
    initialization[EncodeFlatQubitIndex(qubit)] = {axes[DrawIndex(rng, axes.size())], (DrawIndex(rng, 2) == 1)};
  }
  return initialization;
}

////////////////////////////////////////////////////////////
/// @brief Samples a signed Pauli observable with a nonidentity term on every qubit.
///
/// @param numQubits Number of qubits in the test register.
/// @param seed Seed for this generated test case.
/// @return Seeded full-support observable.
////////////////////////////////////////////////////////////
static PauliOperator GenerateSeededFullSupportPauliObservable(const std::size_t numQubits, const std::uint32_t seed) {
  std::mt19937_64 rng(seed);
  const std::vector<char> axes = {'X', 'Y', 'Z'};

  PauliOperator observable{(DrawIndex(rng, 2) == 1), {}};
  for (std::size_t qubit = 0; qubit < numQubits; ++qubit) {
    observable.second[EncodeFlatQubitIndex(qubit)] = axes[DrawIndex(rng, axes.size())];
  }
  return observable;
}

////////////////////////////////////////////////////////////
/// @brief Prepends register-wide resets matching the requested initialization.
///
/// @param body Logical circuit body.
/// @param initialization Logical preparation map.
/// @param numQubits Number of qubits in the test register.
/// @return Reset cycle followed by the unchanged body.
////////////////////////////////////////////////////////////
static CircuitLayout WithNoisyInitializationResetCycle(
    const CircuitLayout& body,
    const PauliEigenstate& initialization,
    const std::size_t numQubits) {
  InstructionCycle resetCycle;
  for (std::size_t qubit = 0; qubit < numQubits; ++qubit) {
    const QubitCoordinates logicalQubit = EncodeFlatQubitIndex(qubit);
    const auto initIt = initialization.find(logicalQubit);
    const char axis = ((initIt == initialization.end()) ? 'Z' : initIt->second.first);
    const bool plusEigen = ((initIt == initialization.end()) ? true : initIt->second.second);
    const std::string label = (plusEigen ? std::string("+") : std::string("-")) + axis;
    resetCycle[INITIALIZATION_OPERATIONS.at(label)].push_back(logicalQubit);
  }

  CircuitLayout layout;
  layout.reserve(body.size() + 1);
  layout.push_back(std::move(resetCycle));
  layout.insert(layout.end(), body.begin(), body.end());
  return layout;
}

////////////////////////////////////////////////////////////
/// @brief Initializes and runs the selected encoding with the requested state preparation and measurement (SPAM)
///        treatment.
///
/// @param encodingScheme Encoding identifier.
/// @param circuitId Circuit identifier.
/// @param logicalCircuit Logical instruction layout.
/// @param initialization Logical preparation map.
/// @param observable Signed logical Pauli observable.
/// @param noisyInitialization Whether preparation is included in the noisy execution.
/// @param noisyObservable Whether readout is included in the noisy execution.
/// @return Native-decoder accepted trial expectation.
////////////////////////////////////////////////////////////
static double RunEncodingExpectation(
    const std::string& encodingScheme,
    const std::string& circuitId,
    const CircuitLayout& logicalCircuit,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    const bool noisyInitialization,
    const bool noisyObservable) {
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, logicalCircuit}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Encoding encoding(encodingScheme);
  Noise noise("Depolarizing[CodeCapacity]", std::tuple<double, double, std::size_t>{0.0, 0.0, 1});
  noise.localization().UpdateNoiseParameter(0.0, 0);
  encoding().Initialize(
      circuitLayouts,
      initializationObservableConfigs,
      noise,
      noisyInitialization,
      noisyObservable,
      SIMULATOR_IDENTIFIER);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);

  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto results = encoding().Run(noise, decoding, SIMULATOR_IDENTIFIER);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitId).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @class SteaneDetectorTestAccessor
/// @brief Probe exposing body-only detector extraction and explicit error injection.
////////////////////////////////////////////////////////////
class SteaneDetectorTestAccessor : public SteaneCode {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherits Steane-code construction for detector extraction tests.
    ///
    /// @copydetails SteaneCode::SteaneCode
    ////////////////////////////////////////////////////////////
    using SteaneCode::SteaneCode;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves the cached ideal state through the body, optionally injects one error, and extracts detectors.
    ///
    /// @param noise Noise object used by the fixture.
    /// @param initialization Logical preparation map.
    /// @param injectedErrorOperation Optional injected operation label; empty disables injection.
    /// @param injectedErrorQubit Target coordinate for the injected error.
    /// @param injectAfterEncodedCycle Encoded cycle after which the error is inserted.
    /// @return Detector flips after body evolution.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> RunBodyAndExtractDefects(
        Noise& noise,
        const PauliEigenstate& initialization,
        const std::string& injectedErrorOperation = "",
        const QubitCoordinates& injectedErrorQubit = {},
        const std::size_t injectAfterEncodedCycle = 0) {
      Simulator state = encodedIdealInitalizationStates.at(initialization);
      const SampledFaultConfiguration emptyFaultConfiguration;
      for (std::size_t encodedCycleIndex = 0; encodedCycleIndex < encodedCircuit.size(); ++encodedCycleIndex) {
        state().Evolve(encodedCircuit[encodedCycleIndex], emptyFaultConfiguration, noise);
        if (!injectedErrorOperation.empty() && encodedCycleIndex == injectAfterEncodedCycle) {
          CircuitLayout errorCircuit(1);
          errorCircuit.back()[injectedErrorOperation].push_back(injectedErrorQubit);
          state().Evolve(errorCircuit);
        }
      }
      return ExtractDetectorFlips(state);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Extracts detectors directly from the cached initial state, without running the body.
    ///
    /// @param initialization Logical preparation map.
    /// @return Extracted detectors.
    /// @throws std::runtime_error If required body measurements are absent.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDefectsWithoutRunningBody(const PauliEigenstate& initialization) {
      Simulator state = encodedIdealInitalizationStates.at(initialization);
      return ExtractDetectorFlips(state);
    }
};

////////////////////////////////////////////////////////////
/// @brief Initializes the Steane detector probe for one logical circuit.
///
/// @param steane Steane test accessor.
/// @param noise Noise object used by the fixture.
/// @param circuitId Circuit identifier.
/// @param logicalCircuit Logical instruction layout.
/// @param initialization Logical preparation map.
/// @param observable Signed logical Pauli observable.
////////////////////////////////////////////////////////////
static void InitializeSteaneDetectorAccessor(
    SteaneDetectorTestAccessor& steane,
    Noise& noise,
    const std::string& circuitId,
    const CircuitLayout& logicalCircuit,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, logicalCircuit}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  steane.Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, SIMULATOR_IDENTIFIER);
}

////////////////////////////////////////////////////////////
/// @class SteaneRunLevelRandomCliffordTest
/// @brief Seeded Clifford-body validation fixture with isolated test paths and quiet logging.
////////////////////////////////////////////////////////////
class SteaneRunLevelRandomCliffordTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Redirects shared test paths before this suite runs.
    ////////////////////////////////////////////////////////////
    static void SetUpTestSuite() {
      ApplyTestPathRedirects();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Saves the logging level and silences this test.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      savedLogging = LOGGING;
      LOGGING = Logging::NONE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the logging level saved by SetUp.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      LOGGING = savedLogging;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging savedLogging = Logging::INFO;
};

////////////////////////////////////////////////////////////
/// @brief With ideal SPAM, seeded brickwork bodies on seeded Pauli eigenstates give the same observable expectation
///        under SteaneCode as under None for one to five qubits.
////////////////////////////////////////////////////////////
TEST_F(SteaneRunLevelRandomCliffordTest, IdealSpamMatchesNoneForPauliEigenstateBrickwork) {
  for (std::size_t numQubits = 1; numQubits <= 5; ++numQubits) {
    const std::size_t depth = numQubits;
    const std::string circuitId = "RunLevelSteaneVsNone_N" + std::to_string(numQubits);
    const CircuitLayout body = GenerateSeededBrickworkFullLabelCliffordCircuit(numQubits, depth, 8300U + numQubits);
    const PauliEigenstate initialization = GenerateSeededPauliEigenstate(numQubits, 8400U + numQubits);
    const PauliOperator observable = GenerateSeededFullSupportPauliObservable(numQubits, 8500U + numQubits);

    SCOPED_TRACE(
        "numQubits=" + std::to_string(numQubits) + " body=" + FormatCircuit(body) +
        " init=" + FormatInitialization(initialization) + " observable=" + FormatObservable(observable));
    const double noneExpectation =
        RunEncodingExpectation("None", circuitId, body, initialization, observable, false, false);
    const double steaneExpectation =
        RunEncodingExpectation("SteaneCode(1|1)", circuitId, body, initialization, observable, false, false);
    EXPECT_NEAR(steaneExpectation, noneExpectation, EXPECTATION_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief A seeded random Clifford body run without faults flips no detector under code-capacity or
///        phenomenological noise.
////////////////////////////////////////////////////////////
TEST_F(SteaneRunLevelRandomCliffordTest, RandomCliffordBodyHasNoDefectsWithoutFaults) {
  const std::size_t numQubits = 3;
  const std::size_t depth = 4;
  const std::string circuitId = "NoDefectRandomClifford";
  const CircuitLayout body = GenerateSeededBrickworkFullLabelCliffordCircuit(numQubits, depth, 9101U);
  const PauliEigenstate initialization = GenerateSeededPauliEigenstate(numQubits, 9102U);
  const PauliOperator observable = GenerateSeededFullSupportPauliObservable(numQubits, 9103U);

  const std::vector<std::string> noiseSchemes = {"Depolarizing[CodeCapacity]", "Depolarizing[Phenomenological]"};
  for (const std::string& noiseScheme : noiseSchemes) {
    SCOPED_TRACE("noiseScheme=" + noiseScheme + " body=" + FormatCircuit(body));
    Noise noise(noiseScheme, std::tuple<double, double, std::size_t>{0.0, 0.0, 1});
    noise.localization().UpdateNoiseParameter(0.0, 0);
    SteaneDetectorTestAccessor steane("1|3");
    InitializeSteaneDetectorAccessor(steane, noise, circuitId, body, initialization, observable);

    const std::vector<Detector> defects = steane.RunBodyAndExtractDefects(noise, initialization);
    EXPECT_TRUE(defects.empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief An X error injected on a data qubit after the first encoded cycle of a seeded random Clifford body flips at
///        least one detector.
////////////////////////////////////////////////////////////
TEST_F(SteaneRunLevelRandomCliffordTest, RandomCliffordBodyDetectsInjectedDataError) {
  const std::size_t numQubits = 3;
  const std::size_t depth = 4;
  const std::string circuitId = "InjectedErrorRandomClifford";
  const CircuitLayout body = GenerateSeededBrickworkFullLabelCliffordCircuit(numQubits, depth, 9201U);
  const PauliEigenstate initialization = GenerateSeededPauliEigenstate(numQubits, 9202U);
  const PauliOperator observable = GenerateSeededFullSupportPauliObservable(numQubits, 9203U);

  const std::vector<std::string> noiseSchemes = {"Depolarizing[CodeCapacity]", "Depolarizing[Phenomenological]"};
  for (const std::string& noiseScheme : noiseSchemes) {
    SCOPED_TRACE("noiseScheme=" + noiseScheme + " body=" + FormatCircuit(body));
    Noise noise(noiseScheme, std::tuple<double, double, std::size_t>{1e-3, 1e-3, 1});
    noise.localization().UpdateNoiseParameter(1e-3, 1);
    SteaneDetectorTestAccessor steane("1|3");
    InitializeSteaneDetectorAccessor(steane, noise, circuitId, body, initialization, observable);

    const std::vector<Detector> defects =
        steane.RunBodyAndExtractDefects(noise, initialization, "X", QubitCoordinates{0, 0}, 0);
    EXPECT_FALSE(defects.empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief Detector extraction from a state that has not run the body throws because the body syndrome measurements
///        are missing.
////////////////////////////////////////////////////////////
TEST_F(SteaneRunLevelRandomCliffordTest, BodyDetectorExtractionRequiresBodySyndromeMeasurements) {
  const std::size_t numQubits = 2;
  const std::size_t depth = 2;
  const std::string circuitId = "MissingBodySyndromeRandomClifford";
  const CircuitLayout body = GenerateSeededBrickworkFullLabelCliffordCircuit(numQubits, depth, 9251U);
  const PauliEigenstate initialization = GenerateSeededPauliEigenstate(numQubits, 9252U);
  const PauliOperator observable = GenerateSeededFullSupportPauliObservable(numQubits, 9253U);

  Noise noise("Depolarizing[Phenomenological]", std::tuple<double, double, std::size_t>{0.0, 0.0, 1});
  noise.localization().UpdateNoiseParameter(0.0, 0);
  SteaneDetectorTestAccessor steane("1|3");
  InitializeSteaneDetectorAccessor(steane, noise, circuitId, body, initialization, observable);

  EXPECT_THROW((void)steane.ExtractDefectsWithoutRunningBody(initialization), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Under phenomenological noise, the fault outcomes of a seeded random Clifford body include at least one
///        outcome that flips detectors.
////////////////////////////////////////////////////////////
TEST_F(SteaneRunLevelRandomCliffordTest, RandomCliffordPhenomenologicalFaultOutcomesIncludeDetectorBranches) {
  const std::size_t numQubits = 2;
  const std::size_t depth = 2;
  const std::string circuitId = "FaultOutcomeRandomClifford";
  const CircuitLayout body = GenerateSeededBrickworkFullLabelCliffordCircuit(numQubits, depth, 9301U);
  const PauliEigenstate initialization = GenerateSeededPauliEigenstate(numQubits, 9302U);
  const PauliOperator observable = GenerateSeededFullSupportPauliObservable(numQubits, 9303U);
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, body}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  Encoding encoding("SteaneCode(1|3)");
  Noise noise("Depolarizing[Phenomenological]", std::tuple<double, double, std::size_t>{1e-3, 1e-3, 1});
  encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, SIMULATOR_IDENTIFIER);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 1);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
  ASSERT_FALSE(faultEvents.empty());

  bool foundDetectorBranch = false;
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      if (!outcome.detectors.empty()) {
        foundDetectorBranch = true;
        break;
      }
    }
    if (foundDetectorBranch) {
      break;
    }
  }
  EXPECT_TRUE(foundDetectorBranch);
}

////////////////////////////////////////////////////////////
/// @brief Compares Steane and direct execution with explicit reset preparation at zero noise.
////////////////////////////////////////////////////////////
TEST_F(SteaneRunLevelRandomCliffordTest, NoiselessExplicitResetInitializationMatchesNone) {
  for (std::size_t numQubits = 1; numQubits <= 4; ++numQubits) {
    const std::size_t depth = numQubits;
    const std::string circuitId = "NoisyInitSteaneVsNone_N" + std::to_string(numQubits);
    const CircuitLayout body = GenerateSeededBrickworkFullLabelCliffordCircuit(numQubits, depth, 8600U + numQubits);
    const PauliEigenstate initialization = GenerateSeededPauliEigenstate(numQubits, 8700U + numQubits);
    const PauliOperator observable = GenerateSeededFullSupportPauliObservable(numQubits, 8800U + numQubits);
    const CircuitLayout noisyInitLayout = WithNoisyInitializationResetCycle(body, initialization, numQubits);

    SCOPED_TRACE(
        "numQubits=" + std::to_string(numQubits) + " body=" + FormatCircuit(body) +
        " init=" + FormatInitialization(initialization) + " observable=" + FormatObservable(observable));
    const double noneExpectation =
        RunEncodingExpectation("None", circuitId, noisyInitLayout, initialization, observable, true, false);
    const double steaneExpectation =
        RunEncodingExpectation("SteaneCode(1|1)", circuitId, noisyInitLayout, initialization, observable, true, false);
    EXPECT_NEAR(steaneExpectation, noneExpectation, EXPECTATION_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief A body of compound single-qubit Clifford labels and controlled gates gives the same observable expectation
///        and fidelity under SteaneCode as under None.
////////////////////////////////////////////////////////////
TEST_F(SteaneRunLevelRandomCliffordTest, CompoundCliffordLabelsMatchNoneForObservableAndFidelity) {
  const std::string circuitId = "CompoundCliffordLabels";
  const CircuitLayout body = BuildCompoundCliffordBody();
  const PauliEigenstate initialization = {
      {EncodeFlatQubitIndex(0), {'X', true}}, {EncodeFlatQubitIndex(1), {'Y', false}}};
  const PauliOperator observable{false, {{EncodeFlatQubitIndex(0), 'X'}, {EncodeFlatQubitIndex(1), 'Z'}}};
  const PauliOperator fidelityObservable{false, {}};

  SCOPED_TRACE(
      "body=" + FormatCircuit(body) + " init=" + FormatInitialization(initialization) +
      " observable=" + FormatObservable(observable));
  const double noneObservableExpectation =
      RunEncodingExpectation("None", circuitId, body, initialization, observable, false, false);
  const double steaneObservableExpectation =
      RunEncodingExpectation("SteaneCode(1|1)", circuitId, body, initialization, observable, false, false);
  EXPECT_NEAR(steaneObservableExpectation, noneObservableExpectation, EXPECTATION_TOLERANCE);

  const double noneFidelityExpectation =
      RunEncodingExpectation("None", circuitId, body, initialization, fidelityObservable, false, false);
  const double steaneFidelityExpectation =
      RunEncodingExpectation("SteaneCode(1|1)", circuitId, body, initialization, fidelityObservable, false, false);
  EXPECT_NEAR(steaneFidelityExpectation, noneFidelityExpectation, EXPECTATION_TOLERANCE);
}
