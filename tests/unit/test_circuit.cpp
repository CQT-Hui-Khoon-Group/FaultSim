////////////////////////////////////////////////////////////
/// @file test_circuit.cpp
/// @brief Tests for quantum circuit construction, parsing, and file-backed layouts in FaultSim.
///
/// This test file checks the circuit infrastructure, including:
/// - Circuit and circuit-identifier construction
/// - Memory circuit operations and configurations
/// - Random and file-backed circuit functionality
/// - Circuit parameter validation and error handling
/// - Integration with noise models and encoding schemes
/// - Circuit file input/output (I/O) operations and configuration management
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <set>
#include <string>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for worst-state aggregates, which come from a numerical optimization over Bloch states.
////////////////////////////////////////////////////////////
constexpr double WORST_STATE_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for the pair sums, purity and objective of the Solving Constraint Integer Programs (SCIP)
///        worst-state solution.
////////////////////////////////////////////////////////////
constexpr double SCIP_SOLUTION_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Tolerance, relative to the expected variance, for a joint worst-state variance from paired draws.
////////////////////////////////////////////////////////////
constexpr double JOINT_VARIANCE_RELATIVE_TOLERANCE = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Tolerance, relative to the joint variance, for the vanishing variance of separately drawn components.
////////////////////////////////////////////////////////////
constexpr double SEPARATE_VARIANCE_RELATIVE_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by the tests in this file.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Writes a text fixture file and returns its path.
///
/// @param filePath Path to create and write.
/// @param contents Text written to @p filePath.
/// @return The same path passed in @p filePath.
////////////////////////////////////////////////////////////
static std::filesystem::path TestCircuitWriteTextFile(
    const std::filesystem::path& filePath,
    const std::string& contents) {
  std::filesystem::create_directories(filePath.parent_path());
  std::ofstream out(filePath);
  out << contents;
  return filePath;
}

////////////////////////////////////////////////////////////
/// @brief Standard Open Quantum Assembly Language (OpenQASM) 2 header and two-qubit register used by layout tests
///        that pair the text format of Stim, a stabilizer-circuit simulator, with Quantum Assembly Language (QASM).
////////////////////////////////////////////////////////////
const char* QASM2_DECL_TWO_QUBIT_TWO_CREG =
    "OPENQASM 2.0;\n"
    "include \"qelib1.inc\";\n\n"
    "qreg q[2];\n"
    "creg c[2];\n\n";

////////////////////////////////////////////////////////////
/// @brief Writes matching `.stim` and `.qasm` fixtures (same logical content where the QASM subset allows).
///
/// `qasmBodyAfterDecl` is appended after `QASM2_DECL_TWO_QUBIT_TWO_CREG` (gates, resets, measures, no version header).
///
/// @param testDir Directory receiving both fixture files.
/// @param baseName Basename used for `.stim` and `.qasm` files.
/// @param stimContents Full contents written to the `.stim` file.
/// @param qasmBodyAfterDecl QASM statements appended after the shared declaration header.
/// @return Paths to the written Stim and QASM fixtures, in that order.
////////////////////////////////////////////////////////////
static std::vector<std::filesystem::path> TestCircuitWriteStimAndQasm(
    const std::filesystem::path& testDir,
    const std::string& baseName,
    const std::string& stimContents,
    const std::string& qasmBodyAfterDecl) {
  const std::string qasmFull = std::string(QASM2_DECL_TWO_QUBIT_TWO_CREG) + qasmBodyAfterDecl;
  return {
      TestCircuitWriteTextFile(testDir / (baseName + ".stim"), stimContents),
      TestCircuitWriteTextFile(testDir / (baseName + ".qasm"), qasmFull),
  };
}

////////////////////////////////////////////////////////////
/// @brief OpenQASM 2 header with three-qubit register (paired with three-index Stim fixtures).
////////////////////////////////////////////////////////////
const char* QASM2_DECL_THREE_QUBIT_THREE_CREG =
    "OPENQASM 2.0;\n"
    "include \"qelib1.inc\";\n\n"
    "qreg q[3];\n"
    "creg c[3];\n\n";

////////////////////////////////////////////////////////////
/// @brief Same as `TestCircuitWriteStimAndQasm` for a three-qubit `qreg q[3]` / Stim targets `0,1,2`.
///
/// @param testDir Directory receiving both fixture files.
/// @param baseName Basename used for `.stim` and `.qasm` files.
/// @param stimContents Full contents written to the `.stim` file.
/// @param qasmBodyAfterDecl QASM statements appended after the three-qubit declaration header.
/// @return Paths to the written Stim and QASM fixtures, in that order.
////////////////////////////////////////////////////////////
static std::vector<std::filesystem::path> TestCircuitWriteStimAndQasmThree(
    const std::filesystem::path& testDir,
    const std::string& baseName,
    const std::string& stimContents,
    const std::string& qasmBodyAfterDecl) {
  const std::string qasmFull = std::string(QASM2_DECL_THREE_QUBIT_THREE_CREG) + qasmBodyAfterDecl;
  return {
      TestCircuitWriteTextFile(testDir / (baseName + ".stim"), stimContents),
      TestCircuitWriteTextFile(testDir / (baseName + ".qasm"), qasmFull),
  };
}

////////////////////////////////////////////////////////////
/// @brief True when `cycle` is exactly one `expectedOp` on `orderedQubits` in order (test-only; mirrors the layout
///        check used inside `CountLeadingRegisterWidePauliResets` in `Utility/CircuitLayout.cpp`).
///
/// @param cycle Instruction cycle to inspect.
/// @param expectedOp Operation name expected in the single cycle entry.
/// @param orderedQubits Exact qubit order expected for @p expectedOp.
/// @return True when @p cycle contains exactly the expected operation/qubit tuple.
////////////////////////////////////////////////////////////
static bool TestCircuitExpectSingleUnaryOpOnOrderedQubits(
    const InstructionCycle& cycle,
    const std::string& expectedOp,
    const std::vector<QubitCoordinates>& orderedQubits) {
  if (cycle.size() != 1) {
    return false;
  }
  const auto& [operation, qubits] = *cycle.begin();
  if (operation != expectedOp || qubits.size() != orderedQubits.size()) {
    return false;
  }
  for (std::size_t i = 0; i < orderedQubits.size(); ++i) {
    if (qubits[i] != orderedQubits[i]) {
      return false;
    }
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @class CircuitTest
/// @brief Test fixture for circuit functionality tests.
///
/// Provides a temporary directory for file-based circuit fixtures, writes the bell_pair Stim and QASM resource
/// files, and removes them and any registered noise JavaScript Object Notation (JSON) files on teardown.
////////////////////////////////////////////////////////////
class CircuitTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimCircuitTest";
      std::filesystem::create_directories(testDir);

      // Create canonical CircuitFile fixtures under Testing/Resources/... for normalization tests.
      circuitFileResourceDir = GetCircuitFileDir();
      std::filesystem::create_directories(circuitFileResourceDir);
      TestCircuitWriteTextFile(
          circuitFileResourceDir / "bell_pair.stim",
          "# Bell pair preparation in Stim format.\n"
          "R 0 1\n"
          "TICK\n"
          "H 0\n"
          "TICK\n"
          "CX 0 1\n"
          "TICK\n"
          "M 0 1\n");
      TestCircuitWriteTextFile(
          circuitFileResourceDir / "bell_pair.qasm",
          "OPENQASM 2.0;\n"
          "include \"qelib1.inc\";\n\n"
          "qreg q[2];\n"
          "creg c[2];\n\n"
          "reset q[0];\n"
          "reset q[1];\n"
          "h q[0];\n"
          "cx q[0], q[1];\n"
          "measure q[0] -> c[0];\n"
          "measure q[1] -> c[1];\n");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes temporary circuit and registered noise fixture files.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      for (const auto& noisePath : noiseJsonFixturePaths) {
        std::error_code ec;
        std::filesystem::remove(noisePath, ec);
      }
      noiseJsonFixturePaths.clear();
      std::filesystem::remove_all(testDir);
      std::filesystem::remove(circuitFileResourceDir / "bell_pair.stim");
      std::filesystem::remove(circuitFileResourceDir / "bell_pair.qasm");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes a noise JSON under `Testing/Configs/Noise/` and registers it for teardown.
    ///        Returns the basename to pass to `Noise(basename, noiseRange)`.
    ///
    /// @param basename Noise JSON basename written under the test noise config directory.
    /// @param jsonContents Full JSON document body.
    /// @return Basename to pass to `Noise`.
    ////////////////////////////////////////////////////////////
    std::string RegisterCircuitFileNoiseJson(const std::string& basename, const std::string& jsonContents) {
      const std::string absPath = WriteTestNoiseConfigFile(basename, jsonContents);
      noiseJsonFixturePaths.push_back(absPath);
      return basename;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;

    ////////////////////////////////////////////////////////////
    /// @brief Resource directory for circuit-file fixtures.
    ////////////////////////////////////////////////////////////
    std::filesystem::path circuitFileResourceDir;

    ////////////////////////////////////////////////////////////
    /// @brief Noise JSON fixture files retained for teardown cleanup.
    ////////////////////////////////////////////////////////////
    std::vector<std::filesystem::path> noiseJsonFixturePaths;
};

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file argument normalization resolves resource files.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileArgumentNormalizationResolvesResourceFiles) {
  const std::string normalizedStim = CircuitFile::NormalizeArgumentFormat("bell_pair.stim");
  const std::string normalizedQasm = CircuitFile::NormalizeArgumentFormat("bell_pair.qasm");

  EXPECT_TRUE(std::filesystem::exists(normalizedStim));
  EXPECT_TRUE(std::filesystem::exists(normalizedQasm));
  EXPECT_TRUE(normalizedStim.ends_with("Resources/Circuits/CircuitFiles/bell_pair.stim"));
  EXPECT_TRUE(normalizedQasm.ends_with("Resources/Circuits/CircuitFiles/bell_pair.qasm"));
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file component configurations return single normalized entry.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileComponentConfigurationsReturnSingleNormalizedEntry) {
  const auto components = CircuitFile::GetComponentCircuitConfigurations("bell_pair.stim");
  const std::string normalizedStim = CircuitFile::NormalizeArgumentFormat("bell_pair.stim");

  ASSERT_EQ(components.size(), 1u);
  EXPECT_EQ(components[0], "CircuitFile(" + normalizedStim + ")");
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file Stim logical circuit layout parses expected operations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileStimLogicalCircuitLayoutParsesExpectedOperations) {
  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath("bell_pair.stim"));

  const CircuitLayout expectedLayout = {
      {{"RZ", {{0}, {1}}}}, {{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"MZ", {{0}, {1}}}}};
  EXPECT_EQ(layout, expectedLayout);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file QASM logical circuit layout parses expected operations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileQasmLogicalCircuitLayoutParsesExpectedOperations) {
  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath("bell_pair.qasm"));

  const CircuitLayout expectedLayout = {
      {{"RZ", {{0}}}}, {{"RZ", {{1}}}}, {{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"MZ", {{0}}}}, {{"MZ", {{1}}}}};
  EXPECT_EQ(layout, expectedLayout);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file QASM supports OpenQASM 3 registers and broadcasts.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileQasmSupportsOpenQasm3RegistersAndBroadcasts) {
  const auto qasmPath = TestCircuitWriteTextFile(
      testDir / "broadcast.qasm",
      "OPENQASM 3.0;\n"
      "include \"stdgates.inc\";\n"
      "qubit[2] q;\n"
      "bit[2] c;\n"
      "reset q;\n"
      "h q;\n"
      "cx q[0], q[1];\n"
      "c = measure q;\n");

  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(qasmPath.string()));

  const CircuitLayout expectedLayout = {
      {{"RZ", {{0}, {1}}}}, {{"H", {{0}, {1}}}}, {{"CNOT", {{0}, {1}}}}, {{"MZ", {{0}, {1}}}}};
  EXPECT_EQ(layout, expectedLayout);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file Stim supports moment grouping with tick.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileStimSupportsMomentGroupingWithTick) {
  const auto stimPath = TestCircuitWriteTextFile(
      testDir / "moments.stim",
      "R 0 1\n"
      "TICK\n"
      "H 0\n"
      "X 1\n"
      "TICK\n"
      "M 0 1\n");

  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(stimPath.string()));

  const CircuitLayout expectedLayout = {{{"RZ", {{0}, {1}}}}, {{"H", {{0}}}, {"X", {{1}}}}, {{"MZ", {{0}, {1}}}}};
  EXPECT_EQ(layout, expectedLayout);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file construction and copy semantics work.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileConstructionAndCopySemanticsWork) {
  const auto paths = TestCircuitWriteStimAndQasm(
      testDir,
      "body_only",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n",
      "h q[0];\n"
      "cx q[0], q[1];\n");

  for (const auto& circuitFilePath : paths) {
    Circuit circuit(
        "CircuitFile(" + circuitFilePath.string() + ")",
        "Depolarizing",
        std::make_tuple(0.001, 0.1, 10),
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    const std::string expectedIdentifier =
        "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(circuitFilePath.string()) + ")";
    EXPECT_EQ(circuit().GetCircuitIdentifier(), expectedIdentifier) << circuitFilePath;

    Circuit copy(circuit);
    EXPECT_EQ(copy().GetCircuitIdentifier(), expectedIdentifier) << circuitFilePath;

    Circuit assigned(
        "Memory(+Z)",
        "Depolarizing",
        std::make_tuple(0.001, 0.1, 10),
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);
    assigned = circuit;
    EXPECT_EQ(assigned().GetCircuitIdentifier(), expectedIdentifier) << circuitFilePath;
  }
}

////////////////////////////////////////////////////////////
/// @brief JSON fixture applying physical identity-location noise for circuit-file tests.
////////////////////////////////////////////////////////////
const char* CIRCUIT_FILE_TEST_NOISE_PHYSICAL_I = R"json(
  "physicalNoise": [
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 0.1 }
  ]
})json";

////////////////////////////////////////////////////////////
/// @brief Builds a noise JSON fixture with configurable logical gate selection and state preparation and measurement
///        (SPAM) selection.
///
/// @param noisyInit Whether logical initialization is noisy.
/// @param noisyMeas Whether logical measurement is noisy.
/// @param logicalGates JSON fragment specifying the logical gate selector.
/// @return Complete JSON text using the supplied gate-selector JSON fragment.
////////////////////////////////////////////////////////////
static std::string TestCircuitNoiseJsonLogical(bool noisyInit, bool noisyMeas, const char* logicalGates = "\"NONE\"") {
  return std::string(R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": )json") +
      std::string(logicalGates) + R"json(,
    "initialization": )json" +
      std::string(noisyInit ? "true" : "false") + R"json(,
    "measurement": )json" +
      std::string(noisyMeas ? "true" : "false") + R"json(
  },
)json" +
      CIRCUIT_FILE_TEST_NOISE_PHYSICAL_I;
}

////////////////////////////////////////////////////////////
/// @brief Validates Bell syntax, defaults, metadata and single-component aggregation.
///
/// Covers every target/readout pair; fidelity is implicit, never an explicit token.
////////////////////////////////////////////////////////////
TEST(BellPairCircuitTest, IdentifiersAndSingleComponentMetadata) {
  EXPECT_EQ(Circuit::ConstructCircuitIdentifier("BellPair"), "BellPair(Phi+)");
  EXPECT_EQ(Circuit::ConstructCircuitIdentifier("BellPair()"), "BellPair(Phi+)");
  EXPECT_EQ(BellPair::NormalizeArgumentFormat(" Phi+ | XX "), "Phi+|XX");
  for (const std::string target : {"Phi+", "Phi-", "Psi+", "Psi-"}) {
    for (const std::string suffix : {"", "|XX", "|YY", "|ZZ"}) {
      const auto id = "BellPair(" + target + suffix + ")";
      EXPECT_EQ(Circuit::ConstructCircuitIdentifier(id), id);
      EXPECT_EQ(Circuit::GetComponentCircuitConfigurations(id), std::vector<std::string>{id});
      EXPECT_EQ(Circuit::GetLogicalQubitAndGateCount(id), (std::pair<std::size_t, std::size_t>{2, 2}));
      const std::vector<std::vector<double>> data{{0.01, 0.9}};
      EXPECT_EQ(Circuit::AggregateData(id, {{id, data}}), data);
      EXPECT_THROW(Circuit::AggregateData(id, {{"wrong", data}}), std::invalid_argument);
    }
  }
  for (const std::string args : {"Phi", "phi+", "Phi+|", "Phi+|Fidelity", "Phi+|XY", "Phi+|XX|ZZ", "|XX"}) {
    EXPECT_THROW(Circuit::ConstructCircuitIdentifier("BellPair(" + args + ")"), std::invalid_argument) << args;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies the shared H/CNOT body, signed inputs/readouts and independent cloning.
///
/// Checks configuration metadata independently of shot execution.
////////////////////////////////////////////////////////////
TEST(BellPairCircuitTest, SignedInputsReadoutsAndClone) {
  for (const std::string target : {"Phi+", "Phi-", "Psi+", "Psi-"}) {
    const bool plus0 = (target.back() == '+'), plus1 = target.starts_with("Phi");
    for (const std::string suffix : {"", "|XX", "|YY", "|ZZ"}) {
      const auto id = "BellPair(" + target + suffix + ")";
      Circuit circuit(
          id,
          "Depolarizing[CodeCapacity]",
          {0, 0, 1},
          DEFAULT_PHYSICAL_METRIC,
          "None",
          {NATIVE_DECODER_IDENTIFIER},
          "StabilizerState",
          false);
      const CircuitLayout expected{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
      EXPECT_EQ(circuit().encoding().GetLogicalCircuit(), expected);
      const auto& configs = circuit().encoding().GetCircuitConfigurations();
      ASSERT_EQ(configs.size(), 1U);
      const PauliEigenstate input{{{0}, {'Z', plus0}}, {{1}, {'Z', plus1}}};
      ASSERT_TRUE(configs.contains(input));
      const auto& obs = configs.at(input).front().first;
      if (suffix.empty()) {
        EXPECT_TRUE(obs.second.empty());
      } else {
        const char axis = suffix[1];
        EXPECT_EQ(obs.second, (std::map<QubitCoordinates, char>{{{0}, axis}, {{1}, axis}}));
        EXPECT_EQ(obs.first, (axis == 'X') ? !plus0 : (axis == 'Z') ? !plus1 : plus0 == plus1);
      }
      EXPECT_DOUBLE_EQ(circuit().GetIdealCircuitObservableExpectation().at(id), 1.0);
      Circuit clone(circuit);
      EXPECT_NE(&clone(), &circuit());
      EXPECT_EQ(clone().encoding().GetCircuitConfigurations(), configs);
      EXPECT_EQ(clone().GetCircuitIdentifier(), id);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Localization adds one signed preparation and one analysis sequence, never a duplicated inverse.
///
/// Checks all four SPAM flag combinations for Psi- fidelity/YY at zero physical noise.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, BellPairLocalizationBoundaries) {
  for (const bool noisyInit : {false, true}) {
    for (const bool noisyReadout : {false, true}) {
      const auto noiseId = RegisterCircuitFileNoiseJson(
          "bell_boundaries_" + std::to_string(noisyInit) + std::to_string(noisyReadout) + ".json",
          TestCircuitNoiseJsonLogical(noisyInit, noisyReadout));
      for (const std::string suffix : {"", "|YY"}) {
        const std::string id = "BellPair(Psi-" + suffix + ")";
        Circuit circuit(
            id,
            noiseId,
            {0, 0, 1},
            DEFAULT_PHYSICAL_METRIC,
            "None",
            {NATIVE_DECODER_IDENTIFIER},
            "StabilizerState",
            false);
        const auto& layout = circuit().encoding().GetLogicalCircuit();
        const std::size_t init = (noisyInit ? 1 : 0);
        EXPECT_EQ(layout.size(), 2U + init + (noisyReadout ? (suffix.empty() ? 3 : 1) : 0));
        if (noisyInit) {
          EXPECT_EQ(layout.front().at(INITIALIZATION_OPERATIONS.at("-Z")), (std::vector<QubitCoordinates>{{0}, {1}}));
        }
        EXPECT_EQ(layout.at(init).at("H"), (std::vector<QubitCoordinates>{{0}}));
        EXPECT_EQ(layout.at(init + 1).at("CNOT"), (std::vector<QubitCoordinates>{{0}, {1}}));
        if (noisyReadout) {
          EXPECT_TRUE(layout.back().contains(suffix.empty() ? "MZ" : "MY"));
          if (suffix.empty()) {
            EXPECT_TRUE(layout.at(init + 2).contains("CNOT"));
            EXPECT_TRUE(layout.at(init + 3).contains("H"));
          }
        }
        EXPECT_EQ(circuit().encoding().HasNoisyInitalization(), noisyInit);
        EXPECT_EQ(circuit().encoding().HasNoisyObservables(), noisyReadout);
        EXPECT_EQ(Circuit::HasSPAMErrors(id, circuit().noise), noisyInit || noisyReadout);
        EXPECT_TRUE(Circuit::ComponentsShareCircuitBody(id, circuit().noise));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Implicit preparation and readout produce empty +Z/fidelity labels.
///
/// CircuitFile scenario tests pair `.stim` and `.qasm` via `TestCircuitWriteStimAndQasm` when the supported QASM
/// subset matches the logical layout. RX/RY register prep, MX/MY terminals, and mixed Pauli-reset/measurement layers
/// are Stim-only with comments (QASM maps `reset`→RZ and `measure`→MZ only). Three-qubit lines use
/// `TestCircuitWriteStimAndQasmThree` so register-wide prep/meas, multi-qubit CNOT chains, and SPAM paths are covered
/// on both formats.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsImplicitPlusZFidelity) {
  const auto paths = TestCircuitWriteStimAndQasm(
      testDir,
      "implicit_plusz",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n",
      "h q[0];\n"
      "cx q[0], q[1];\n");
  for (const auto& path : paths) {
    const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    EXPECT_TRUE(labels.first.empty()) << path;
    EXPECT_TRUE(labels.second.second.empty()) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels from register wide prep and meas.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsFromRegisterWidePrepAndMeas) {
  for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
    const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(bell));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    EXPECT_TRUE(labels.first.empty()) << bell;
    EXPECT_EQ(labels.second, (PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}})) << bell;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels plus x prep from Stim.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsPlusXPrepFromStim) {
  // ParseQasmCircuit maps supported unary gates only (no RX/RY); register-wide +X preparation is Stim-only here.
  const auto path = TestCircuitWriteTextFile(
      testDir / "plusx_prep.stim",
      "RX 0 1\n"
      "TICK\n"
      "H 0\n"
      "TICK\n"
      "CX 0 1\n");
  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
  const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
  PauliEigenstate expectedPlusX;
  expectedPlusX[{0}] = {'X', true};
  expectedPlusX[{1}] = {'X', true};
  EXPECT_EQ(labels.first, expectedPlusX);
  EXPECT_TRUE(labels.second.second.empty());
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels mixed leading prep primitives.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsMixedLeadingPrepPrimitives) {
  const auto path = TestCircuitWriteTextFile(
      testDir / "mixed_prep.stim",
      "R 0\n"
      "TICK\n"
      "RX 1\n");
  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
  const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
  PauliEigenstate expected;
  expected[{0}] = {'Z', true};
  expected[{1}] = {'X', true};
  EXPECT_EQ(labels.first, expected);
  EXPECT_TRUE(labels.second.second.empty());
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels reject partial leading resets.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsRejectPartialLeadingResets) {
  const auto paths = TestCircuitWriteStimAndQasm(
      testDir,
      "partial_prep",
      "R 0\n"
      "TICK\n"
      "CX 0 1\n",
      "reset q[0];\n"
      "cx q[0], q[1];\n");
  for (const auto& path : paths) {
    const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    EXPECT_THROW((void)CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout), std::invalid_argument)
        << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels mixed terminal measurements.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsMixedTerminalMeasurements) {
  const auto path = TestCircuitWriteTextFile(
      testDir / "mixed_meas.stim",
      "MX 1\n"
      "TICK\n"
      "M 0\n");
  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
  const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
  PauliOperator expected{false, {}};
  expected.second[{0}] = 'Z';
  expected.second[{1}] = 'X';
  EXPECT_EQ(labels.second, expected);
  EXPECT_TRUE(labels.first.empty());
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels partial terminal measurements.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsPartialTerminalMeasurements) {
  const auto paths = TestCircuitWriteStimAndQasm(
      testDir,
      "partial_meas",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "M 0\n",
      "h q[0];\n"
      "cx q[0], q[1];\n"
      "measure q[0] -> c[0];\n");
  for (const auto& path : paths) {
    const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    EXPECT_TRUE(labels.first.empty()) << path;
    PauliOperator expected{false, {}};
    expected.second[{0}] = 'Z';
    EXPECT_EQ(labels.second, expected) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels reject empty layout.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsRejectEmptyLayout) {
  EXPECT_THROW(
      (void)CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(CircuitLayout{}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file strips ideal leading prep when localization marks initialization noiseless.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileStripsIdealLeadingPrepWhenLocalizationMarksInitializationNoiseless) {
  const std::string noiseBasename =
      RegisterCircuitFileNoiseJson("circuitfile_test_strip_prep.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(bell) + ")";
    Circuit circuit(
        circuitId,
        noiseBasename,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
    const bool isQasm = (std::string(bell).find(".qasm") != std::string::npos);
    if (isQasm) {
      ASSERT_EQ(logical.size(), 4u) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[2], "MZ", {{0}})) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[3], "MZ", {{1}})) << bell;
    } else {
      ASSERT_EQ(logical.size(), 3u) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[2], "MZ", {{0}, {1}})) << bell;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file keeps leading prep when localization marks initialization noisy.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileKeepsLeadingPrepWhenLocalizationMarksInitializationNoisy) {
  const std::string noiseBasename =
      RegisterCircuitFileNoiseJson("circuitfile_test_keep_prep.json", TestCircuitNoiseJsonLogical(true, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(bell) + ")";
    Circuit circuit(
        circuitId,
        noiseBasename,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
    const bool isQasm = (std::string(bell).find(".qasm") != std::string::npos);
    if (isQasm) {
      ASSERT_EQ(logical.size(), 6u) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "RZ", {{0}})) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[1], "RZ", {{1}})) << bell;
    } else {
      ASSERT_EQ(logical.size(), 4u) << bell;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "RZ", {{0}, {1}})) << bell;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file augments implicit noisy terminal with inverse core and register wide meas.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileAugmentsImplicitNoisyTerminalWithInverseCoreAndRegisterWideMeas) {
  const auto paths = TestCircuitWriteStimAndQasm(
      testDir,
      "body_no_meas",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n",
      "h q[0];\n"
      "cx q[0], q[1];\n");
  const std::string noiseBasename = RegisterCircuitFileNoiseJson(
      "circuitfile_test_implicit_meas_noisy.json", TestCircuitNoiseJsonLogical(false, true));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseBasename, noiseRange);

  for (const auto& path : paths) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";

    Circuit circuit(
        circuitId,
        noiseBasename,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
    ASSERT_EQ(logical.size(), 5u) << path;
    EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
    EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
    EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[4], "MZ", {{0}, {1}})) << path;

    EXPECT_TRUE(circuit().encoding().HasNoisyObservables()) << path;

    const auto& rows = circuit().encoding().GetCircuitConfigurations().at(PauliEigenstate{});
    ASSERT_EQ(rows.size(), 1u) << path;
    EXPECT_TRUE(rows[0].first.second.empty()) << path;

    EXPECT_TRUE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file does not augment implicit terminal when localization marks measurement noiseless.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileDoesNotAugmentImplicitTerminalWhenLocalizationMarksMeasurementNoiseless) {
  const auto paths = TestCircuitWriteStimAndQasm(
      testDir,
      "body_no_meas_quiet",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n",
      "h q[0];\n"
      "cx q[0], q[1];\n");
  const std::string noiseBasename = RegisterCircuitFileNoiseJson(
      "circuitfile_test_implicit_meas_quiet.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseBasename, noiseRange);

  for (const auto& path : paths) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";

    Circuit circuit(
        circuitId,
        noiseBasename,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    EXPECT_EQ(circuit().encoding().GetLogicalCircuit().size(), 2u) << path;
    EXPECT_FALSE(circuit().encoding().HasNoisyObservables()) << path;
    EXPECT_FALSE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file implicit noisy terminal uses measurement basis matching initialization.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileImplicitNoisyTerminalUsesMeasurementBasisMatchingInitialization) {
  // +X preparation uses Stim RX; supported QASM does not include RX/RY register-wide prep for this path.
  const auto stimPath = TestCircuitWriteTextFile(
      testDir / "plusx_body_no_meas.stim",
      "RX 0 1\n"
      "TICK\n"
      "H 0\n"
      "TICK\n"
      "CX 0 1\n");
  const std::string noiseBasename =
      RegisterCircuitFileNoiseJson("circuitfile_test_implicit_mx.json", TestCircuitNoiseJsonLogical(false, true));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(stimPath.string()) + ")";

  Circuit circuit(
      circuitId,
      noiseBasename,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      std::vector<std::string>{"None"},
      "StabilizerState",
      false);

  const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
  ASSERT_GE(logical.size(), 1u);
  EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical.back(), "MX", {{0}, {1}}));

  PauliEigenstate plusXTwo;
  plusXTwo[{0}] = {'X', true};
  plusXTwo[{1}] = {'X', true};
  const auto& rows = circuit().encoding().GetCircuitConfigurations().at(plusXTwo);
  ASSERT_EQ(rows.size(), 1u);
  EXPECT_TRUE(rows[0].first.second.empty());
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file prepare rejects empty layout after stripping ideal prep only file.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFilePrepareRejectsEmptyLayoutAfterStrippingIdealPrepOnlyFile) {
  const std::vector<std::filesystem::path> paths = {
      TestCircuitWriteTextFile(testDir / "prep_only.stim", "R 0 1\n"),
      TestCircuitWriteTextFile(
          testDir / "prep_only.qasm",
          "OPENQASM 3.0;\n"
          "include \"stdgates.inc\";\n"
          "qubit[2] q;\n"
          "bit[2] b;\n"
          "reset q;\n"),
  };
  const std::string noiseBasename =
      RegisterCircuitFileNoiseJson("circuitfile_test_prep_only_strip.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  for (const auto& path : paths) {
    EXPECT_THROW(
        (void)Circuit(
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")",
            noiseBasename,
            noiseRange,
            DEFAULT_PHYSICAL_METRIC,
            "None",
            std::vector<std::string>{"None"},
            "StabilizerState",
            false),
        std::invalid_argument)
        << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file prepare rejects empty core when only resets remain for noisy implicit terminal.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFilePrepareRejectsEmptyCoreWhenOnlyResetsRemainForNoisyImplicitTerminal) {
  const std::vector<std::filesystem::path> paths = {
      TestCircuitWriteTextFile(testDir / "reset_only_noisy.stim", "R 0 1\n"),
      TestCircuitWriteTextFile(
          testDir / "reset_only_noisy.qasm",
          "OPENQASM 3.0;\n"
          "include \"stdgates.inc\";\n"
          "qubit[2] q;\n"
          "bit[2] b;\n"
          "reset q;\n"),
  };
  const std::string noiseBasename =
      RegisterCircuitFileNoiseJson("circuitfile_test_reset_only_augment.json", TestCircuitNoiseJsonLogical(true, true));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  for (const auto& path : paths) {
    EXPECT_THROW(
        (void)Circuit(
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")",
            noiseBasename,
            noiseRange,
            DEFAULT_PHYSICAL_METRIC,
            "None",
            std::vector<std::string>{"None"},
            "StabilizerState",
            false),
        std::invalid_argument)
        << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file initialization and observable labels plus y prep and plus x observable.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsPlusYPrepAndPlusXObservable) {
  // Terminal MX and RY prep are not expressible in the supported OpenQASM 2 subset (measure -> MZ only).
  const auto path = TestCircuitWriteTextFile(
      testDir / "plusy_plusx_obs.stim",
      "RY 0 1\n"
      "TICK\n"
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "MX 0 1\n");
  const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
  const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
  PauliEigenstate expectedPrep;
  expectedPrep[{0}] = {'Y', true};
  expectedPrep[{1}] = {'Y', true};
  PauliOperator expectedObs{false, {}};
  expectedObs.second[{0}] = 'X';
  expectedObs.second[{1}] = 'X';
  EXPECT_EQ(labels.first, expectedPrep);
  EXPECT_EQ(labels.second, expectedObs);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file has SPAM errors matches prepared layout for Bell pair.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileHasSPAMErrorsMatchesPreparedLayoutForBellPair) {
  const std::string noiseMeasNoisy =
      RegisterCircuitFileNoiseJson("circuitfile_test_bell_meas_noisy.json", TestCircuitNoiseJsonLogical(false, true));
  const std::string noiseMeasQuiet =
      RegisterCircuitFileNoiseJson("circuitfile_test_bell_meas_quiet.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noisyBellNoise(noiseMeasNoisy, noiseRange);
  Noise quietBellNoise(noiseMeasQuiet, noiseRange);

  for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
    const std::string bellId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(bell) + ")";

    EXPECT_TRUE(Circuit::HasSPAMErrors(bellId, noisyBellNoise)) << bell;
    EXPECT_FALSE(Circuit::HasSPAMErrors(bellId, quietBellNoise)) << bell;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file three qubit register wide prep meas labels Stim and QASM.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileThreeQubitRegisterWidePrepMeasLabelsStimAndQasm) {
  const auto paths = TestCircuitWriteStimAndQasmThree(
      testDir,
      "ghz_like_labels",
      "R 0 1 2\n"
      "TICK\n"
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "CX 1 2\n"
      "TICK\n"
      "M 0 1 2\n",
      "reset q[0];\n"
      "reset q[1];\n"
      "reset q[2];\n"
      "h q[0];\n"
      "cx q[0], q[1];\n"
      "cx q[1], q[2];\n"
      "measure q[0] -> c[0];\n"
      "measure q[1] -> c[1];\n"
      "measure q[2] -> c[2];\n");
  const std::vector<QubitCoordinates> threeRegister = {{0}, {1}, {2}};
  for (const auto& path : paths) {
    const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    EXPECT_TRUE(labels.first.empty()) << path;
    EXPECT_EQ(labels.second, (PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}, {{2}, 'Z'}}})) << path;
    if (path.extension() == ".qasm") {
      ASSERT_GE(layout.size(), 8u) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(layout[0], "RZ", {{0}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(layout[1], "RZ", {{1}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(layout[2], "RZ", {{2}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(layout.back(), "MZ", {{2}})) << path;
    } else {
      ASSERT_GE(layout.size(), 2u) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(layout[0], "RZ", threeRegister)) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(layout.back(), "MZ", threeRegister)) << path;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file three qubit strips ideal leading prep Stim and QASM.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileThreeQubitStripsIdealLeadingPrepStimAndQasm) {
  const auto paths = TestCircuitWriteStimAndQasmThree(
      testDir,
      "ghz_like_strip",
      "R 0 1 2\n"
      "TICK\n"
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "CX 1 2\n"
      "TICK\n"
      "M 0 1 2\n",
      "reset q[0];\n"
      "reset q[1];\n"
      "reset q[2];\n"
      "h q[0];\n"
      "cx q[0], q[1];\n"
      "cx q[1], q[2];\n"
      "measure q[0] -> c[0];\n"
      "measure q[1] -> c[1];\n"
      "measure q[2] -> c[2];\n");
  const std::string noiseBasename =
      RegisterCircuitFileNoiseJson("circuitfile_test_strip_prep_3q.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  for (const auto& path : paths) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
    Circuit circuit(
        circuitId,
        noiseBasename,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
    const bool isQasm = (path.extension() == ".qasm");
    if (isQasm) {
      ASSERT_EQ(logical.size(), 6u) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[2], "CNOT", {{1}, {2}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[3], "MZ", {{0}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[4], "MZ", {{1}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[5], "MZ", {{2}})) << path;
    } else {
      ASSERT_EQ(logical.size(), 4u) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[2], "CNOT", {{1}, {2}})) << path;
      EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[3], "MZ", {{0}, {1}, {2}})) << path;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file three qubit augments implicit noisy terminal Stim and QASM.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileThreeQubitAugmentsImplicitNoisyTerminalStimAndQasm) {
  const auto paths = TestCircuitWriteStimAndQasmThree(
      testDir,
      "three_body_no_meas",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "CX 1 2\n",
      "h q[0];\n"
      "cx q[0], q[1];\n"
      "cx q[1], q[2];\n");
  const std::string noiseBasename = RegisterCircuitFileNoiseJson(
      "circuitfile_test_implicit_meas_noisy_3q.json", TestCircuitNoiseJsonLogical(false, true));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseBasename, noiseRange);
  const std::vector<QubitCoordinates> threeRegister = {{0}, {1}, {2}};

  for (const auto& path : paths) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
    Circuit circuit(
        circuitId,
        noiseBasename,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
    ASSERT_EQ(logical.size(), 7u) << path;
    EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
    EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
    EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[2], "CNOT", {{1}, {2}})) << path;
    EXPECT_TRUE(TestCircuitExpectSingleUnaryOpOnOrderedQubits(logical[6], "MZ", threeRegister)) << path;
    EXPECT_TRUE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file three qubit partial prep reject Stim and QASM.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileThreeQubitPartialPrepRejectStimAndQasm) {
  const auto partialPrepPaths = TestCircuitWriteStimAndQasmThree(
      testDir,
      "three_partial_prep",
      "R 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "CX 1 2\n",
      "reset q[0];\n"
      "cx q[0], q[1];\n"
      "cx q[1], q[2];\n");
  for (const auto& path : partialPrepPaths) {
    const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    EXPECT_THROW((void)CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout), std::invalid_argument)
        << path;
  }

  const auto partialMeasPaths = TestCircuitWriteStimAndQasmThree(
      testDir,
      "three_partial_meas",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "CX 1 2\n"
      "TICK\n"
      "M 0\n",
      "h q[0];\n"
      "cx q[0], q[1];\n"
      "cx q[1], q[2];\n"
      "measure q[0] -> c[0];\n");
  for (const auto& path : partialMeasPaths) {
    const CircuitLayout layout = CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    EXPECT_TRUE(labels.first.empty()) << path;
    PauliOperator expected{false, {}};
    expected.second[{0}] = 'Z';
    EXPECT_EQ(labels.second, expected) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file three qubit prep only strip fails for Stim and OpenQASM 3.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileThreeQubitPrepOnlyStripFailsStimAndOpenQasm3) {
  const std::vector<std::filesystem::path> paths = {
      TestCircuitWriteTextFile(testDir / "prep_only_3q.stim", "R 0 1 2\n"),
      TestCircuitWriteTextFile(
          testDir / "prep_only_3q.qasm",
          "OPENQASM 3.0;\n"
          "include \"stdgates.inc\";\n"
          "qubit[3] q;\n"
          "bit[3] b;\n"
          "reset q;\n"),
  };
  const std::string noiseBasename = RegisterCircuitFileNoiseJson(
      "circuitfile_test_prep_only_strip_3q.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  for (const auto& path : paths) {
    EXPECT_THROW(
        (void)Circuit(
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")",
            noiseBasename,
            noiseRange,
            DEFAULT_PHYSICAL_METRIC,
            "None",
            std::vector<std::string>{"None"},
            "StabilizerState",
            false),
        std::invalid_argument)
        << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file three qubit does not augment implicit terminal when measurement noiseless Stim and
///        QASM.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileThreeQubitDoesNotAugmentImplicitTerminalWhenMeasurementNoiselessStimAndQasm) {
  const auto paths = TestCircuitWriteStimAndQasmThree(
      testDir,
      "three_body_no_meas_quiet",
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "CX 1 2\n",
      "h q[0];\n"
      "cx q[0], q[1];\n"
      "cx q[1], q[2];\n");
  const std::string noiseBasename = RegisterCircuitFileNoiseJson(
      "circuitfile_test_implicit_meas_quiet_3q.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseBasename, noiseRange);

  for (const auto& path : paths) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
    Circuit circuit(
        circuitId,
        noiseBasename,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"None"},
        "StabilizerState",
        false);

    EXPECT_EQ(circuit().encoding().GetLogicalCircuit().size(), 3u) << path;
    EXPECT_FALSE(circuit().encoding().HasNoisyObservables()) << path;
    EXPECT_FALSE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file three qubit has SPAM errors matches prepared Greenberger-Horne-Zeilinger (GHZ) like
///        Stim and QASM.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileThreeQubitHasSPAMErrorsMatchesPreparedGhzLikeStimAndQasm) {
  const auto paths = TestCircuitWriteStimAndQasmThree(
      testDir,
      "ghz_like_spam",
      "R 0 1 2\n"
      "TICK\n"
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "CX 1 2\n"
      "TICK\n"
      "M 0 1 2\n",
      "reset q[0];\n"
      "reset q[1];\n"
      "reset q[2];\n"
      "h q[0];\n"
      "cx q[0], q[1];\n"
      "cx q[1], q[2];\n"
      "measure q[0] -> c[0];\n"
      "measure q[1] -> c[1];\n"
      "measure q[2] -> c[2];\n");
  const std::string noiseMeasNoisy =
      RegisterCircuitFileNoiseJson("circuitfile_test_3q_meas_noisy.json", TestCircuitNoiseJsonLogical(false, true));
  const std::string noiseMeasQuiet =
      RegisterCircuitFileNoiseJson("circuitfile_test_3q_meas_quiet.json", TestCircuitNoiseJsonLogical(false, false));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noisyNoise(noiseMeasNoisy, noiseRange);
  Noise quietNoise(noiseMeasQuiet, noiseRange);

  for (const auto& path : paths) {
    const std::string circuitId = "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
    EXPECT_TRUE(Circuit::HasSPAMErrors(circuitId, noisyNoise)) << path;
    EXPECT_FALSE(Circuit::HasSPAMErrors(circuitId, quietNoise)) << path;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file aggregate data requires single component.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileAggregateDataRequiresSingleComponent) {
  const std::unordered_map<std::string, std::vector<std::vector<double>>> singleComponentData = {
      {"CircuitFile(bell_pair.stim)", {{1.0, 2.0}, {3.0, 4.0}}}};

  EXPECT_EQ(CircuitFile::AggregateData("bell_pair.stim", singleComponentData), singleComponentData.begin()->second);

  const std::unordered_map<std::string, std::vector<std::vector<double>>> invalidData = {
      {"CircuitFile(a.stim)", {{1.0}}}, {"CircuitFile(b.stim)", {{2.0}}}};
  EXPECT_THROW(CircuitFile::AggregateData("bell_pair.stim", invalidData), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies logical qubit and gate count dispatches to circuit implementations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, LogicalQubitAndGateCountDispatchesToCircuitImplementations) {
  EXPECT_EQ(Circuit::GetLogicalQubitAndGateCount("Memory(+Z|+Z)"), (std::pair<std::size_t, std::size_t>{1, 0}));

  const auto circuitPath = TestCircuitWriteTextFile(
      testDir / "clinr_metadata.stim",
      "R 0 1\n"
      "TICK\n"
      "H 0\n"
      "TICK\n"
      "CX 0 1\n"
      "TICK\n"
      "M 0 1\n");
  const std::string circuitConfig = "CircuitFile(" + circuitPath.string() + ")";
  EXPECT_EQ(
      CircuitFile::GetLogicalQubitAndGateCount(circuitPath.string()), (std::pair<std::size_t, std::size_t>{2, 2}));
  EXPECT_EQ(Circuit::GetLogicalQubitAndGateCount(circuitConfig), (std::pair<std::size_t, std::size_t>{2, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects missing and unsupported files.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsMissingAndUnsupportedFiles) {
  EXPECT_THROW(
      CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath("does_not_exist.stim")), std::invalid_argument);

  const auto unsupportedPath = TestCircuitWriteTextFile(testDir / "unsupported.txt", "hello");
  EXPECT_THROW(
      CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(unsupportedPath.string())),
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects invalid Stim content.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsInvalidStimContent) {
  const auto invalidStimPath = TestCircuitWriteTextFile(testDir / "invalid.stim", "CX 0\n");

  EXPECT_THROW(
      CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(invalidStimPath.string())),
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Rejects conflicting targets in imported cycles while permitting sequential reuse.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsOverlappingTargetsWithinOneCycle) {
  const auto overlap = TestCircuitWriteTextFile(testDir / "overlap.stim", "H 0\nX 0\n");
  EXPECT_THROW(CircuitFile::LoadCircuitFile(overlap), std::invalid_argument);
  const auto repeated = TestCircuitWriteTextFile(testDir / "repeated.stim", "CX 0 1 1 2\n");
  EXPECT_THROW(CircuitFile::LoadCircuitFile(repeated), std::invalid_argument);
  const auto sequential = TestCircuitWriteTextFile(testDir / "sequential.stim", "H 0\nTICK\nX 0\n");
  EXPECT_EQ(CircuitFile::LoadCircuitFile(sequential).size(), 2U);
  const auto qasm = TestCircuitWriteTextFile(testDir / "overlap.qasm", "OPENQASM 2.0; qreg q[2]; cx q[0],q[0];");
  EXPECT_THROW(CircuitFile::LoadCircuitFile(qasm), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects non Clifford Stim operations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsNonCliffordStimOperations) {
  const auto nonCliffordStimPath = TestCircuitWriteTextFile(testDir / "non_clifford.stim", "T 0\n");

  try {
    (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(nonCliffordStimPath.string()));
    FAIL() << "Expected non-Clifford Stim instructions to be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_TRUE(
        std::string(error.what()).find("FaultSim is not compatible with non-Clifford operations") != std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies Stim RZ loads as the same Z reset as R, and unmapped Clifford gates get the unsupported-gate error.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileReadsStimRzAsZResetAndRejectsUnmappedCliffords) {
  const auto rzPath = TestCircuitWriteTextFile(testDir / "rz_reset.stim", "RZ 0 1\nTICK\nH 0\n");
  const auto rPath = TestCircuitWriteTextFile(testDir / "r_reset.stim", "R 0 1\nTICK\nH 0\n");
  EXPECT_EQ(
      CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(rzPath.string())),
      CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(rPath.string())));

  const auto sqrtYPath = TestCircuitWriteTextFile(testDir / "sqrt_y.stim", "SQRT_Y 0\n");
  try {
    (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(sqrtYPath.string()));
    FAIL() << "Expected an unmapped Stim Clifford gate to be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("unsupported Stim gate 'SQRT_Y'"), std::string::npos) << error.what();
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects invalid QASM content.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsInvalidQasmContent) {
  const auto invalidQasmPath = TestCircuitWriteTextFile(
      testDir / "invalid.qasm",
      "OPENQASM 2.0;\n"
      "qreg q[1];\n"
      "t q[0];\n");

  EXPECT_THROW(
      CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(invalidQasmPath.string())),
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects classically controlled Stim operations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsClassicallyControlledStimOperations) {
  const auto controlledStimPath = TestCircuitWriteTextFile(
      testDir / "controlled.stim",
      "M 0\n"
      "CX rec[-1] 1\n");

  try {
    (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(controlledStimPath.string()));
    FAIL() << "Expected classically controlled Stim instructions to be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_TRUE(
        std::string(error.what()).find("FaultSim is not compatible with classically controlled operations") !=
        std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects non Clifford QASM operations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsNonCliffordQasmOperations) {
  const auto nonCliffordQasmPath = TestCircuitWriteTextFile(
      testDir / "non_clifford.qasm",
      "OPENQASM 2.0;\n"
      "qreg q[1];\n"
      "t q[0];\n");

  try {
    (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(nonCliffordQasmPath.string()));
    FAIL() << "Expected non-Clifford QASM instructions to be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_TRUE(
        std::string(error.what()).find("FaultSim is not compatible with non-Clifford operations") != std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects parameterized QASM operations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsParameterizedQasmOperations) {
  const auto parameterizedQasmPath = TestCircuitWriteTextFile(
      testDir / "parameterized.qasm",
      "OPENQASM 2.0;\n"
      "qreg q[1];\n"
      "rz(pi/4) q[0];\n");

  try {
    (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(parameterizedQasmPath.string()));
    FAIL() << "Expected parameterized QASM instructions to be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_TRUE(
        std::string(error.what()).find("FaultSim is not compatible with non-Clifford operations") != std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file rejects classically controlled QASM operations.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileRejectsClassicallyControlledQasmOperations) {
  const auto controlledQasmPath = TestCircuitWriteTextFile(
      testDir / "controlled.qasm",
      "OPENQASM 2.0;\n"
      "qreg q[1];\n"
      "creg c[1];\n"
      "if (c==1) x q[0];\n");

  try {
    (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(controlledQasmPath.string()));
    FAIL() << "Expected classically controlled QASM instructions to be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_TRUE(
        std::string(error.what()).find("FaultSim is not compatible with classically controlled operations") !=
        std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Constructing Memory(+X) with Depolarizing noise, CliNR(2|1) encoding and the Native decoder does not throw.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitConstruction) {
  EXPECT_NO_THROW({
    Circuit circuit(
        "Memory(+X)",  // circuitConfig
        "Depolarizing",  // noiseScheme
        std::make_tuple(0.001, 0.1, 10),  // noiseRange
        DEFAULT_PHYSICAL_METRIC,
        "CliNR(2|1)",  // encodingScheme
        std::vector<std::string>{"Native"},  // decoderNames
        "StabilizerState",
        false  // quickSimulation
    );
  });
}

////////////////////////////////////////////////////////////
/// @brief Memory and Random identifiers contain their circuit type, and different Memory states give different
///        identifiers.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitIdentifierConstruction) {
  std::string memoryConfig = "Memory(+X)";
  std::string memoryId = Circuit::ConstructCircuitIdentifier(memoryConfig);
  EXPECT_FALSE(memoryId.empty()) << "Memory circuit identifier should not be empty";
  EXPECT_TRUE(memoryId.find("Memory") != std::string::npos) << "Memory identifier should contain 'Memory'";

  std::string randomConfig = "Random(Uniform|5|10|1|42)";
  std::string randomId = Circuit::ConstructCircuitIdentifier(randomConfig);
  EXPECT_FALSE(randomId.empty()) << "Random circuit identifier should not be empty";
  EXPECT_TRUE(randomId.find("Random") != std::string::npos) << "Random identifier should contain 'Random'";

  std::string memoryConfig2 = "Memory(-Y)";
  std::string memoryId2 = Circuit::ConstructCircuitIdentifier(memoryConfig2);
  EXPECT_NE(memoryId, memoryId2) << "Different Memory configurations should produce different identifiers";
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit file identifier filesystem safe keeps file name and removes separators.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileIdentifierFilesystemSafeKeepsFileNameAndRemovesSeparators) {
  const std::string raw = Circuit::ConstructCircuitIdentifier("CircuitFile(bell_pair.stim)");
  const std::string safe = Circuit::ConstructCircuitIdentifier("CircuitFile(bell_pair.stim)", true);
  const std::string normalized = CircuitFile::NormalizeArgumentFormat("bell_pair.stim");

  EXPECT_EQ(raw, "CircuitFile(" + normalized + ")");
  EXPECT_TRUE(safe.find("CircuitFile_") != std::string::npos);
  EXPECT_TRUE(safe.find("bell_pair_stim") != std::string::npos);
  EXPECT_EQ(safe.find('/'), std::string::npos);
  EXPECT_EQ(safe.find('\\'), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief File-content changes split result identities while constructed circuits retain their original identity.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitFileIdentityTracksParsedContentAtTheSamePath) {
  const auto path = TestCircuitWriteTextFile(testDir / "changed.stim", "H 0\n");
  const std::string config = "CircuitFile(" + path.string() + ")";
  const auto first = Circuit::ConstructCircuitIdentifier(config, true);
  Circuit circuit(
      config,
      "Depolarizing[CodeCapacity]",
      {0.0, 0.0, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      true);
  EXPECT_EQ(circuit().GetCircuitIdentifier(true), first);
  TestCircuitWriteTextFile(path, "# harmless comment\nH 0\n");
  EXPECT_EQ(Circuit::ConstructCircuitIdentifier(config, true), first);
  TestCircuitWriteTextFile(path, "X 0\n");
  EXPECT_NE(Circuit::ConstructCircuitIdentifier(config, true), first);
  EXPECT_EQ(circuit().GetCircuitIdentifier(true), first);
  EXPECT_EQ(circuit().GetCircuitIdentifier(), Circuit::ConstructCircuitIdentifier(config));
}

////////////////////////////////////////////////////////////
/// @brief An equal directory key never reuses artifacts under changed circuit content or missing metadata: a
///        matching identity keeps the directory's artifacts, while a different or missing identity deletes them and
///        publishes the current identity.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, PersistedCircuitIdentityRequiresExactContent) {
  const auto directory = testDir / "identity-mismatch";
  const std::string first = "[{\"H\":[[0]]}]";
  const std::string changed = "[{\"X\":[[0]]}]";
  const auto ReadIdentity = [](const std::filesystem::path& identityDirectory) {
    std::ifstream input(identityDirectory / "circuit-identity.json");
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  CircuitFile::ValidatePersistedIdentity(directory, first);
  const auto firstData = TestCircuitWriteTextFile(directory / "keep.bin", "first circuit artifacts");
  EXPECT_NO_THROW(CircuitFile::ValidatePersistedIdentity(directory, first));
  EXPECT_TRUE(std::filesystem::exists(firstData));
  EXPECT_NO_THROW(CircuitFile::ValidatePersistedIdentity(directory, changed));
  EXPECT_FALSE(std::filesystem::exists(firstData));
  EXPECT_EQ(ReadIdentity(directory), changed);
  const auto missing = testDir / "unverified-artifacts";
  std::filesystem::create_directories(missing);
  const auto data = TestCircuitWriteTextFile(missing / "keep.bin", "unverified artifacts");
  EXPECT_NO_THROW(CircuitFile::ValidatePersistedIdentity(missing, first));
  EXPECT_FALSE(std::filesystem::exists(data));
  EXPECT_EQ(ReadIdentity(missing), first);
}

////////////////////////////////////////////////////////////
/// @brief Concurrent publishers agree on one complete immutable circuit identity.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, PersistedCircuitIdentityPublishesAtomically) {
  const auto directory = testDir / "concurrent-identity";
  const std::string content = "[{\"CNOT\":[[0],[1]]}]";
  std::vector<std::future<void>> writers;
  for (unsigned writer = 0; writer < 8; ++writer) {
    writers.push_back(
        std::async(std::launch::async, [&] { CircuitFile::ValidatePersistedIdentity(directory, content); }));
  }
  for (auto& writer : writers) {
    EXPECT_NO_THROW(writer.get());
  }
  EXPECT_NO_THROW(CircuitFile::ValidatePersistedIdentity(directory, content));
  for (const auto& entry : std::filesystem::directory_iterator(testDir)) {
    EXPECT_FALSE(entry.path().filename().string().starts_with(".circuit-identity-"));
  }
}

////////////////////////////////////////////////////////////
/// @brief A single Memory or Random configuration is its own only component.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, ComponentCircuitConfigurations) {
  std::string singleConfig = "Memory(+X)";
  auto components = Circuit::GetComponentCircuitConfigurations(singleConfig);
  EXPECT_EQ(components.size(), 1) << "Single circuit should return one component";
  EXPECT_EQ(components[0], singleConfig) << "Single circuit should return itself";

  std::string randomConfig = "Random(Uniform|5|10|1|42)";
  auto randomComponents = Circuit::GetComponentCircuitConfigurations(randomConfig);
  EXPECT_EQ(randomComponents.size(), 1) << "Single Random should return one component";
  EXPECT_EQ(randomComponents[0], randomConfig) << "Single Random should return itself";
}

////////////////////////////////////////////////////////////
/// @brief Circuit::AggregateData restricts components to shared x-values: Memory average (AVG) values, worst-case
///        (WRST) output dimensions and Random averages.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitDataAggregation) {
  std::string memoryConfig = "Memory(" + MEMORY_AVG + ")";
  std::unordered_map<std::string, std::vector<std::vector<double>>> memoryData;
  memoryData["Memory(+X)"] = {{1.0, 2.0}, {3.0, 4.0}};
  memoryData["Memory(-X)"] = {{2.0, 3.0}, {4.0, 5.0}};

  auto memoryAggregated = Circuit::AggregateData(memoryConfig, memoryData);
  EXPECT_FALSE(memoryAggregated.empty()) << "Memory AVG aggregation should produce results";
  EXPECT_EQ(memoryAggregated.size(), 2) << "Should return 2 data vectors";
  ASSERT_EQ(memoryAggregated[0].size(), 1) << "Should restrict to the common x-grid";
  EXPECT_DOUBLE_EQ(memoryAggregated[0][0], 2.0) << "Should keep the shared x-value";
  EXPECT_DOUBLE_EQ(memoryAggregated[1][0], 4.0) << "Should average y-values at the shared x-value";

  std::string memoryWorstConfig = "Memory(" + MEMORY_WRST + ")";
  std::unordered_map<std::string, std::vector<std::vector<double>>> worstCaseData;

  // Generate all 36 memory circuit combinations in the format Memory(\pmP_i|\pmP_k)
  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  for (const auto& state1 : states) {
    for (const auto& state2 : states) {
      std::string key = state1 + "|" + state2;
      std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
      // Each circuit has 2 data vectors with 2 data points each
      worstCaseData[circuitConfig] = {
          {0.1, 0.2}, {1.0 + ((state1 == state2) ? 0.1 : 0.0), 2.0 + ((state1 == state2) ? 0.1 : 0.0)}};
    }
  }

  EXPECT_NO_THROW({
    auto worstCaseAggregated = Circuit::AggregateData(memoryWorstConfig, worstCaseData);
    EXPECT_FALSE(worstCaseAggregated.empty()) << "WRST aggregation should produce results";
    EXPECT_EQ(worstCaseAggregated.size(), 2) << "Should return 2 data vectors";
    EXPECT_EQ(worstCaseAggregated[0].size(), 2) << "Should return 2 data points per vector";
  }) << "Memory WRST aggregation should work with complete data set";

  std::string randomConfig = "Random(Uniform|5|10|1|42:44)";
  std::unordered_map<std::string, std::vector<std::vector<double>>> randomData;
  randomData["Random(Uniform|5|10|1|42)"] = {{1.0, 2.0}, {3.0, 4.0}};
  randomData["Random(Uniform|5|10|1|43)"] = {{1.0, 2.0}, {4.0, 5.0}};
  randomData["Random(Uniform|5|10|1|44)"] = {{1.0, 2.0}, {5.0, 6.0}};

  auto randomAggregated = Circuit::AggregateData(randomConfig, randomData);
  EXPECT_FALSE(randomAggregated.empty()) << "Random aggregation should produce results";
  EXPECT_EQ(randomAggregated.size(), 2) << "Should return 2 data vectors";
  EXPECT_EQ(randomAggregated[0].size(), 2) << "Should return 2 data points per vector";
  EXPECT_DOUBLE_EQ(randomAggregated[0][0], 1.0) << "Should keep the first shared x-value";
  EXPECT_DOUBLE_EQ(randomAggregated[1][0], 4.0) << "Should average y-values at the first shared x-value";
}

////////////////////////////////////////////////////////////
/// @brief GetRelevantCircuitInfo formats the QubitCount name for Random circuits and rejects QubitCount for Memory
///        circuits.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitInfoExtraction) {
  std::vector<std::string> circuitConfigs = {"Random(Uniform|5|10|1|42)", "Random(Uniform|3|15|1|43)"};

  auto [attrName, circuitInfo] = Circuit::GetRelevantCircuitInfo(circuitConfigs, "QubitCount");
  EXPECT_FALSE(attrName.empty()) << "Attribute name should not be empty";
  EXPECT_FALSE(circuitInfo.empty()) << "Circuit info should not be empty";
  EXPECT_EQ(attrName, "Qubit Count") << "Attribute name should be formatted correctly";

  // Memory does not expose QubitCount sweep-factor extraction through this helper.
  std::vector<std::string> memoryConfigs = {"Memory(+X)", "Memory(-Y)"};

  EXPECT_THROW(Circuit::GetRelevantCircuitInfo(memoryConfigs, "QubitCount"), std::invalid_argument)
      << "Memory should throw for QubitCount extraction via GetRelevantCircuitInfo";
}

////////////////////////////////////////////////////////////
/// @brief GetRelevantCircuitInfo labels a Random Depth sweep "Circuit Depth" with each circuit's depth as its value,
///        and rejects an unsupported attribute with a std::invalid_argument naming it.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitInfoDepthLabelAndUnsupportedAttribute) {
  const std::vector<std::string> circuitConfigs = {"Random(Uniform|5|10|1|42)", "Random(Uniform|3|15|1|43)"};

  const auto [attrName, circuitInfo] = Circuit::GetRelevantCircuitInfo(circuitConfigs, "Depth");
  EXPECT_EQ(attrName, "Circuit Depth");
  std::multiset<double> depths;
  for (const auto& [group, components] : circuitInfo) {
    (void)group;
    for (const auto& [identifier, depth] : components) {
      (void)identifier;
      depths.insert(depth);
    }
  }
  EXPECT_EQ(depths, (std::multiset<double>{10.0, 15.0}));

  try {
    Circuit::GetRelevantCircuitInfo(circuitConfigs, "Width");
    FAIL() << "An unsupported circuit sweep attribute should throw";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("'Width'"), std::string::npos) << error.what();
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks identifiers and quick-simulation flags after copy construction,
///        then identifiers after move construction and assignment.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitCopyAndMovePreserveIdentifiersAndFlags) {
  Circuit original(
      "Memory(+X)",
      "Depolarizing",
      std::make_tuple(0.001, 0.1, 10),
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(2|1)",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);

  Circuit copy(original);
  EXPECT_EQ(copy().GetCircuitIdentifier(), original().GetCircuitIdentifier())
      << "Copy should have same circuit identifier";
  EXPECT_EQ(copy().CheckQuickSimulation(), original().CheckQuickSimulation())
      << "Copy should have same quick simulation flag";

  Circuit assigned = original;
  EXPECT_EQ(assigned().GetCircuitIdentifier(), original().GetCircuitIdentifier())
      << "Assigned should have same circuit identifier";
  EXPECT_EQ(assigned().CheckQuickSimulation(), original().CheckQuickSimulation())
      << "Assigned should have same quick simulation flag";

  Circuit moved(std::move(original));
  EXPECT_FALSE(moved().GetCircuitIdentifier().empty()) << "Moved circuit should have valid identifier";

  Circuit moveAssigned(
      "Memory(+Y)",
      "Depolarizing",
      std::make_tuple(0.001, 0.1, 10),
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(2|1)",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);
  moveAssigned = std::move(copy);
  EXPECT_FALSE(moveAssigned().GetCircuitIdentifier().empty()) << "Move assigned circuit should have valid identifier";
}

////////////////////////////////////////////////////////////
/// @brief Non-const and const operator()() give access to the CircuitBase of a Memory circuit.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, CircuitOperatorAccess) {
  Circuit circuit(
      "Memory(+X)",
      "Depolarizing",
      std::make_tuple(0.001, 0.1, 10),
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(2|1)",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);

  EXPECT_NO_THROW({
    auto& circuitBase = circuit();
    (void)circuitBase;
  }) << "Non-const operator()() should work";

  const Circuit constCircuit(
      "Memory(+X)",
      "Depolarizing",
      std::make_tuple(0.001, 0.1, 10),
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(2|1)",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);

  EXPECT_NO_THROW({
    const auto& circuitBase = constCircuit();
    (void)circuitBase;
  }) << "Const operator()() should work";
}

////////////////////////////////////////////////////////////
/// @brief Memory::NormalizeArgumentFormat keeps single states and pairs, uppercases letters and rejects invalid states.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryArgumentNormalization) {
  EXPECT_EQ(Memory::NormalizeArgumentFormat("+X"), "+X") << "Single +X state should be normalized correctly";
  EXPECT_EQ(Memory::NormalizeArgumentFormat("-Y"), "-Y") << "Single -Y state should be normalized correctly";
  EXPECT_EQ(Memory::NormalizeArgumentFormat("+Z"), "+Z") << "Single +Z state should be normalized correctly";

  EXPECT_EQ(Memory::NormalizeArgumentFormat("+X|-Z"), "+X|-Z") << "State pair +X|-Z should be normalized correctly";
  EXPECT_EQ(Memory::NormalizeArgumentFormat("-Y|+X"), "-Y|+X") << "State pair -Y|+X should be normalized correctly";

  EXPECT_EQ(Memory::NormalizeArgumentFormat("+x"), "+X") << "Lowercase should be converted to uppercase";
  EXPECT_EQ(Memory::NormalizeArgumentFormat("-y"), "-Y") << "Lowercase should be converted to uppercase";

  EXPECT_THROW(Memory::NormalizeArgumentFormat("invalid"), std::invalid_argument)
      << "Invalid format should throw exception";
  EXPECT_THROW(Memory::NormalizeArgumentFormat("+A"), std::invalid_argument) << "Invalid state should throw exception";
  EXPECT_THROW(Memory::NormalizeArgumentFormat("+X|invalid"), std::invalid_argument)
      << "Invalid state pair should throw exception";
}

////////////////////////////////////////////////////////////
/// @brief Single states and pairs are their own component; WRST expands to 6 single states and 30 pairs, AVG to the
///        6 single states.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryComponentConfigurations) {
  auto singleComponents = Memory::GetComponentCircuitConfigurations("+X");
  EXPECT_EQ(singleComponents.size(), 1) << "Single state should return one component";
  EXPECT_EQ(singleComponents[0], "Memory(+X)") << "Single state should return full config";

  auto pairComponents = Memory::GetComponentCircuitConfigurations("+X|-Z");
  EXPECT_EQ(pairComponents.size(), 1) << "State pair should return one component";
  EXPECT_EQ(pairComponents[0], "Memory(+X|-Z)") << "State pair should return full config";

  auto worstComponents = Memory::GetComponentCircuitConfigurations(MEMORY_WRST);
  EXPECT_EQ(worstComponents.size(), 36) << "WORST should return 36 combinations";

  auto avgComponents = Memory::GetComponentCircuitConfigurations(MEMORY_AVG);
  EXPECT_EQ(avgComponents.size(), 6) << "AVG should return 6 single states";

  int singleStates = 0;
  int statePairs = 0;
  for (const auto& component : worstComponents) {
    if (component.find('|') != std::string::npos) {
      statePairs++;
    } else {
      singleStates++;
    }
  }
  EXPECT_EQ(singleStates, 6) << "WORST should have 6 single states";
  EXPECT_EQ(statePairs, 30) << "WORST should have 30 state pairs";

  for (const auto& component : avgComponents) {
    EXPECT_TRUE(component.find('|') == std::string::npos) << "AVG components should be single states: " << component;
  }
}

////////////////////////////////////////////////////////////
/// @brief Memory::AggregateData averages AVG components on shared x-values and matches the analytic WRST quadratic
///        form.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryDataAggregation) {
  std::string avgConfig = MEMORY_AVG;
  std::unordered_map<std::string, std::vector<std::vector<double>>> avgData;
  avgData["Memory(+X)"] = {{1.0, 2.0}, {3.0, 4.0}};
  avgData["Memory(-X)"] = {{2.0, 3.0}, {4.0, 5.0}};

  auto avgAggregated = Memory::AggregateData(avgConfig, avgData);
  EXPECT_FALSE(avgAggregated.empty()) << "AVG aggregation should produce results";
  EXPECT_EQ(avgAggregated.size(), 2) << "AVG should return 2 data vectors";
  ASSERT_EQ(avgAggregated[0].size(), 1) << "AVG should restrict to the common x-grid";
  EXPECT_DOUBLE_EQ(avgAggregated[0][0], 2.0);
  EXPECT_DOUBLE_EQ(avgAggregated[1][0], 4.0);

  std::string worstConfig = MEMORY_WRST;
  std::unordered_map<std::string, std::vector<std::vector<double>>> worstData;

  // Generate all 36 memory circuit combinations in the format Memory(\pmP_i|\pmP_k)
  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  for (const auto& state1 : states) {
    for (const auto& state2 : states) {
      std::string key = state1 + "|" + state2;
      std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
      // Each circuit has 2 data vectors with 2 data points each
      worstData[circuitConfig] = {
          {0.1, 0.2}, {1.0 + ((state1 == state2) ? 0.1 : 0.0), 2.0 + ((state1 == state2) ? 0.1 : 0.0)}};
    }
  }

  // For a pure Bloch state, the fixed pair sums imply sum(c_i^2) = 2/3.
  // The fixture matrix is a constant matrix plus 0.1 times the identity.
  auto worstAggregated = Memory::AggregateData(worstConfig, worstData);
  ASSERT_EQ(worstAggregated.size(), 2u);
  ASSERT_EQ(worstAggregated[1].size(), 2u);
  EXPECT_EQ(worstAggregated[0], (std::vector<double>{0.1, 0.2}));
  EXPECT_NEAR(worstAggregated[1][0], 1.0 + 0.1 * 2.0 / 3.0, WORST_STATE_TOLERANCE);
  EXPECT_NEAR(worstAggregated[1][1], 2.0 + 0.1 * 2.0 / 3.0, WORST_STATE_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Component draws set the AVG curve and band (median and quantiles of the combined draws), keeping skewed
///        intervals off zero: separately simulated components combine their i-th stored draws, jointly simulated
///        components their i-th smallest draws, whose variance is at least that of the stored-order pairing.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryAverageBandUsesComponentDraws) {
  std::vector<double> drawsA;
  std::vector<double> drawsB;
  for (int i = 0; i < 200; ++i) {
    drawsA.push_back(0.008 + 0.0002 * (i % 20) + ((i % 50 == 0) ? 0.2 : 0.0));
    drawsB.push_back(0.009 + 0.0001 * (i % 17));
  }
  std::unordered_map<std::string, std::vector<std::vector<double>>> data;
  data["Memory(+X)"] = {{0.01}, {0.01}, {0.03}, {0.008}, {0.4}};
  data["Memory(-X)"] = {{0.01}, {0.01}, {0.001}, {0.009}, {0.011}};
  const ComponentDraws draws = {{0.01, {{"Memory(+X)", drawsA}, {"Memory(-X)", drawsB}}}};
  const auto symmetric = Memory::AggregateData(MEMORY_AVG, data, {2, 3, 4}, 95.0);
  EXPECT_DOUBLE_EQ(symmetric[3][0], 0.0) << "summary-row bound clips the skewed band at zero";
  std::vector<double> sortedA = drawsA;
  std::vector<double> sortedB = drawsB;
  std::sort(sortedA.begin(), sortedA.end());
  std::sort(sortedB.begin(), sortedB.end());
  std::vector<double> stored;
  std::vector<double> ranked;
  for (std::size_t i = 0; i < drawsA.size(); ++i) {
    stored.push_back(0.5 * (drawsA[i] + drawsB[i]));
    ranked.push_back(0.5 * (sortedA[i] + sortedB[i]));
  }
  const auto separate = Memory::AggregateData(MEMORY_AVG, data, {2, 3, 4}, 95.0, nullptr, &draws, false);
  const auto joint = Memory::AggregateData(MEMORY_AVG, data, {2, 3, 4}, 95.0, nullptr, &draws, true);
  for (const auto& [drawn, combined] : {std::pair{separate, stored}, std::pair{joint, ranked}}) {
    std::vector<double> sorted = combined;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_DOUBLE_EQ(drawn[1][0], 0.5 * (sorted[99] + sorted[100]));
    EXPECT_DOUBLE_EQ(drawn[3][0], sorted[static_cast<std::size_t>(std::floor(0.025 * 199))]);
    EXPECT_DOUBLE_EQ(drawn[4][0], sorted[static_cast<std::size_t>(std::ceil(0.975 * 199))]);
    EXPECT_GT(drawn[3][0], 0.008);
  }
  EXPECT_GE(joint[2][0], separate[2][0]);
}

////////////////////////////////////////////////////////////
/// @brief Perfectly correlated component draws listed in different orders: jointly simulated, the AVG variance equals
///        the squared weighted sum of their standard deviations (the deviation-sum bound); separately simulated, it
///        equals the smaller variance of their stored-order pairing.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryAverageRankPairingReachesDeviationSumBound) {
  constexpr std::size_t drawCount = 200;
  constexpr std::size_t shuffleStride = 37;

  ////////////////////////////////////////////////////////////
  /// @brief Sample variance with the n - 1 denominator.
  ////////////////////////////////////////////////////////////
  const auto SampleVariance = [](const std::vector<double>& values) {
    double mean = 0.0;
    for (const double value : values) {
      mean += value / values.size();
    }
    double squares = 0.0;
    for (const double value : values) {
      squares += (value - mean) * (value - mean);
    }
    return squares / (values.size() - 1);
  };
  std::vector<double> drawsA;
  std::vector<double> drawsB;
  for (std::size_t i = 0; i < drawCount; ++i) {
    const double centered = static_cast<double>(i) - 0.5 * (drawCount - 1);
    const double shuffled = static_cast<double>((shuffleStride * i) % drawCount) - 0.5 * (drawCount - 1);
    drawsA.push_back(0.01 + 1e-5 * centered);
    drawsB.push_back(0.02 + 3e-5 * shuffled);
  }
  std::unordered_map<std::string, std::vector<std::vector<double>>> data;
  data["Memory(+X)"] = {{0.01}, {0.01}, {1e-6}, {0.009}, {0.011}};
  data["Memory(-X)"] = {{0.01}, {0.02}, {1e-6}, {0.019}, {0.021}};
  const ComponentDraws draws = {{0.01, {{"Memory(+X)", drawsA}, {"Memory(-X)", drawsB}}}};
  const auto joint = Memory::AggregateData(MEMORY_AVG, data, {2, 3, 4}, 95.0, nullptr, &draws, true);
  const double deviationSum = 0.5 * std::sqrt(SampleVariance(drawsA)) + 0.5 * std::sqrt(SampleVariance(drawsB));
  EXPECT_NEAR(joint[2][0], deviationSum * deviationSum, 1e-12 * deviationSum * deviationSum);
  std::vector<double> stored;
  for (std::size_t i = 0; i < drawCount; ++i) {
    stored.push_back(0.5 * (drawsA[i] + drawsB[i]));
  }
  const double storedVariance = SampleVariance(stored);
  const auto separate = Memory::AggregateData(MEMORY_AVG, data, {2, 3, 4}, 95.0, nullptr, &draws, false);
  EXPECT_NEAR(separate[2][0], storedVariance, 1e-12 * storedVariance);
  EXPECT_LT(separate[2][0], joint[2][0]);
}

////////////////////////////////////////////////////////////
/// @brief Only Memory(+X) has nonzero infidelity, so the WRST state is +X with coefficients 2/3 on +X and -1/3 on -X
///        and value 4/9, and Memory(+X|-X) has weight -2/9. Jointly simulated, that component's draws pair in
///        descending order, so perfectly correlated draws give the squared sum of absolute weighted standard
///        deviations; separately simulated, the stored ascending orders cancel and the variance vanishes.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstRankPairingFlipsNegativeWeights) {
  constexpr std::size_t drawCount = 101;
  std::unordered_map<std::string, std::vector<std::vector<double>>> data;
  for (const auto& context : Memory::GetComponentCircuitConfigurations(MEMORY_WRST)) {
    data[context] = {{0.01}, {(context == "Memory(+X)") ? 1.0 : 0.0}, {0.0}};
  }
  std::vector<double> drawsPositive;
  std::vector<double> drawsNegative;
  for (std::size_t i = 0; i < drawCount; ++i) {
    const double centered = static_cast<double>(i) - 0.5 * (drawCount - 1);
    drawsPositive.push_back(0.5 + 1e-3 * centered);
    drawsNegative.push_back(0.1 + 2e-3 * centered);
  }
  const ComponentDraws draws = {{0.01, {{"Memory(+X)", drawsPositive}, {"Memory(+X|-X)", drawsNegative}}}};
  const auto joint = Memory::AggregateData(MEMORY_WRST, data, {2, -1, -1}, 95.0, nullptr, &draws, true);
  EXPECT_NEAR(joint[1][0], 4.0 / 9.0, WORST_STATE_TOLERANCE);
  double centeredSquares = 0.0;
  for (std::size_t i = 0; i < drawCount; ++i) {
    const double centered = static_cast<double>(i) - 0.5 * (drawCount - 1);
    centeredSquares += centered * centered;
  }
  const double baseDeviation = std::sqrt(centeredSquares / (drawCount - 1));
  const double deviationSum = (4.0 / 9.0) * 1e-3 * baseDeviation + (2.0 / 9.0) * 2e-3 * baseDeviation;
  EXPECT_NEAR(
      joint[2][0], deviationSum * deviationSum, JOINT_VARIANCE_RELATIVE_TOLERANCE * deviationSum * deviationSum);
  const auto separate = Memory::AggregateData(MEMORY_WRST, data, {2, -1, -1}, 95.0, nullptr, &draws, false);
  EXPECT_NEAR(separate[2][0], 0.0, SEPARATE_VARIANCE_RELATIVE_TOLERANCE * deviationSum * deviationSum);
}

////////////////////////////////////////////////////////////
/// @brief A component without draws (an exact fit) enters every AVG draw as its own value.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryAverageBandHoldsExactComponentConstant) {
  std::vector<double> drawsA;
  for (int i = 0; i < 200; ++i) {
    drawsA.push_back(0.008 + 0.0002 * (i % 20));
  }
  std::unordered_map<std::string, std::vector<std::vector<double>>> data;
  data["Memory(+X)"] = {{0.01}, {0.01}, {0.03}, {0.008}, {0.4}};
  data["Memory(-X)"] = {{0.01}, {0.002}, {0.0}, {0.002}, {0.002}};
  const ComponentDraws draws = {{0.01, {{"Memory(+X)", drawsA}, {"Memory(-X)", {}}}}};
  const auto drawn = Memory::AggregateData(MEMORY_AVG, data, {2, 3, 4}, 95.0, nullptr, &draws);
  std::vector<double> combined;
  for (const double draw : drawsA) {
    combined.push_back(0.5 * (draw + 0.002));
  }
  std::sort(combined.begin(), combined.end());
  EXPECT_DOUBLE_EQ(drawn[1][0], 0.5 * (combined[99] + combined[100]));
  EXPECT_DOUBLE_EQ(drawn[3][0], combined[static_cast<std::size_t>(std::floor(0.025 * 199))]);
  EXPECT_DOUBLE_EQ(drawn[4][0], combined[static_cast<std::size_t>(std::ceil(0.975 * 199))]);
  EXPECT_GT(drawn[3][0], 0.0) << "the lower band edge comes from the combined draws";
}

////////////////////////////////////////////////////////////
/// @brief Memory WRST reference selection scans from the largest physical metric.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstReferenceSelectionUsesLargestSeparatedPhysicalMetric) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

  for (const auto& state1 : states) {
    for (const auto& state2 : states) {
      const std::string key = state1 + "|" + state2;
      const std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
      const bool separatedAtMiddlePoint = (state1 == "+Z" && state2 == "+Z");
      componentResults[circuitConfig] = {{0.1, 0.2, 0.3}, {0.10, separatedAtMiddlePoint ? 0.14 : 0.10, 0.101}};
    }
  }

  const std::size_t selectedIndex = Memory::SelectWorstCaseReferencePhysicalMetricIndex(componentResults, 0.02);
  EXPECT_EQ(selectedIndex, 1u);
}

////////////////////////////////////////////////////////////
/// @brief Memory WRST reference selection falls back to the largest physical metric.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstReferenceSelectionFallsBackToLargestPhysicalMetric) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

  for (const auto& state1 : states) {
    for (const auto& state2 : states) {
      const std::string key = state1 + "|" + state2;
      const std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
      componentResults[circuitConfig] = {{0.1, 0.2, 0.3}, {0.10, 0.101, 0.102}};
    }
  }

  const std::size_t selectedIndex = Memory::SelectWorstCaseReferencePhysicalMetricIndex(componentResults, 0.05);
  EXPECT_EQ(selectedIndex, 2u);
}

////////////////////////////////////////////////////////////
/// @brief Memory WRST matrix extraction orders Pauli-pair components deterministically.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryPairMatrixExtractorUsesCanonicalOrder) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

  for (std::size_t state1Index = 0; state1Index < states.size(); ++state1Index) {
    for (std::size_t state2Index = 0; state2Index < states.size(); ++state2Index) {
      const std::string key = states[state1Index] + "|" + states[state2Index];
      const std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
      const double mean = 10.0 * state1Index + state2Index;
      const double variance = 100.0 + mean;
      componentResults[circuitConfig] = {{0.0}, {mean}, {variance}};
    }
  }

  const Eigen::MatrixXd meanMatrix = Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 1);
  const Eigen::MatrixXd varianceMatrix = Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 2);

  ASSERT_EQ(meanMatrix.rows(), 6);
  ASSERT_EQ(meanMatrix.cols(), 6);
  EXPECT_DOUBLE_EQ(meanMatrix(4, 5), 45.0);
  EXPECT_DOUBLE_EQ(varianceMatrix(4, 5), 145.0);

  componentResults.at("Memory(+Z|-Z)")[2][0] = -5e-12;
  const Eigen::MatrixXd roundoffVarianceMatrix =
      Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 2);
  EXPECT_DOUBLE_EQ(roundoffVarianceMatrix(4, 5), 0.0);
  componentResults.at("Memory(+Z|-Z)")[2][0] = -1e-6;
  EXPECT_THROW(Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 2), std::invalid_argument);

  componentResults.erase("Memory(+Z|-Z)");
  EXPECT_THROW(Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 1), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The SCIP worst-state solve respects pair sums and the pure-state constraint.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstInfidelityScipSolveReturnsPureState) {
  Eigen::MatrixXd infidelityMatrix = Eigen::MatrixXd::Zero(6, 6);
  infidelityMatrix(4, 4) = 1.0;
  infidelityMatrix(5, 5) = 1.0;

  const Eigen::VectorXd coefficients = Memory::SolveWorstInfidelityStateWithScip(infidelityMatrix);

  ASSERT_EQ(coefficients.size(), 6);
  EXPECT_NEAR(coefficients[0] + coefficients[1], 1.0 / 3.0, SCIP_SOLUTION_TOLERANCE);
  EXPECT_NEAR(coefficients[2] + coefficients[3], 1.0 / 3.0, SCIP_SOLUTION_TOLERANCE);
  EXPECT_NEAR(coefficients[4] + coefficients[5], 1.0 / 3.0, SCIP_SOLUTION_TOLERANCE);
  const double diffX = coefficients[0] - coefficients[1];
  const double diffY = coefficients[2] - coefficients[3];
  const double diffZ = coefficients[4] - coefficients[5];
  EXPECT_NEAR(diffX * diffX + diffY * diffY + diffZ * diffZ, 1.0, SCIP_SOLUTION_TOLERANCE);
  EXPECT_NEAR(coefficients.dot(infidelityMatrix * coefficients), 5.0 / 9.0, SCIP_SOLUTION_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Memory WRST aggregation returns a finite mean and nonnegative variance.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstDataAggregationReturnsFiniteMeanAndNonnegativeVariance) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

  for (std::size_t state1Index = 0; state1Index < states.size(); ++state1Index) {
    for (std::size_t state2Index = 0; state2Index < states.size(); ++state2Index) {
      const std::string key = states[state1Index] + "|" + states[state2Index];
      const std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
      double mean = 0.0;
      if ((state1Index == 4 && state2Index == 4) || (state1Index == 5 && state2Index == 5)) {
        mean = 1.0;
      }
      const double variance = ((state1Index == state2Index) ? 0.01 : 0.001);
      componentResults[circuitConfig] = {{0.0}, {mean}, {variance}};
    }
  }

  const auto aggregated =
      Memory::AggregateData(MEMORY_WRST, componentResults, std::tuple<int, int, int>{2, -1, -1}, 95.0);

  ASSERT_EQ(aggregated.size(), 3u);
  ASSERT_EQ(aggregated[2].size(), 1u);
  EXPECT_TRUE(std::isfinite(aggregated[1][0]));
  EXPECT_GE(aggregated[2][0], 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Random::NormalizeArgumentFormat accepts Uniform, Brickwork and Unitary arguments with single or ranged
///        identifiers (IDs), and rejects a non-numeric ID and a descending range.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, RandomArgumentNormalization) {
  std::string uniformConfig = "Uniform|5|10|1|42";
  std::string normalizedUniform = Random::NormalizeArgumentFormat(uniformConfig);
  EXPECT_FALSE(normalizedUniform.empty()) << "Uniform config should be normalized";

  std::string brickworkConfig = "Brickwork|3|15|17";
  std::string normalizedBrickwork = Random::NormalizeArgumentFormat(brickworkConfig);
  EXPECT_FALSE(normalizedBrickwork.empty()) << "Brickwork config should be normalized";

  std::string unitaryConfig = "Unitary|4|100";
  std::string normalizedUnitary = Random::NormalizeArgumentFormat(unitaryConfig);
  EXPECT_FALSE(normalizedUnitary.empty()) << "Unitary config should be normalized";

  EXPECT_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|invalid"), std::invalid_argument)
      << "Invalid ID format should throw exception";
  EXPECT_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|5:3"), std::invalid_argument)
      << "Invalid ID range should throw exception";

  EXPECT_NO_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|42")) << "Valid single ID should not throw exception";
  EXPECT_NO_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|42:45"))
      << "Valid ID range should not throw exception";
}

////////////////////////////////////////////////////////////
/// @brief A single Random ID is its own component; Uniform, Brickwork and Unitary ID ranges expand to one component
///        per ID.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, RandomComponentConfigurations) {
  std::string singleConfig = "Uniform|5|10|1|42";
  auto singleComponents = Random::GetComponentCircuitConfigurations(singleConfig);
  EXPECT_EQ(singleComponents.size(), 1) << "Single circuit should return one component";
  EXPECT_EQ(singleComponents[0], "Random(" + singleConfig + ")") << "Single circuit should return full config";

  std::string rangeConfig = "Uniform|5|10|1|42:45";
  auto rangeComponents = Random::GetComponentCircuitConfigurations(rangeConfig);
  EXPECT_EQ(rangeComponents.size(), 4) << "Range should return 4 components (42, 43, 44, 45)";

  std::string brickworkConfig = "Brickwork|3|15|17:19";
  auto brickworkComponents = Random::GetComponentCircuitConfigurations(brickworkConfig);
  EXPECT_EQ(brickworkComponents.size(), 3) << "Brickwork range should return 3 components";

  std::string unitaryConfig = "Unitary|4|100:102";
  auto unitaryComponents = Random::GetComponentCircuitConfigurations(unitaryConfig);
  EXPECT_EQ(unitaryComponents.size(), 3) << "Unitary range should return 3 components";
}

////////////////////////////////////////////////////////////
/// @brief Extracts the qubit count from one Uniform circuit identifier.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, RandomUniformQubitCountExtraction) {
  const std::string uniformConfig = "Uniform|5|10|1|42";
  auto [uniformId, qubitCount] = Random::ExtractAttribute(uniformConfig, "QubitCount");
  EXPECT_EQ(qubitCount, 5) << "QubitCount should be extracted correctly";
}

////////////////////////////////////////////////////////////
/// @brief Random::AggregateData returns a single component unchanged and averages Uniform and Brickwork ID ranges
///        pointwise.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, RandomDataAggregation) {
  // Test single component aggregation (should return as-is)
  std::string singleConfig = "Uniform|5|10|1|42";
  std::unordered_map<std::string, std::vector<std::vector<double>>> singleData;
  singleData["Uniform|5|10|1|42"] = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};

  auto singleAggregated = Random::AggregateData(singleConfig, singleData);
  EXPECT_EQ(singleAggregated, singleData.at("Uniform|5|10|1|42"));

  std::string multiConfig = "Uniform|5|10|1|42:44";
  std::unordered_map<std::string, std::vector<std::vector<double>>> multiData;
  multiData["Uniform|5|10|1|42"] = {{1.0, 2.0}, {3.0, 4.0}};
  multiData["Uniform|5|10|1|43"] = {{1.0, 2.0}, {4.0, 5.0}};
  multiData["Uniform|5|10|1|44"] = {{1.0, 2.0}, {5.0, 6.0}};

  auto multiAggregated = Random::AggregateData(multiConfig, multiData);
  ASSERT_EQ(multiAggregated.size(), 2u);
  ASSERT_EQ(multiAggregated[0].size(), 2u);
  ASSERT_EQ(multiAggregated[1].size(), 2u);
  EXPECT_NEAR(multiAggregated[0][0], 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(multiAggregated[0][1], 2.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(multiAggregated[1][0], 4.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(multiAggregated[1][1], 5.0, ROUNDING_TOLERANCE);

  std::string brickworkConfig = "Brickwork|3|15|17:19";
  std::unordered_map<std::string, std::vector<std::vector<double>>> brickworkData;
  brickworkData["Brickwork|3|15|17"] = {{1.0, 2.0}, {3.0, 4.0}};
  brickworkData["Brickwork|3|15|18"] = {{1.0, 2.0}, {4.0, 5.0}};
  brickworkData["Brickwork|3|15|19"] = {{1.0, 2.0}, {5.0, 6.0}};

  auto brickworkAggregated = Random::AggregateData(brickworkConfig, brickworkData);
  ASSERT_EQ(brickworkAggregated.size(), 2u);
  ASSERT_EQ(brickworkAggregated[0].size(), 2u);
  ASSERT_EQ(brickworkAggregated[1].size(), 2u);
  EXPECT_NEAR(brickworkAggregated[0][0], 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(brickworkAggregated[0][1], 2.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(brickworkAggregated[1][0], 4.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(brickworkAggregated[1][1], 5.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Full 36-context covariance propagates a common shift through the worst-state projection.
////////////////////////////////////////////////////////////
TEST(WorstMemoryCovariance, WorstMemoryUsesCrossPauliCovariance) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> series;
  ComponentCovariances covariance;
  const auto contexts = Memory::GetComponentCircuitConfigurations("WRST");
  ASSERT_EQ(contexts.size(), 36U);
  for (const auto& context : contexts) {
    series[context] = {{0.01}, {0.2}, {0.04}};
    for (const auto& other : contexts) {
      covariance[0.01][{context, other}] = 0.04;
    }
  }
  const auto result = Memory::AggregateData("WRST", series, {2, -1, -1}, 95, &covariance);
  EXPECT_NEAR(result[1][0], 0.2, WORST_STATE_TOLERANCE);
  EXPECT_NEAR(result[2][0], 0.04, WORST_STATE_TOLERANCE);
  EXPECT_GE(Memory::AggregateData("WRST", series, {2, -1, -1}, 95)[2][0], result[2][0] - WORST_STATE_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Target strengths beyond the channels' reach are dropped and the kept points stay on the configured grid; the
///        dropped range is reported in verbose mode only, and the construction prints nothing about it at INFO.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, UnreachableTargetStrengthsAreDropped) {
  const auto savedLogging = LOGGING;
  const std::tuple<double, double, std::size_t> configured = {1e-2, 0.9, 5};
  const auto targets = GenerateRange(1e-2, 0.9, 5);
  const auto BuildCapturingOutput = [&](const Logging level) {
    LOGGING = level;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    Circuit built(
        "Memory(+Z)",
        "Depolarizing[CircuitLevel(0)]",
        configured,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {NATIVE_DECODER_IDENTIFIER},
        "StabilizerState",
        false);
    const std::string output = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    LOGGING = savedLogging;
    return std::pair{std::move(built), output};
  };
  auto [quietCircuit, quietOutput] = BuildCapturingOutput(Logging::INFO);
  EXPECT_EQ(quietOutput.find("is unreachable"), std::string::npos) << quietOutput;
  auto [circuit, output] = BuildCapturingOutput(Logging::VERBOSE);
  EXPECT_EQ(quietCircuit().noise.GetChannelInfidelityRange(), circuit().noise.GetChannelInfidelityRange());
  const auto& noise = circuit().noise;
  const auto [minimum, maximum, kept] = noise.GetChannelInfidelityRange();
  ASSERT_GT(kept, 0U);
  ASSERT_LT(kept, targets.size());
  EXPECT_DOUBLE_EQ(minimum, 1e-2);
  EXPECT_DOUBLE_EQ(maximum, targets[kept - 1]);
  const auto keptTargets = GenerateRange(minimum, maximum, kept);
  for (std::size_t index = 0; index < kept; ++index) {
    EXPECT_NEAR(keptTargets[index], targets[index], ROUNDING_TOLERANCE);
  }
  EXPECT_TRUE(noise.localization().IsStrengthReachable(noise, maximum));
  EXPECT_FALSE(noise.localization().IsStrengthReachable(noise, targets[kept]));
  const double reachable = noise.localization().GetMaximumReachableStrength(noise, maximum, targets[kept]);
  EXPECT_GE(reachable, maximum);
  EXPECT_LT(reachable, targets[kept]);
  EXPECT_NE(output.find("is unreachable; using " + std::to_string(kept) + " of 5 target points"), std::string::npos)
      << output;
}

////////////////////////////////////////////////////////////
/// @brief A reachable range is left unchanged, and a range with no reachable point is rejected.
////////////////////////////////////////////////////////////
TEST_F(CircuitTest, ReachableRangesKeptAndUnreachableRangesRejected) {
  Circuit reachable(
      "Memory(+Z)",
      "Depolarizing[CircuitLevel(0)]",
      {1e-3, 1e-1, 5},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {NATIVE_DECODER_IDENTIFIER},
      "StabilizerState",
      false);
  const auto [minimum, maximum, resolution] = reachable().noise.GetChannelInfidelityRange();
  EXPECT_DOUBLE_EQ(minimum, 1e-3);
  EXPECT_DOUBLE_EQ(maximum, 1e-1);
  EXPECT_EQ(resolution, 5U);
  try {
    Circuit unreachable(
        "Memory(+Z)",
        "Depolarizing[CircuitLevel(0)]",
        {0.85, 0.9, 2},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {NATIVE_DECODER_IDENTIFIER},
        "StabilizerState",
        false);
    FAIL() << "Expected a range with no reachable point to throw.";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("no configured channel infidelity is reachable"), std::string::npos)
        << error.what();
  }
}
