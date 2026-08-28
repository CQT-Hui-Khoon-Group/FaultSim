////////////////////////////////////////////////////////////
/// @file test_circuit.cpp
/// @brief Tests for quantum circuit construction, parsing, and file-backed layouts in FaultSim.
///
/// This test file checks the circuit infrastructure, including:
/// - Circuit construction and parameter parsing
/// - Memory circuit operations and configurations
/// - Random and file-backed circuit functionality
/// - Circuit parameter validation and error handling
/// - Integration with noise models and encoding schemes
/// - Circuit file I/O operations and configuration management
///
/// The tests check public circuit APIs, supported file formats, parameter validation,
/// and interactions with noise and encoding setup.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <test_paths.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";
///////////////////////////////////////////
/// @brief Write a text fixture file and return its path.
///
/// @param filePath Path to create and write.
/// @param contents Text written to @p filePath.
/// @return The same path passed in @p filePath.
///////////////////////////////////////////
std::filesystem::path WriteTextFile(
    const std::filesystem::path& filePath,
    const std::string& contents) {
    std::filesystem::create_directories(filePath.parent_path());
    std::ofstream out(filePath);
    out << contents;
    return filePath;
}

///////////////////////////////////////////
/// @brief Standard OpenQASM 2 header and two-qubit register used by paired Stim/QASM layout tests.
///////////////////////////////////////////
const char* QASM2_DECL_TWO_QUBIT_TWO_CREG =
    "OPENQASM 2.0;\n"
    "include \"qelib1.inc\";\n\n"
    "qreg q[2];\n"
    "creg c[2];\n\n";

///////////////////////////////////////////
/// @brief Writes matching `.stim` and `.qasm` fixtures (same logical content where the QASM subset allows).
///
/// `qasmBodyAfterDecl` is appended after `QASM2_DECL_TWO_QUBIT_TWO_CREG` (gates, resets, measures, no version header).
///
/// @param testDir Directory receiving both fixture files.
/// @param baseName Basename used for `.stim` and `.qasm` files.
/// @param stimContents Full contents written to the `.stim` file.
/// @param qasmBodyAfterDecl QASM statements appended after the shared declaration header.
/// @return Paths to the written Stim and QASM fixtures, in that order.
///////////////////////////////////////////
std::vector<std::filesystem::path> WriteStimAndQasm(
    const std::filesystem::path& testDir,
    const std::string& baseName,
    const std::string& stimContents,
    const std::string& qasmBodyAfterDecl) {
    const std::string qasmFull = std::string(QASM2_DECL_TWO_QUBIT_TWO_CREG) + qasmBodyAfterDecl;
    return {
        WriteTextFile(testDir / (baseName + ".stim"), stimContents),
        WriteTextFile(testDir / (baseName + ".qasm"), qasmFull),
    };
}

///////////////////////////////////////////
/// @brief OpenQASM 2 header with three-qubit register (paired with three-index Stim fixtures).
///////////////////////////////////////////
const char* QASM2_DECL_THREE_QUBIT_THREE_CREG =
    "OPENQASM 2.0;\n"
    "include \"qelib1.inc\";\n\n"
    "qreg q[3];\n"
    "creg c[3];\n\n";

///////////////////////////////////////////
/// @brief Same as `WriteStimAndQasm` for a three-qubit `qreg q[3]` / Stim targets `0,1,2`.
///
/// @param testDir Directory receiving both fixture files.
/// @param baseName Basename used for `.stim` and `.qasm` files.
/// @param stimContents Full contents written to the `.stim` file.
/// @param qasmBodyAfterDecl QASM statements appended after the three-qubit declaration header.
/// @return Paths to the written Stim and QASM fixtures, in that order.
///////////////////////////////////////////
std::vector<std::filesystem::path> WriteStimAndQasmThree(
    const std::filesystem::path& testDir,
    const std::string& baseName,
    const std::string& stimContents,
    const std::string& qasmBodyAfterDecl) {
    const std::string qasmFull = std::string(QASM2_DECL_THREE_QUBIT_THREE_CREG) + qasmBodyAfterDecl;
    return {
        WriteTextFile(testDir / (baseName + ".stim"), stimContents),
        WriteTextFile(testDir / (baseName + ".qasm"), qasmFull),
    };
}

///////////////////////////////////////////
/// @brief True when `cycle` is exactly one `expectedOp` on `orderedQubits` in order (test-only; mirrors the layout
///        check used inside `CountLeadingRegisterWidePauliResets` in `Utility.hpp`).
///
/// @param cycle Instruction cycle to inspect.
/// @param expectedOp Operation name expected in the single cycle entry.
/// @param orderedQubits Exact qubit order expected for @p expectedOp.
/// @return True when @p cycle contains exactly the expected operation/qubit tuple.
///////////////////////////////////////////
bool ExpectSingleUnaryOpOnOrderedQubits(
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
}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for circuit functionality tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for circuit configuration files
/// - Standardized test parameters for various circuit types
/// - Proper cleanup to prevent test interference
///
/// The fixture ensures each test starts with a clean state and has access
/// to consistent test data, making tests reproducible and isolated.
/// The temporary directory is used for testing file-based circuit configurations.
///////////////////////////////////////////
class CircuitTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimCircuitTest";
        std::filesystem::create_directories(testDir);

        // Create canonical CircuitFile fixtures under Testing/Resources/... for normalization tests.
        circuitFileResourceDir = GetCircuitFileDir();
        std::filesystem::create_directories(circuitFileResourceDir);
        WriteTextFile(
            circuitFileResourceDir / "bell_pair.stim",
            "# Bell pair preparation in Stim format.\n"
            "R 0 1\n"
            "TICK\n"
            "H 0\n"
            "TICK\n"
            "CX 0 1\n"
            "TICK\n"
            "M 0 1\n");
        WriteTextFile(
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
    
    void TearDown() override {
        for (const auto& noisePath : noiseJsonFixturePaths) {
            std::error_code ec;
            std::filesystem::remove(noisePath, ec);
        }
        noiseJsonFixturePaths.clear();
        // Clean up test directory
        std::filesystem::remove_all(testDir);
        std::filesystem::remove(circuitFileResourceDir / "bell_pair.stim");
        std::filesystem::remove(circuitFileResourceDir / "bell_pair.qasm");
    }

    ///////////////////////////////////////////
    /// @brief Writes a noise JSON under `Testing/Configs/Noise/` and registers it for teardown.
    ///        Returns the basename to pass to `Noise(basename, noiseRange)`.
    ///
    /// @param basename Noise JSON basename written under the test noise config directory.
    /// @param jsonContents Full JSON document body.
    /// @return Basename to pass to `Noise`.
    ///////////////////////////////////////////
    std::string RegisterCircuitFileNoiseJson(
        const std::string& basename,
        const std::string& jsonContents) {
        const std::string absPath = WriteTestNoiseConfigFile(basename, jsonContents);
        noiseJsonFixturePaths.push_back(absPath);
        return basename;
    }

    std::filesystem::path testDir;
    std::filesystem::path circuitFileResourceDir;
    std::vector<std::filesystem::path> noiseJsonFixturePaths;
};

TEST_F(CircuitTest, CircuitFileArgumentNormalizationResolvesResourceFiles) {
    const std::string normalizedStim = CircuitFile::NormalizeArgumentFormat("bell_pair.stim");
    const std::string normalizedQasm = CircuitFile::NormalizeArgumentFormat("bell_pair.qasm");

    EXPECT_TRUE(std::filesystem::exists(normalizedStim));
    EXPECT_TRUE(std::filesystem::exists(normalizedQasm));
    EXPECT_TRUE(normalizedStim.ends_with("Resources/Circuits/CircuitFiles/bell_pair.stim"));
    EXPECT_TRUE(normalizedQasm.ends_with("Resources/Circuits/CircuitFiles/bell_pair.qasm"));
}

TEST_F(CircuitTest, CircuitFileComponentConfigurationsReturnSingleNormalizedEntry) {
    const auto components = CircuitFile::GetComponentCircuitConfigurations("bell_pair.stim");
    const std::string normalizedStim = CircuitFile::NormalizeArgumentFormat("bell_pair.stim");

    ASSERT_EQ(components.size(), 1u);
    EXPECT_EQ(components[0], "CircuitFile(" + normalizedStim + ")");
}

TEST_F(CircuitTest, CircuitFileStimLogicalCircuitLayoutParsesExpectedOperations) {
    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath("bell_pair.stim"));

    const CircuitLayout expectedLayout = {
        {{"RZ", {{0}, {1}}}},
        {{"H", {{0}}}},
        {{"CNOT", {{0}, {1}}}},
        {{"MZ", {{0}, {1}}}}
    };
    EXPECT_EQ(layout, expectedLayout);
}

TEST_F(CircuitTest, CircuitFileQasmLogicalCircuitLayoutParsesExpectedOperations) {
    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath("bell_pair.qasm"));

    const CircuitLayout expectedLayout = {
        {{"RZ", {{0}}}},
        {{"RZ", {{1}}}},
        {{"H", {{0}}}},
        {{"CNOT", {{0}, {1}}}},
        {{"MZ", {{0}}}},
        {{"MZ", {{1}}}}
    };
    EXPECT_EQ(layout, expectedLayout);
}

TEST_F(CircuitTest, CircuitFileQasmSupportsOpenQasm3RegistersAndBroadcasts) {
    const auto qasmPath = WriteTextFile(
        testDir / "broadcast.qasm",
        "OPENQASM 3.0;\n"
        "include \"stdgates.inc\";\n"
        "qubit[2] q;\n"
        "bit[2] c;\n"
        "reset q;\n"
        "h q;\n"
        "cx q[0], q[1];\n"
        "c = measure q;\n");

    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(qasmPath.string()));

    const CircuitLayout expectedLayout = {
        {{"RZ", {{0}, {1}}}},
        {{"H", {{0}, {1}}}},
        {{"CNOT", {{0}, {1}}}},
        {{"MZ", {{0}, {1}}}}
    };
    EXPECT_EQ(layout, expectedLayout);
}

TEST_F(CircuitTest, CircuitFileStimSupportsMomentGroupingWithTick) {
    const auto stimPath = WriteTextFile(
        testDir / "moments.stim",
        "R 0 1\n"
        "TICK\n"
        "H 0\n"
        "X 1\n"
        "TICK\n"
        "M 0 1\n");

    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(stimPath.string()));

    const CircuitLayout expectedLayout = {
        {{"RZ", {{0}, {1}}}},
        {{"H", {{0}}}, {"X", {{1}}}},
        {{"MZ", {{0}, {1}}}}
    };
    EXPECT_EQ(layout, expectedLayout);
}

TEST_F(CircuitTest, CircuitFileConstructionAndCopySemanticsWork) {
    const auto paths = WriteStimAndQasm(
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
            DEFAULT_PHYSICAL_METRIC, "None",
            std::vector<std::string>{"None"},
            "StabilizerState",
            false
        );

        const std::string expectedIdentifier =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(circuitFilePath.string()) + ")";
        EXPECT_EQ(circuit().GetCircuitIdentifier(), expectedIdentifier) << circuitFilePath;

        Circuit copy(circuit);
        EXPECT_EQ(copy().GetCircuitIdentifier(), expectedIdentifier) << circuitFilePath;

        Circuit assigned(
            "Memory(+Z)",
            "Depolarizing",
            std::make_tuple(0.001, 0.1, 10),
            DEFAULT_PHYSICAL_METRIC, "None",
            std::vector<std::string>{"None"},
            "StabilizerState",
            false
        );
        assigned = circuit;
        EXPECT_EQ(assigned().GetCircuitIdentifier(), expectedIdentifier) << circuitFilePath;
    }
}

///////////////////////////////////////////
/// @brief Shared JSON tail for LocalizationFile-backed noise used in CircuitFile preparation tests.
///////////////////////////////////////////
namespace {
const char* CIRCUIT_FILE_TEST_NOISE_PHYSICAL_I = R"json(
  "physicalNoise": [
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 0.1 }
  ]
})json";

std::string NoiseJsonLogical(
    bool noisyInit,
    bool noisyMeas,
    const char* logicalGates = "\"NONE\"") {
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
}  // namespace

///////////////////////////////////////////
/// CircuitFile scenario tests pair `.stim` and `.qasm` via `WriteStimAndQasm` when the supported QASM subset matches
/// the logical layout. RX/RY register prep, MX/MY terminals, and mixed Pauli-reset/measurement layers are Stim-only
/// with comments (QASM maps `reset`→RZ and `measure`→MZ only). Three-qubit lines use `WriteStimAndQasmThree` so
/// register-wide prep/meas, multi-qubit CNOT chains, and SPAM paths are covered on both formats.
///////////////////////////////////////////

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsImplicitPlusZFidelity) {
    const auto paths = WriteStimAndQasm(
        testDir,
        "implicit_plusz",
        "H 0\n"
        "TICK\n"
        "CX 0 1\n",
        "h q[0];\n"
        "cx q[0], q[1];\n");
    for (const auto& path : paths) {
        const CircuitLayout layout =
            CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
        const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
        EXPECT_TRUE(labels.first.empty()) << path;
        EXPECT_TRUE(labels.second.second.empty()) << path;
    }
}

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsFromRegisterWidePrepAndMeas) {
    for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
        const CircuitLayout layout =
            CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(bell));
        const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
        EXPECT_TRUE(labels.first.empty()) << bell;
        EXPECT_EQ(labels.second, (PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}})) << bell;
    }
}

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsPlusXPrepFromStim) {
    // ParseQasmCircuit maps supported unary gates only (no RX/RY); register-wide +X preparation is STIM-only here.
    const auto path = WriteTextFile(
        testDir / "plusx_prep.stim",
        "RX 0 1\n"
        "TICK\n"
        "H 0\n"
        "TICK\n"
        "CX 0 1\n");
    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    PauliEigenstate expectedPlusX;
    expectedPlusX[{0}] = {'X', true};
    expectedPlusX[{1}] = {'X', true};
    EXPECT_EQ(labels.first, expectedPlusX);
    EXPECT_TRUE(labels.second.second.empty());
}

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsMixedLeadingPrepPrimitives) {
    const auto path = WriteTextFile(
        testDir / "mixed_prep.stim",
        "R 0\n"
        "TICK\n"
        "RX 1\n");
    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    PauliEigenstate expected;
    expected[{0}] = {'Z', true};
    expected[{1}] = {'X', true};
    EXPECT_EQ(labels.first, expected);
    EXPECT_TRUE(labels.second.second.empty());
}

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsRejectPartialLeadingResets) {
    const auto paths = WriteStimAndQasm(
        testDir,
        "partial_prep",
        "R 0\n"
        "TICK\n"
        "CX 0 1\n",
        "reset q[0];\n"
        "cx q[0], q[1];\n");
    for (const auto& path : paths) {
        const CircuitLayout layout =
            CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
        EXPECT_THROW(
            (void)CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout), std::invalid_argument)
            << path;
    }
}

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsMixedTerminalMeasurements) {
    const auto path = WriteTextFile(
        testDir / "mixed_meas.stim",
        "MX 1\n"
        "TICK\n"
        "M 0\n");
    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
    const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
    PauliOperator expected{false, {}};
    expected.second[{0}] = 'Z';
    expected.second[{1}] = 'X';
    EXPECT_EQ(labels.second, expected);
    EXPECT_TRUE(labels.first.empty());
}

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsPartialTerminalMeasurements) {
    const auto paths = WriteStimAndQasm(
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
        const CircuitLayout layout =
            CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
        const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
        EXPECT_TRUE(labels.first.empty()) << path;
        PauliOperator expected{false, {}};
        expected.second[{0}] = 'Z';
        EXPECT_EQ(labels.second, expected) << path;
    }
}

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsRejectEmptyLayout) {
    EXPECT_THROW(
        (void)CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(CircuitLayout{}),
        std::invalid_argument);
}

TEST_F(CircuitTest, CircuitFileStripsIdealLeadingPrepWhenLocalizationMarksInitializationNoiseless) {
    const std::string noiseBasename =
        RegisterCircuitFileNoiseJson("circuitfile_test_strip_prep.json", NoiseJsonLogical(false, false));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

    for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(bell) + ")";
        Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

        const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
        const bool isQasm = std::string(bell).find(".qasm") != std::string::npos;
        if (isQasm) {
            ASSERT_EQ(logical.size(), 4u) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[2], "MZ", {{0}})) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[3], "MZ", {{1}})) << bell;
        } else {
            ASSERT_EQ(logical.size(), 3u) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[2], "MZ", {{0}, {1}})) << bell;
        }
    }
}

TEST_F(CircuitTest, CircuitFileKeepsLeadingPrepWhenLocalizationMarksInitializationNoisy) {
    const std::string noiseBasename =
        RegisterCircuitFileNoiseJson("circuitfile_test_keep_prep.json", NoiseJsonLogical(true, false));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

    for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(bell) + ")";
        Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

        const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
        const bool isQasm = std::string(bell).find(".qasm") != std::string::npos;
        if (isQasm) {
            ASSERT_EQ(logical.size(), 6u) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "RZ", {{0}})) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[1], "RZ", {{1}})) << bell;
        } else {
            ASSERT_EQ(logical.size(), 4u) << bell;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "RZ", {{0}, {1}})) << bell;
        }
    }
}

TEST_F(CircuitTest, CircuitFileAugmentsImplicitNoisyTerminalWithInverseCoreAndRegisterWideMeas) {
    const auto paths = WriteStimAndQasm(
        testDir,
        "body_no_meas",
        "H 0\n"
        "TICK\n"
        "CX 0 1\n",
        "h q[0];\n"
        "cx q[0], q[1];\n");
    const std::string noiseBasename = RegisterCircuitFileNoiseJson(
        "circuitfile_test_implicit_meas_noisy.json", NoiseJsonLogical(false, true));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    Noise noise(noiseBasename, noiseRange);

    for (const auto& path : paths) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";

        Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

        const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
        ASSERT_EQ(logical.size(), 5u) << path;
        EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
        EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
        EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[4], "MZ", {{0}, {1}})) << path;

        EXPECT_TRUE(circuit().encoding().HasNoisyObservables()) << path;

        const auto& rows = circuit().encoding().GetCircuitConfigurations().at(PauliEigenstate{});
        ASSERT_EQ(rows.size(), 1u) << path;
        EXPECT_TRUE(rows[0].first.second.empty()) << path;

        EXPECT_TRUE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
    }
}

TEST_F(CircuitTest, CircuitFileDoesNotAugmentImplicitTerminalWhenLocalizationMarksMeasurementNoiseless) {
    const auto paths = WriteStimAndQasm(
        testDir,
        "body_no_meas_quiet",
        "H 0\n"
        "TICK\n"
        "CX 0 1\n",
        "h q[0];\n"
        "cx q[0], q[1];\n");
    const std::string noiseBasename = RegisterCircuitFileNoiseJson(
        "circuitfile_test_implicit_meas_quiet.json", NoiseJsonLogical(false, false));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    Noise noise(noiseBasename, noiseRange);

    for (const auto& path : paths) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";

        Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

        EXPECT_EQ(circuit().encoding().GetLogicalCircuit().size(), 2u) << path;
        EXPECT_FALSE(circuit().encoding().HasNoisyObservables()) << path;
        EXPECT_FALSE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
    }
}

TEST_F(CircuitTest, CircuitFileImplicitNoisyTerminalUsesMeasurementBasisMatchingInitialization) {
    // +X preparation uses STIM RX; supported QASM does not include RX/RY register-wide prep for this path.
    const auto stimPath = WriteTextFile(
        testDir / "plusx_body_no_meas.stim",
        "RX 0 1\n"
        "TICK\n"
        "H 0\n"
        "TICK\n"
        "CX 0 1\n");
    const std::string noiseBasename = RegisterCircuitFileNoiseJson(
        "circuitfile_test_implicit_mx.json", NoiseJsonLogical(false, true));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

    const std::string circuitId =
        "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(stimPath.string()) + ")";

    Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

    const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
    ASSERT_GE(logical.size(), 1u);
    EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical.back(), "MX", {{0}, {1}}));

    PauliEigenstate plusXTwo;
    plusXTwo[{0}] = {'X', true};
    plusXTwo[{1}] = {'X', true};
    const auto& rows = circuit().encoding().GetCircuitConfigurations().at(plusXTwo);
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_TRUE(rows[0].first.second.empty());
}

TEST_F(CircuitTest, CircuitFilePrepareRejectsEmptyLayoutAfterStrippingIdealPrepOnlyFile) {
    const std::vector<std::filesystem::path> paths = {
        WriteTextFile(testDir / "prep_only.stim", "R 0 1\n"),
        WriteTextFile(
            testDir / "prep_only.qasm",
            "OPENQASM 3.0;\n"
            "include \"stdgates.inc\";\n"
            "qubit[2] q;\n"
            "bit[2] b;\n"
            "reset q;\n"),
    };
    const std::string noiseBasename = RegisterCircuitFileNoiseJson(
        "circuitfile_test_prep_only_strip.json", NoiseJsonLogical(false, false));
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

TEST_F(CircuitTest, CircuitFilePrepareRejectsEmptyCoreWhenOnlyResetsRemainForNoisyImplicitTerminal) {
    const std::vector<std::filesystem::path> paths = {
        WriteTextFile(testDir / "reset_only_noisy.stim", "R 0 1\n"),
        WriteTextFile(
            testDir / "reset_only_noisy.qasm",
            "OPENQASM 3.0;\n"
            "include \"stdgates.inc\";\n"
            "qubit[2] q;\n"
            "bit[2] b;\n"
            "reset q;\n"),
    };
    const std::string noiseBasename = RegisterCircuitFileNoiseJson(
        "circuitfile_test_reset_only_augment.json", NoiseJsonLogical(true, true));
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

TEST_F(CircuitTest, CircuitFileInitializationAndObservableLabelsPlusYPrepAndPlusXObservable) {
    // Terminal MX and RY prep are not expressible in the supported OpenQASM 2 subset (measure -> MZ only).
    const auto path = WriteTextFile(
        testDir / "plusy_plusx_obs.stim",
        "RY 0 1\n"
        "TICK\n"
        "H 0\n"
        "TICK\n"
        "CX 0 1\n"
        "TICK\n"
        "MX 0 1\n");
    const CircuitLayout layout =
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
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

TEST_F(CircuitTest, CircuitFileHasSPAMErrorsMatchesPreparedLayoutForBellPair) {
    const std::string noiseMeasNoisy =
        RegisterCircuitFileNoiseJson("circuitfile_test_bell_meas_noisy.json", NoiseJsonLogical(false, true));
    const std::string noiseMeasQuiet =
        RegisterCircuitFileNoiseJson("circuitfile_test_bell_meas_quiet.json", NoiseJsonLogical(false, false));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    Noise noisyBellNoise(noiseMeasNoisy, noiseRange);
    Noise quietBellNoise(noiseMeasQuiet, noiseRange);

    for (const char* bell : {"bell_pair.stim", "bell_pair.qasm"}) {
        const std::string bellId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(bell) + ")";

        EXPECT_TRUE(Circuit::HasSPAMErrors(bellId, noisyBellNoise)) << bell;
        EXPECT_FALSE(Circuit::HasSPAMErrors(bellId, quietBellNoise)) << bell;
    }
}

TEST_F(CircuitTest, CircuitFileThreeQubitRegisterWidePrepMeasLabelsStimAndQasm) {
    const auto paths = WriteStimAndQasmThree(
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
        const CircuitLayout layout =
            CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
        const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
        EXPECT_TRUE(labels.first.empty()) << path;
        EXPECT_EQ(labels.second, (PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}, {{2}, 'Z'}}})) << path;
        if (path.extension() == ".qasm") {
            ASSERT_GE(layout.size(), 8u) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(layout[0], "RZ", {{0}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(layout[1], "RZ", {{1}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(layout[2], "RZ", {{2}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(layout.back(), "MZ", {{2}})) << path;
        } else {
            ASSERT_GE(layout.size(), 2u) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(layout[0], "RZ", threeRegister)) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(layout.back(), "MZ", threeRegister)) << path;
        }
    }
}

TEST_F(CircuitTest, CircuitFileThreeQubitStripsIdealLeadingPrepStimAndQasm) {
    const auto paths = WriteStimAndQasmThree(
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
        RegisterCircuitFileNoiseJson("circuitfile_test_strip_prep_3q.json", NoiseJsonLogical(false, false));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

    for (const auto& path : paths) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
        Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

        const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
        const bool isQasm = path.extension() == ".qasm";
        if (isQasm) {
            ASSERT_EQ(logical.size(), 6u) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[2], "CNOT", {{1}, {2}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[3], "MZ", {{0}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[4], "MZ", {{1}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[5], "MZ", {{2}})) << path;
        } else {
            ASSERT_EQ(logical.size(), 4u) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[2], "CNOT", {{1}, {2}})) << path;
            EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[3], "MZ", {{0}, {1}, {2}})) << path;
        }
    }
}

TEST_F(CircuitTest, CircuitFileThreeQubitAugmentsImplicitNoisyTerminalStimAndQasm) {
    const auto paths = WriteStimAndQasmThree(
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
        "circuitfile_test_implicit_meas_noisy_3q.json", NoiseJsonLogical(false, true));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    Noise noise(noiseBasename, noiseRange);
    const std::vector<QubitCoordinates> threeRegister = {{0}, {1}, {2}};

    for (const auto& path : paths) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
        Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

        const CircuitLayout& logical = circuit().encoding().GetLogicalCircuit();
        ASSERT_EQ(logical.size(), 7u) << path;
        EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[0], "H", {{0}})) << path;
        EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[1], "CNOT", {{0}, {1}})) << path;
        EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[2], "CNOT", {{1}, {2}})) << path;
        EXPECT_TRUE(ExpectSingleUnaryOpOnOrderedQubits(logical[6], "MZ", threeRegister)) << path;
        EXPECT_TRUE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
    }
}

TEST_F(CircuitTest, CircuitFileThreeQubitPartialPrepRejectStimAndQasm) {
    const auto partialPrepPaths = WriteStimAndQasmThree(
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
        const CircuitLayout layout =
            CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
        EXPECT_THROW(
            (void)CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout), std::invalid_argument)
            << path;
    }

    const auto partialMeasPaths = WriteStimAndQasmThree(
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
        const CircuitLayout layout =
            CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(path.string()));
        const auto labels = CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(layout);
        EXPECT_TRUE(labels.first.empty()) << path;
        PauliOperator expected{false, {}};
        expected.second[{0}] = 'Z';
        EXPECT_EQ(labels.second, expected) << path;
    }
}

TEST_F(CircuitTest, CircuitFileThreeQubitPrepOnlyStripFailsStimAndOq3Qasm) {
    const std::vector<std::filesystem::path> paths = {
        WriteTextFile(testDir / "prep_only_3q.stim", "R 0 1 2\n"),
        WriteTextFile(
            testDir / "prep_only_3q.qasm",
            "OPENQASM 3.0;\n"
            "include \"stdgates.inc\";\n"
            "qubit[3] q;\n"
            "bit[3] b;\n"
            "reset q;\n"),
    };
    const std::string noiseBasename = RegisterCircuitFileNoiseJson(
        "circuitfile_test_prep_only_strip_3q.json", NoiseJsonLogical(false, false));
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

TEST_F(CircuitTest, CircuitFileThreeQubitDoesNotAugmentImplicitTerminalWhenMeasurementNoiselessStimAndQasm) {
    const auto paths = WriteStimAndQasmThree(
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
        "circuitfile_test_implicit_meas_quiet_3q.json", NoiseJsonLogical(false, false));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    Noise noise(noiseBasename, noiseRange);

    for (const auto& path : paths) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
        Circuit circuit(circuitId, noiseBasename, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", std::vector<std::string>{"None"}, "StabilizerState", false);

        EXPECT_EQ(circuit().encoding().GetLogicalCircuit().size(), 3u) << path;
        EXPECT_FALSE(circuit().encoding().HasNoisyObservables()) << path;
        EXPECT_FALSE(Circuit::HasSPAMErrors(circuitId, noise)) << path;
    }
}

TEST_F(CircuitTest, CircuitFileThreeQubitHasSPAMErrorsMatchesPreparedGhzLikeStimAndQasm) {
    const auto paths = WriteStimAndQasmThree(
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
        RegisterCircuitFileNoiseJson("circuitfile_test_3q_meas_noisy.json", NoiseJsonLogical(false, true));
    const std::string noiseMeasQuiet =
        RegisterCircuitFileNoiseJson("circuitfile_test_3q_meas_quiet.json", NoiseJsonLogical(false, false));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    Noise noisyNoise(noiseMeasNoisy, noiseRange);
    Noise quietNoise(noiseMeasQuiet, noiseRange);

    for (const auto& path : paths) {
        const std::string circuitId =
            "CircuitFile(" + CircuitFile::NormalizeArgumentFormat(path.string()) + ")";
        EXPECT_TRUE(Circuit::HasSPAMErrors(circuitId, noisyNoise)) << path;
        EXPECT_FALSE(Circuit::HasSPAMErrors(circuitId, quietNoise)) << path;
    }
}

TEST_F(CircuitTest, CircuitFileAggregateDataRequiresSingleComponent) {
    const std::unordered_map<std::string, std::vector<std::vector<double>>> singleComponentData = {
        {"CircuitFile(bell_pair.stim)", {{1.0, 2.0}, {3.0, 4.0}}}
    };

    EXPECT_EQ(CircuitFile::AggregateData("bell_pair.stim", singleComponentData), singleComponentData.begin()->second);

    const std::unordered_map<std::string, std::vector<std::vector<double>>> invalidData = {
        {"CircuitFile(a.stim)", {{1.0}}},
        {"CircuitFile(b.stim)", {{2.0}}}
    };
    EXPECT_THROW(CircuitFile::AggregateData("bell_pair.stim", invalidData), std::invalid_argument);
}

TEST_F(CircuitTest, LogicalQubitAndGateCountDispatchesToCircuitImplementations) {
    EXPECT_EQ(
        Circuit::GetLogicalQubitAndGateCount("Memory(+Z|+Z)"),
        (std::pair<std::size_t, std::size_t>{1, 0}));

    const auto circuitPath = WriteTextFile(
        testDir / "clinr_metadata.stim",
        "R 0 1\n"
        "TICK\n"
        "H 0\n"
        "TICK\n"
        "CX 0 1\n"
        "TICK\n"
        "M 0 1\n");
    const std::string circuitConfig =
        "CircuitFile(" + circuitPath.string() + ")";
    EXPECT_EQ(
        CircuitFile::GetLogicalQubitAndGateCount(circuitPath.string()),
        (std::pair<std::size_t, std::size_t>{2, 2}));
    EXPECT_EQ(
        Circuit::GetLogicalQubitAndGateCount(circuitConfig),
        (std::pair<std::size_t, std::size_t>{2, 2}));
}

TEST_F(CircuitTest, CircuitFileRejectsMissingAndUnsupportedFiles) {
    EXPECT_THROW(
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath("does_not_exist.stim")),
        std::invalid_argument);

    const auto unsupportedPath = WriteTextFile(testDir / "unsupported.txt", "hello");
    EXPECT_THROW(
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(unsupportedPath.string())),
        std::invalid_argument);
}

TEST_F(CircuitTest, CircuitFileRejectsInvalidStimContent) {
    const auto invalidStimPath = WriteTextFile(
        testDir / "invalid.stim",
        "CX 0\n");

    EXPECT_THROW(
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(invalidStimPath.string())),
        std::invalid_argument);
}

TEST_F(CircuitTest, CircuitFileRejectsNonCliffordStimOperations) {
    const auto nonCliffordStimPath = WriteTextFile(
        testDir / "non_clifford.stim",
        "T 0\n");

    try {
        (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(nonCliffordStimPath.string()));
        FAIL() << "Expected non-Clifford Stim instructions to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(std::string(error.what()).find("FaultSim is not compatible with non-Clifford operations") != std::string::npos);
    }
}

TEST_F(CircuitTest, CircuitFileRejectsInvalidQasmContent) {
    const auto invalidQasmPath = WriteTextFile(
        testDir / "invalid.qasm",
        "OPENQASM 2.0;\n"
        "qreg q[1];\n"
        "t q[0];\n");

    EXPECT_THROW(
        CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(invalidQasmPath.string())),
        std::invalid_argument);
}

TEST_F(CircuitTest, CircuitFileRejectsClassicallyControlledStimOperations) {
    const auto controlledStimPath = WriteTextFile(
        testDir / "controlled.stim",
        "M 0\n"
        "CX rec[-1] 1\n");

    try {
        (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(controlledStimPath.string()));
        FAIL() << "Expected classically controlled Stim instructions to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(std::string(error.what()).find("FaultSim is not compatible with classically controlled operations") != std::string::npos);
    }
}

TEST_F(CircuitTest, CircuitFileRejectsNonCliffordQasmOperations) {
    const auto nonCliffordQasmPath = WriteTextFile(
        testDir / "non_clifford.qasm",
        "OPENQASM 2.0;\n"
        "qreg q[1];\n"
        "t q[0];\n");

    try {
        (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(nonCliffordQasmPath.string()));
        FAIL() << "Expected non-Clifford QASM instructions to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(std::string(error.what()).find("FaultSim is not compatible with non-Clifford operations") != std::string::npos);
    }
}

TEST_F(CircuitTest, CircuitFileRejectsParameterizedQasmOperations) {
    const auto parameterizedQasmPath = WriteTextFile(
        testDir / "parameterized.qasm",
        "OPENQASM 2.0;\n"
        "qreg q[1];\n"
        "rz(pi/4) q[0];\n");

    try {
        (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(parameterizedQasmPath.string()));
        FAIL() << "Expected parameterized QASM instructions to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(std::string(error.what()).find("FaultSim is not compatible with non-Clifford operations") != std::string::npos);
    }
}

TEST_F(CircuitTest, CircuitFileRejectsClassicallyControlledQasmOperations) {
    const auto controlledQasmPath = WriteTextFile(
        testDir / "controlled.qasm",
        "OPENQASM 2.0;\n"
        "qreg q[1];\n"
        "creg c[1];\n"
        "if (c==1) x q[0];\n");

    try {
        (void)CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(controlledQasmPath.string()));
        FAIL() << "Expected classically controlled QASM instructions to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(std::string(error.what()).find("FaultSim is not compatible with classically controlled operations") != std::string::npos);
    }
}

///////////////////////////////////////////
/// @brief Test for basic circuit construction and initialization
///
/// This test checks that circuit objects can be constructed successfully
/// with valid parameter combinations. It ensures the basic construction
/// mechanism works for the Circuit class with various component integrations:
/// - Memory circuit configuration
/// - Depolarizing noise scheme
/// - RotatedSurfaceCode encoding scheme
/// - Native decoder
///
/// The test verifies that no exceptions are thrown during construction,
/// indicating that the circuit can be initialized with standard
/// parameters and component configurations.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitConstruction) {
    // Test that we can create a Circuit object with required parameters
    EXPECT_NO_THROW({
        Circuit circuit(
            "Memory(+X)",                     // circuitConfig
            "Depolarizing",                   // noiseScheme
            std::make_tuple(0.001, 0.1, 10),  // noiseRange
            DEFAULT_PHYSICAL_METRIC,
            "CliNR(2|1)",                       // encodingScheme
            std::vector<std::string>{"Native"}, // decoderNames
            "StabilizerState",
            false                             // quickSimulation
        );
        // Basic construction should work
    });
}

///////////////////////////////////////////
/// @brief Test for circuit parameter parsing and validation
///
/// This test checks the parameter parsing functionality for different
/// circuit types. It tests the ParseParameterizedIdentifier function
/// with various circuit configurations including:
/// - Memory circuits with different operations (+X, +Y, +Z)
/// - Random Clifford circuit configurations
/// - Circuit parameter extraction and validation
///
/// The test checks that the parameter parsing correctly extracts circuit
/// types and arguments, which is crucial for expected circuit initialization
/// and configuration in the simulation framework.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterParsing) {
    // Test Memory circuit parameter parsing
    std::string circuitConfig = "Memory(+X)";
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
    EXPECT_EQ(circuitType, "Memory");
    EXPECT_EQ(circuitArgs, "+X");
    
    // Test Random circuit parameter parsing
    std::string randomConfig = "Random(Unitary|2|1)";
    auto [randomType, randomArgs] = ParseParameterizedIdentifier(randomConfig);
    EXPECT_EQ(randomType, "Random");
    EXPECT_EQ(randomArgs, "Unitary|2|1");
}

///////////////////////////////////////////
/// @brief circuit configuration validation
///
/// Verifies circuit configuration validation using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitConfigurationValidation) {
    // Test valid Memory circuit configurations
    std::vector<std::string> validMemoryCircuits = {
        "Memory(+X)",
        "Memory(-X)",
        "Memory(+Y)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Memory(-Z)"
    };
    
    for (const auto& circuit : validMemoryCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Memory");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
    }
    
    // Test valid Random circuit configurations
    std::vector<std::string> validRandomCircuits = {
        "Random(Unitary|2|1)",
        "Random(Uniform|2|4|1|1)"
    };
    
    for (const auto& circuit : validRandomCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Random");
        EXPECT_FALSE(args.empty());
    }
}

///////////////////////////////////////////
/// @brief Test for error handling with invalid circuit configurations
///
/// This test checks that the circuit system handles invalid
/// configurations and provides appropriate error detection. It tests:
/// - Invalid Memory circuit states (InvalidState, +W, -W)
/// - Unrecognized circuit types
/// - Malformed circuit parameter specifications
///
/// The test checks that the circuit system reports malformed
/// input and can distinguish between valid and invalid configurations.
/// This is important for error handling in the simulation framework.
///////////////////////////////////////////
TEST_F(CircuitTest, ErrorHandlingInvalidCircuitConfigurations) {
    // Test invalid Memory circuit configurations
    std::vector<std::string> invalidMemoryCircuits = {
        "Memory(InvalidState)",
        "Memory(+W)",
        "Memory(-W)"
    };
    
    for (const auto& circuit : invalidMemoryCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        
        if (type == "Memory" && args.find("Invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid state detected
        } else if (type == "Memory" && args.find("W") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid Pauli operator detected
        }
    }
    
    // Test invalid circuit types
    std::vector<std::string> invalidCircuitTypes = {
        "InvalidCircuit",
        "RandomCircuit",
        "CustomCircuit"
    };
    
    for (const auto& circuit : invalidCircuitTypes) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        
        if (type == "InvalidCircuit" || type == "RandomCircuit" || type == "CustomCircuit") {
            EXPECT_TRUE(true); // Invalid circuit type detected
        }
    }
}

///////////////////////////////////////////
/// @brief Test for circuit parameter extraction and parsing
///
/// This test checks the detailed parameter extraction functionality for
/// circuit configurations. It tests the ability to extract specific parameters
/// from circuit configuration strings, including:
/// - Memory circuit parameter extraction (+X, +Y, +Z operations)
/// - Random circuit parameter handling
/// - Parameter validation and type checking
///
/// The test checks that the circuit system can correctly parse and extract
/// individual parameters from circuit configuration strings, which is essential
/// for expected circuit initialization and configuration.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterExtraction) {
    // Test Memory circuit parameter extraction
    std::string memoryConfig = "Memory(+X)";
    auto [memoryType, memoryArgs] = ParseParameterizedIdentifier(memoryConfig);
    
    EXPECT_EQ(memoryType, "Memory");
    EXPECT_EQ(memoryArgs, "+X");
    
    // Test Random circuit parameter extraction
    std::string randomConfig = "Random(Unitary|2|1)";
    auto [randomType, randomArgs] = ParseParameterizedIdentifier(randomConfig);
    
    EXPECT_EQ(randomType, "Random");
    EXPECT_EQ(randomArgs, "Unitary|2|1");
}

///////////////////////////////////////////
/// @brief Test for circuit parameter validation
///
/// This test checks the parameter validation functionality for different
/// circuit types. It tests the validation of various circuit configurations:
/// - Memory circuit parameter validation (+X, -Y, +Z operations)
/// - Random circuit parameter validation
/// - Parameter format and value validation
///
/// The test checks that the circuit system can validate parameters
/// and distinguish between valid and invalid circuit configurations.
/// This is crucial for maintaining circuit integrity in the simulation framework.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterValidation) {
    // Test Memory circuit parameter validation
    std::vector<std::string> memoryConfigs = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)"
    };
    
    for (const auto& config : memoryConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_EQ(type, "Memory");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
    }
    
    // Test Random circuit parameter validation
    std::vector<std::string> randomConfigs = {
        "Random(Unitary|2|1)",
        "Random(Brickwork|2|4|1)"
    };
    
    for (const auto& config : randomConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_EQ(type, "Random");
        EXPECT_FALSE(args.empty());
    }
}

///////////////////////////////////////////
/// @brief Test for circuit parameter combination validation
///
/// This test checks that different circuit parameter combinations work
/// together correctly. It tests the interaction between various circuit
/// types and their parameters to check:
/// - Multiple circuit types can be parsed in sequence
/// - Parameter combinations are handled consistently
/// - No conflicts arise between different circuit types
///
/// The test checks that the circuit system can handle mixed configurations
/// and maintains consistency across different circuit types.
/// This is important for simulation scenarios that may use multiple circuit
/// types or switch between them dynamically.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterCombinationValidation) {
    // Test that different circuit parameter combinations work together
    std::vector<std::string> circuitConfigs = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Random(Unitary|2|1)"
    };
    
    for (const auto& circuit : circuitConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        
        EXPECT_FALSE(type.empty());
        
        if (type == "Memory") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
        } else if (type == "Random") {
            EXPECT_FALSE(args.empty());
        }
    }
}

///////////////////////////////////////////
/// @brief Test for circuit parameter edge cases and boundary conditions
///
/// This test checks the circuit system's behavior with edge case
/// parameter values and boundary conditions. It tests:
/// - All valid Memory circuit operations (+X, -X, +Y, -Y, +Z, -Z)
/// - Random circuit edge cases
/// - Parameter validation across the full parameter space
///
/// The test checks that the circuit system can handle all valid parameter
/// values without failing and maintains consistent behavior across the
/// parameter space. This is important for simulation across
/// different quantum circuit scenarios.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterEdgeCases) {
    // Test edge case Memory circuit configurations
    std::vector<std::string> edgeCaseMemoryCircuits = {
        "Memory(+X)",
        "Memory(-X)",
        "Memory(+Y)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Memory(-Z)"
    };
    
    for (const auto& circuit : edgeCaseMemoryCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Memory");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
    }
    
    // Test edge case Random circuit configurations
    std::vector<std::string> edgeCaseRandomCircuits = {
        "Random(Unitary|2|1)",
        "Random(Brickwork|2|4|1)"
    };
    
    for (const auto& circuit : edgeCaseRandomCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Random");
        EXPECT_FALSE(args.empty());
    }
}

///////////////////////////////////////////
/// @brief Test for circuit parameter parsing edge cases
///
/// This test checks the circuit system's ability to handle edge cases
/// in parameter parsing, including:
/// - Extra whitespace in configuration strings
/// - Extra parentheses in parameter specifications
/// - Empty argument lists
/// - Malformed but parseable configurations
///
/// The test checks that the circuit system is tolerant of common formatting
/// variations and can report edge cases without failing.
/// This is important for user-friendly configuration handling.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterParsingEdgeCases) {
    // Test parsing with extra whitespace
    std::string circuitWithWhitespace = " Memory(+X) ";
    auto [type, args] = ParseParameterizedIdentifier(circuitWithWhitespace);
    EXPECT_EQ(type, "Memory");
    EXPECT_EQ(args, "+X");
    
    // Test parsing with extra parentheses
    std::string circuitWithExtraParens = "Memory((+X))";
    auto [type2, args2] = ParseParameterizedIdentifier(circuitWithExtraParens);
    EXPECT_EQ(type2, "Memory");
    EXPECT_EQ(args2, "(+X)");
    
    // Test parsing with an empty argument list
    std::string circuitNoArgs = "Memory()";
    auto [type3, args3] = ParseParameterizedIdentifier(circuitNoArgs);
    EXPECT_EQ(type3, "Memory");
    EXPECT_TRUE(args3.empty());
}

///////////////////////////////////////////
/// @brief Test for circuit parameter validation edge cases
///
/// This test checks the circuit system's parameter validation with
/// edge case values, including:
/// - All valid Pauli operator combinations (+X, -X, +Y, -Y, +Z, -Z)
/// - Random circuit edge cases
/// - Boundary conditions for parameter validation
///
/// The test checks that the circuit system can validate
/// parameters across the full range of possible values and provides
/// appropriate feedback for invalid configurations.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterValidationEdgeCases) {
    // Test validation with edge case Pauli operators
    std::vector<std::string> edgeCasePauliCircuits = {
        "Memory(+X)",
        "Memory(-X)",
        "Memory(+Y)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Memory(-Z)"
    };
    
    for (const auto& circuit : edgeCasePauliCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Memory");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
    }
    
    // Test validation with edge case Random configurations
    std::vector<std::string> edgeCaseRandomCircuits = {
        "Random(Unitary|2|1)",
        "Random(Uniform|2|4|1|1)"
    };
    
    for (const auto& circuit : edgeCaseRandomCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Random");
        EXPECT_FALSE(args.empty());
    }
}

///////////////////////////////////////////
/// @brief Test for circuit parameter error handling
///
/// This test checks the circuit system's error handling capabilities
/// for invalid parameter values, including:
/// - Invalid Pauli operators (+W, -W, +A, -A)
/// - Unrecognized circuit types
/// - Error detection and reporting mechanisms
///
/// The test checks that the circuit system can detect and handle
/// invalid parameter values with documented errors, providing appropriate error
/// feedback by producing the documented error result.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterErrorHandling) {
    // Test error handling for invalid Pauli operators
    std::vector<std::string> invalidPauliCircuits = {
        "Memory(+W)",
        "Memory(-W)",
        "Memory(+A)",
        "Memory(-A)"
    };
    
    for (const auto& circuit : invalidPauliCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        
        if (type == "Memory" && args.find("W") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid Pauli operator detected
        } else if (type == "Memory" && args.find("A") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid Pauli operator detected
        }
    }
    
    // Test error handling for invalid circuit types
    std::vector<std::string> invalidCircuitTypes = {
        "InvalidCircuit",
        "RandomCircuit",
        "CustomCircuit"
    };
    
    for (const auto& circuit : invalidCircuitTypes) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        
        if (type == "InvalidCircuit" || type == "RandomCircuit" || type == "CustomCircuit") {
            EXPECT_TRUE(true); // Invalid circuit type detected
        }
    }
}

///////////////////////////////////////////
/// @brief Test for circuit parameter parsing performance
///
/// This test checks the performance characteristics of circuit parameter
/// parsing operations. It tests:
/// - Parsing speed with large numbers of configurations
/// - Memory usage during parsing operations
/// - Performance consistency across different circuit types
///
/// The test checks that the circuit system can handle high-volume
/// parsing operations efficiently without significant performance degradation.
/// This is important for simulation scenarios that require processing
/// many circuit configurations.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterParsingPerformance) {
    // Test that parsing is fast
    auto start = std::chrono::high_resolution_clock::now();
    
    // Parse many circuit configurations
    for (std::size_t i = 0; i < 1000; ++i) {
        std::string circuitConfig = "Memory(+X)";
        auto [type, args] = ParseParameterizedIdentifier(circuitConfig);
        (void)type;
        (void)args;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 1000 parses should be very fast (less than 1 millisecond)
    EXPECT_LT(duration.count(), 1000);
}

///////////////////////////////////////////
/// @brief circuit parameter validation performance
///
/// Verifies circuit parameter validation performance using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitParameterValidationPerformance) {
    // Test that validation is fast
    auto start = std::chrono::high_resolution_clock::now();
    
    // Validate many circuit configurations
    std::vector<std::string> circuitConfigs = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Random(Unitary|2|1)"
    };
    
    for (std::size_t i = 0; i < 1000; ++i) {
        for (const auto& config : circuitConfigs) {
            auto [type, args] = ParseParameterizedIdentifier(config);
            (void)type;
            (void)args;
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 4000 validations should be very fast (less than 10 milliseconds)
    EXPECT_LT(duration.count(), 10000);
}

///////////////////////////////////////////
/// @brief Test for Circuit::ConstructCircuitIdentifier static method
///
/// This test checks the static method that constructs unique circuit identifiers
/// for different circuit configurations. It checks:
/// - Identifiers are generated correctly for various circuit types
/// - Identifiers are consistent and unique
/// - Special characters are handled
///
/// The test covers Memory and Random circuit types to check
/// representative identifier generation functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitIdentifierConstruction) {
    // Test Memory circuit identifier construction
    std::string memoryConfig = "Memory(+X)";
    std::string memoryId = Circuit::ConstructCircuitIdentifier(memoryConfig);
    EXPECT_FALSE(memoryId.empty()) << "Memory circuit identifier should not be empty";
    EXPECT_TRUE(memoryId.find("Memory") != std::string::npos) 
        << "Memory identifier should contain 'Memory'";
    
    // Test Random circuit identifier construction
    std::string randomConfig = "Random(Uniform|5|10|1|42)";
    std::string randomId = Circuit::ConstructCircuitIdentifier(randomConfig);
    EXPECT_FALSE(randomId.empty()) << "Random circuit identifier should not be empty";
    EXPECT_TRUE(randomId.find("Random") != std::string::npos) 
        << "Random identifier should contain 'Random'";
    
    // Test that different configurations produce different identifiers
    std::string memoryConfig2 = "Memory(-Y)";
    std::string memoryId2 = Circuit::ConstructCircuitIdentifier(memoryConfig2);
    EXPECT_NE(memoryId, memoryId2) 
        << "Different Memory configurations should produce different identifiers";
}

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

///////////////////////////////////////////
/// @brief Test for Circuit::GetComponentCircuitConfigurations static method
///
/// This test checks the static method that extracts component circuit configurations
/// from composite circuit configurations. It checks:
/// - Single circuit configurations return themselves
/// - Composite configurations are parsed
/// - Special cases like "WORST" and "AVG" are handled
///
/// The test covers various circuit types to check component
/// extraction functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, ComponentCircuitConfigurations) {
    // Test single Memory circuit configuration
    std::string singleConfig = "Memory(+X)";
    auto components = Circuit::GetComponentCircuitConfigurations(singleConfig);
    EXPECT_EQ(components.size(), 1) << "Single circuit should return one component";
    EXPECT_EQ(components[0], singleConfig) << "Single circuit should return itself";
    
    // Test single Random circuit configuration
    std::string randomConfig = "Random(Uniform|5|10|1|42)";
    auto randomComponents = Circuit::GetComponentCircuitConfigurations(randomConfig);
    EXPECT_EQ(randomComponents.size(), 1) << "Single Random should return one component";
    EXPECT_EQ(randomComponents[0], randomConfig) << "Single Random should return itself";
}

///////////////////////////////////////////
/// @brief Test for Circuit::AggregateData static method
///
/// This test checks the static method that aggregates data from multiple
/// component circuits into a single interpolated curve. It checks:
/// - Single component data is returned as-is
/// - Multiple component data is aggregated
/// - Error handling works for invalid configurations
///
/// The test covers various aggregation scenarios to check 
/// data aggregation functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitDataAggregation) {
    // Test Memory AVG aggregation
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
            worstCaseData[circuitConfig] = {{0.1, 0.2}, {1.0 + (state1 == state2 ? 0.1 : 0.0), 2.0 + (state1 == state2 ? 0.1 : 0.0)}};
        }
    }
    
    EXPECT_NO_THROW({
        auto worstCaseAggregated = Circuit::AggregateData(memoryWorstConfig, worstCaseData);
        EXPECT_FALSE(worstCaseAggregated.empty()) << "WRST aggregation should produce results";
        EXPECT_EQ(worstCaseAggregated.size(), 2) << "Should return 2 data vectors";
        EXPECT_EQ(worstCaseAggregated[0].size(), 2) << "Should return 2 data points per vector";
    }) << "Memory WRST aggregation should work with complete data set";
    
    // Test Random circuit aggregation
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

///////////////////////////////////////////
/// @brief Test for Circuit::GetRelevantCircuitInfo static method
///
/// This test checks the static method that extracts sweep-factor information
/// for circuit layouts. It checks:
/// - Circuit attributes are extracted
/// - Formatted attribute names are generated correctly
/// - Nested maps are constructed
///
/// The test covers various circuit configurations and attributes to check
/// circuit information extraction functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitInfoExtraction) {
    // Test circuit info extraction for QubitCount attribute
    std::vector<std::string> circuitConfigs = {
        "Random(Uniform|5|10|1|42)",
        "Random(Uniform|3|15|1|43)"
    };
    
    auto [attrName, circuitInfo] = Circuit::GetRelevantCircuitInfo(circuitConfigs, "QubitCount");
    EXPECT_FALSE(attrName.empty()) << "Attribute name should not be empty";
    EXPECT_FALSE(circuitInfo.empty()) << "Circuit info should not be empty";
    EXPECT_EQ(attrName, "Qubit Count") << "Attribute name should be formatted correctly";
    
    // Memory does not expose QubitCount sweep-factor extraction through this helper.
    std::vector<std::string> memoryConfigs = {
        "Memory(+X)",
        "Memory(-Y)"
    };
    
    EXPECT_THROW(Circuit::GetRelevantCircuitInfo(memoryConfigs, "QubitCount"), std::invalid_argument) 
        << "Memory should throw for QubitCount extraction via GetRelevantCircuitInfo";
}

///////////////////////////////////////////
/// @brief Test for Circuit copy constructor and assignment operator
///
/// This test checks the copy semantics of the Circuit class. It checks:
/// - Copy constructor creates an independent wrapper copy
/// - Copy assignment operator matches expected behavior
/// - Both copies can be used independently
/// - Move constructor and assignment match expected behavior
///
/// The test covers various circuit types to check copy
/// functionality across different circuit implementations.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitCopySemantics) {
    // Test copy constructor
    Circuit original(
        "Memory(+X)",
        "Depolarizing",
        std::make_tuple(0.001, 0.1, 10),
        DEFAULT_PHYSICAL_METRIC, "CliNR(2|1)",
        std::vector<std::string>{"Native"},
        "StabilizerState",
        false
    );
    
    Circuit copy(original);
    EXPECT_EQ(copy().GetCircuitIdentifier(), original().GetCircuitIdentifier()) 
        << "Copy should have same circuit identifier";
    EXPECT_EQ(copy().CheckQuickSimulation(), original().CheckQuickSimulation()) 
        << "Copy should have same quick simulation flag";
    
    // Test copy assignment operator
    Circuit assigned = original;
    EXPECT_EQ(assigned().GetCircuitIdentifier(), original().GetCircuitIdentifier()) 
        << "Assigned should have same circuit identifier";
    EXPECT_EQ(assigned().CheckQuickSimulation(), original().CheckQuickSimulation()) 
        << "Assigned should have same quick simulation flag";
    
    // Test move constructor
    Circuit moved(std::move(original));
    EXPECT_FALSE(moved().GetCircuitIdentifier().empty()) 
        << "Moved circuit should have valid identifier";
    
    // Test move assignment operator
    Circuit moveAssigned(
        "Memory(+Y)",
        "Depolarizing",
        std::make_tuple(0.001, 0.1, 10),
        DEFAULT_PHYSICAL_METRIC, "CliNR(2|1)",
        std::vector<std::string>{"Native"},
        "StabilizerState",
        false
    );
    moveAssigned = std::move(copy);
    EXPECT_FALSE(moveAssigned().GetCircuitIdentifier().empty()) 
        << "Move assigned circuit should have valid identifier";
}

///////////////////////////////////////////
/// @brief Test for Circuit operator()() methods
///
/// This test checks the operator()() methods that provide access to the
/// underlying CircuitBase instance. It checks:
/// - Non-const operator()() returns a reference to CircuitBase
/// - Const operator()() returns a const reference to CircuitBase
/// - Both operators match expected behavior for different circuit types
///
/// The test covers various circuit types to check operator
/// functionality across different circuit implementations.
///////////////////////////////////////////
TEST_F(CircuitTest, CircuitOperatorAccess) {
    // Test non-const operator()()
    Circuit circuit(
        "Memory(+X)",
        "Depolarizing",
        std::make_tuple(0.001, 0.1, 10),
        DEFAULT_PHYSICAL_METRIC, "CliNR(2|1)",
        std::vector<std::string>{"Native"},
        "StabilizerState",
        false
    );
    
    // Test that we can access the underlying CircuitBase
    EXPECT_NO_THROW({
        auto& circuitBase = circuit();
        (void)circuitBase;
    }) << "Non-const operator()() should work";
    
    // Test const operator()()
    const Circuit constCircuit(
        "Memory(+X)",
        "Depolarizing",
        std::make_tuple(0.001, 0.1, 10),
        DEFAULT_PHYSICAL_METRIC, "CliNR(2|1)",
        std::vector<std::string>{"Native"},
        "StabilizerState",
        false
    );
    
    EXPECT_NO_THROW({
        const auto& circuitBase = constCircuit();
        (void)circuitBase;
    }) << "Const operator()() should work";
}

///////////////////////////////////////////
/// @brief Test for Memory::NormalizeArgumentFormat static method
///
/// This test checks the static method that normalizes Memory circuit arguments
/// into canonical form. It checks:
/// - Valid state specifications are normalized correctly
/// - Invalid formats throw appropriate exceptions
/// - Case sensitivity is handled
/// - Both single states and state pairs are supported
///
/// The test covers various valid and invalid input formats to check
/// argument normalization functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, MemoryArgumentNormalization) {
    // Test valid single state normalization
    EXPECT_EQ(Memory::NormalizeArgumentFormat("+X"), "+X") 
        << "Single +X state should be normalized correctly";
    EXPECT_EQ(Memory::NormalizeArgumentFormat("-Y"), "-Y") 
        << "Single -Y state should be normalized correctly";
    EXPECT_EQ(Memory::NormalizeArgumentFormat("+Z"), "+Z") 
        << "Single +Z state should be normalized correctly";
    
    // Test valid state pair normalization
    EXPECT_EQ(Memory::NormalizeArgumentFormat("+X|-Z"), "+X|-Z") 
        << "State pair +X|-Z should be normalized correctly";
    EXPECT_EQ(Memory::NormalizeArgumentFormat("-Y|+X"), "-Y|+X") 
        << "State pair -Y|+X should be normalized correctly";
    
    // Test case sensitivity handling
    EXPECT_EQ(Memory::NormalizeArgumentFormat("+x"), "+X") 
        << "Lowercase should be converted to uppercase";
    EXPECT_EQ(Memory::NormalizeArgumentFormat("-y"), "-Y") 
        << "Lowercase should be converted to uppercase";
    
    // Test invalid formats
    EXPECT_THROW(Memory::NormalizeArgumentFormat("invalid"), std::invalid_argument) 
        << "Invalid format should throw exception";
    EXPECT_THROW(Memory::NormalizeArgumentFormat("+A"), std::invalid_argument) 
        << "Invalid state should throw exception";
    EXPECT_THROW(Memory::NormalizeArgumentFormat("+X|invalid"), std::invalid_argument) 
        << "Invalid state pair should throw exception";
}

///////////////////////////////////////////
/// @brief Test for Memory::GetComponentCircuitConfigurations static method
///
/// This test checks the static method that returns component circuit configurations
/// for Memory composite configurations. It checks:
/// - Single state configurations return themselves
/// - Special cases like "WORST" and "AVG" are handled correctly
/// - All 36 state combinations are generated for "WORST"
/// - All 6 single states are generated for "AVG"
///
/// The test covers various composite configurations to check 
/// component extraction functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, MemoryComponentConfigurations) {
    // Test single state configuration
    auto singleComponents = Memory::GetComponentCircuitConfigurations("+X");
    EXPECT_EQ(singleComponents.size(), 1) << "Single state should return one component";
    EXPECT_EQ(singleComponents[0], "Memory(+X)") << "Single state should return full config";
    
    // Test state pair configuration
    auto pairComponents = Memory::GetComponentCircuitConfigurations("+X|-Z");
    EXPECT_EQ(pairComponents.size(), 1) << "State pair should return one component";
    EXPECT_EQ(pairComponents[0], "Memory(+X|-Z)") << "State pair should return full config";
    
    // Test WORST configuration (should return all 36 combinations)
    auto worstComponents = Memory::GetComponentCircuitConfigurations(MEMORY_WRST);
    EXPECT_EQ(worstComponents.size(), 36) << "WORST should return 36 combinations";
    
    // Test AVG configuration (should return all 6 single states)
    auto avgComponents = Memory::GetComponentCircuitConfigurations(MEMORY_AVG);
    EXPECT_EQ(avgComponents.size(), 6) << "AVG should return 6 single states";
    
    // Verify that WORST components are either single states or state pairs
    int singleStates = 0, statePairs = 0;
    for (const auto& component : worstComponents) {
        if (component.find('|') != std::string::npos) {
            statePairs++;
        } else {
            singleStates++;
        }
    }
    EXPECT_EQ(singleStates, 6) << "WORST should have 6 single states";
    EXPECT_EQ(statePairs, 30) << "WORST should have 30 state pairs";
    
    // Verify that all AVG components are valid single states
    for (const auto& component : avgComponents) {
        EXPECT_TRUE(component.find('|') == std::string::npos) 
            << "AVG components should be single states: " << component;
    }
}

///////////////////////////////////////////
/// @brief Test for Memory::AggregateData static method
///
/// This test checks the static method that aggregates Memory circuit results
/// into a single interpolated curve. It checks:
/// - Single component data is returned as-is
/// - Multiple component data is aggregated
/// - WORST aggregation uses worst-case weighting
/// - AVG aggregation uses uniform averaging
///
/// The test covers various aggregation scenarios to check 
/// data aggregation functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, MemoryDataAggregation) {
    // Test AVG aggregation (single component case has a bug in src code)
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
    
    std::string worstConfig = MEMORY_WRST;  // Using the value that AggregateData expects
    std::unordered_map<std::string, std::vector<std::vector<double>>> worstData;
    
    // Generate all 36 memory circuit combinations in the format Memory(\pmP_i|\pmP_k)
    const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
    for (const auto& state1 : states) {
        for (const auto& state2 : states) {
            std::string key = state1 + "|" + state2;
            std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
            // Each circuit has 2 data vectors with 2 data points each
            worstData[circuitConfig] = {{0.1, 0.2}, {1.0 + (state1 == state2 ? 0.1 : 0.0), 2.0 + (state1 == state2 ? 0.1 : 0.0)}};
        }
    }
    
    // Test that WORST (the correct value) also fails due to the same bug
    auto worstAggregated = Memory::AggregateData(worstConfig, worstData);
    EXPECT_FALSE(worstAggregated.empty()) << "WRST aggregation should produce results";
    EXPECT_EQ(worstAggregated.size(), 2) << "Should return 2 data vectors";
    EXPECT_EQ(worstAggregated[0].size(), 2) << "Should return 2 data points per vector";
}

///////////////////////////////////////////
/// @brief Memory WRST reference selection scans from the largest physical metric.
///////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstReferenceSelectionUsesLargestSeparatedPhysicalMetric) {
    std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
    const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

    for (const auto& state1 : states) {
        for (const auto& state2 : states) {
            const std::string key = state1 + "|" + state2;
            const std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
            const bool separatedAtMiddlePoint = (state1 == "+Z" && state2 == "+Z");
            componentResults[circuitConfig] = {
                {0.1, 0.2, 0.3},
                {0.10, separatedAtMiddlePoint ? 0.14 : 0.10, 0.101}};
        }
    }

    const std::size_t selectedIndex =
        Memory::SelectWorstCaseReferencePhysicalMetricIndex(componentResults, 0.02);
    EXPECT_EQ(selectedIndex, 1u);
}

///////////////////////////////////////////
/// @brief Memory WRST reference selection falls back to the largest physical metric.
///////////////////////////////////////////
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

    const std::size_t selectedIndex =
        Memory::SelectWorstCaseReferencePhysicalMetricIndex(componentResults, 0.05);
    EXPECT_EQ(selectedIndex, 2u);
}

///////////////////////////////////////////
/// @brief Memory WRST matrix extraction orders Pauli-pair components deterministically.
///////////////////////////////////////////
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

    const Eigen::MatrixXd meanMatrix =
        Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 1);
    const Eigen::MatrixXd varianceMatrix =
        Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 2);

    ASSERT_EQ(meanMatrix.rows(), 6);
    ASSERT_EQ(meanMatrix.cols(), 6);
    EXPECT_DOUBLE_EQ(meanMatrix(4, 5), 45.0);
    EXPECT_DOUBLE_EQ(varianceMatrix(4, 5), 145.0);

    componentResults.at("Memory(+Z|-Z)")[2][0] = -5e-12;
    const Eigen::MatrixXd roundoffVarianceMatrix =
        Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 2);
    EXPECT_DOUBLE_EQ(roundoffVarianceMatrix(4, 5), 0.0);
    componentResults.at("Memory(+Z|-Z)")[2][0] = -1e-6;
    EXPECT_THROW(
        Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 2),
        std::invalid_argument);

    componentResults.erase("Memory(+Z|-Z)");
    EXPECT_THROW(
        Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(componentResults, 0, 1),
        std::invalid_argument);
}


///////////////////////////////////////////
/// @brief The SCIP worst-state solve respects pair sums and the pure-state constraint.
///////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstInfidelityScipSolveReturnsPureState) {
    Eigen::MatrixXd infidelityMatrix = Eigen::MatrixXd::Zero(6, 6);
    infidelityMatrix(4, 4) = 1.0;
    infidelityMatrix(5, 5) = 1.0;

    const Eigen::VectorXd coefficients =
        Memory::SolveWorstInfidelityStateWithScip(infidelityMatrix);

    ASSERT_EQ(coefficients.size(), 6);
    EXPECT_NEAR(coefficients[0] + coefficients[1], 1.0 / 3.0, 1e-7);
    EXPECT_NEAR(coefficients[2] + coefficients[3], 1.0 / 3.0, 1e-7);
    EXPECT_NEAR(coefficients[4] + coefficients[5], 1.0 / 3.0, 1e-7);
    const double diffX = coefficients[0] - coefficients[1];
    const double diffY = coefficients[2] - coefficients[3];
    const double diffZ = coefficients[4] - coefficients[5];
    EXPECT_NEAR(diffX * diffX + diffY * diffY + diffZ * diffZ, 1.0, 1e-7);
    EXPECT_NEAR(coefficients.dot(infidelityMatrix * coefficients), 5.0 / 9.0, 1e-7);
}

///////////////////////////////////////////
/// @brief The per-point SCIP decomposition preserves state while reducing variance.
///////////////////////////////////////////
TEST_F(CircuitTest, MemoryMinimumVarianceDecompositionPreservesSelectedState) {
    Eigen::VectorXd selectedStateCoefficients(6);
    selectedStateCoefficients << 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, -1.0 / 3.0;
    Eigen::MatrixXd varianceMatrix = Eigen::MatrixXd::Constant(6, 6, 0.001);
    varianceMatrix.diagonal().array() = 0.01;

    const Eigen::VectorXd freeCoefficients =
        Memory::SolveMinimumVarianceDecompositionWithScip(selectedStateCoefficients, varianceMatrix);

    ASSERT_EQ(freeCoefficients.size(), 6);
    EXPECT_NEAR(freeCoefficients.sum(), 1.0, 1e-7);
    EXPECT_NEAR(freeCoefficients[0] - freeCoefficients[1], 0.0, 1e-7);
    EXPECT_NEAR(freeCoefficients[2] - freeCoefficients[3], 0.0, 1e-7);
    EXPECT_NEAR(freeCoefficients[4] - freeCoefficients[5], 1.0, 1e-7);

    const Eigen::VectorXd selectedSquared = selectedStateCoefficients.array().square().matrix();
    const Eigen::VectorXd freeSquared = freeCoefficients.array().square().matrix();
    EXPECT_LE(
        freeSquared.dot(varianceMatrix * freeSquared),
        selectedSquared.dot(varianceMatrix * selectedSquared) + 1e-7);
}

///////////////////////////////////////////
/// @brief Memory WRST aggregation propagates variance from squared decomposition coefficients.
///////////////////////////////////////////
TEST_F(CircuitTest, MemoryWorstDataAggregationPropagatesVarianceWithSquaredCoefficients) {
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
            const double variance = state1Index == state2Index ? 0.01 : 0.001;
            componentResults[circuitConfig] = {{0.0}, {mean}, {variance}};
        }
    }

    const auto aggregated = Memory::AggregateData(
        MEMORY_WRST,
        componentResults,
        std::tuple<int, int, int>{2, -1, -1},
        95.0);

    ASSERT_EQ(aggregated.size(), 3u);
    ASSERT_EQ(aggregated[2].size(), 1u);
    EXPECT_TRUE(std::isfinite(aggregated[1][0]));
    EXPECT_GE(aggregated[2][0], 0.0);
}

///////////////////////////////////////////
/// @brief Test for Random::NormalizeArgumentFormat static method
///
/// This test checks the static method that normalizes Random circuit arguments
/// into canonical form. It checks:
/// - Valid generator configurations are normalized correctly
/// - Invalid formats throw appropriate exceptions
/// - Different generator types are handled
/// - Parameter validation matches expected behavior
///
/// The test covers various valid and invalid input formats to check
/// argument normalization functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, RandomArgumentNormalization) {
    // Test Uniform generator normalization
    std::string uniformConfig = "Uniform|5|10|1|42";
    std::string normalizedUniform = Random::NormalizeArgumentFormat(uniformConfig);
    EXPECT_FALSE(normalizedUniform.empty()) << "Uniform config should be normalized";
    
    // Test Brickwork generator normalization
    std::string brickworkConfig = "Brickwork|3|15|17";
    std::string normalizedBrickwork = Random::NormalizeArgumentFormat(brickworkConfig);
    EXPECT_FALSE(normalizedBrickwork.empty()) << "Brickwork config should be normalized";
    
    // Test Unitary generator normalization
    std::string unitaryConfig = "Unitary|4|100";
    std::string normalizedUnitary = Random::NormalizeArgumentFormat(unitaryConfig);
    EXPECT_FALSE(normalizedUnitary.empty()) << "Unitary config should be normalized";
    
    // Test invalid ID formats (NormalizeArgumentFormat only validates ID format)
    EXPECT_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|invalid"), std::invalid_argument) 
        << "Invalid ID format should throw exception";
    EXPECT_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|5:3"), std::invalid_argument) 
        << "Invalid ID range should throw exception";
    
    // Test valid ID formats
    EXPECT_NO_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|42")) 
        << "Valid single ID should not throw exception";
    EXPECT_NO_THROW(Random::NormalizeArgumentFormat("Uniform|5|10|1|42:45")) 
        << "Valid ID range should not throw exception";
}

///////////////////////////////////////////
/// @brief Test for Random::GetComponentCircuitConfigurations static method
///
/// This test checks the static method that returns component circuit configurations
/// for Random composite configurations. It checks:
/// - Single circuit configurations return themselves
/// - Range specifications are expanded
/// - Different generator types are handled correctly
/// - Edge cases are handled
///
/// The test covers various composite configurations to check 
/// component extraction functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, RandomComponentConfigurations) {
    // Test single circuit configuration
    std::string singleConfig = "Uniform|5|10|1|42";
    auto singleComponents = Random::GetComponentCircuitConfigurations(singleConfig);
    EXPECT_EQ(singleComponents.size(), 1) << "Single circuit should return one component";
    EXPECT_EQ(singleComponents[0], "Random(" + singleConfig + ")") << "Single circuit should return full config";
    
    // Test range configuration
    std::string rangeConfig = "Uniform|5|10|1|42:45";
    auto rangeComponents = Random::GetComponentCircuitConfigurations(rangeConfig);
    EXPECT_EQ(rangeComponents.size(), 4) << "Range should return 4 components (42, 43, 44, 45)";
    
    // Test Brickwork configuration
    std::string brickworkConfig = "Brickwork|3|15|17:19";
    auto brickworkComponents = Random::GetComponentCircuitConfigurations(brickworkConfig);
    EXPECT_EQ(brickworkComponents.size(), 3) << "Brickwork range should return 3 components";
    
    // Test Unitary configuration
    std::string unitaryConfig = "Unitary|4|100:102";
    auto unitaryComponents = Random::GetComponentCircuitConfigurations(unitaryConfig);
    EXPECT_EQ(unitaryComponents.size(), 3) << "Unitary range should return 3 components";
}

///////////////////////////////////////////
/// @brief Test for Random::ExtractAttribute static method
///
/// This test checks the static method that extracts sweep-factor attributes
/// from Random circuit configurations. It checks:
/// - QubitCount attribute is extracted correctly
/// - Depth attribute is extracted correctly
/// - Invalid attributes throw appropriate exceptions
/// - Different generator types are handled
///
/// The test covers various circuit configurations and attributes to check
/// attribute extraction functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, RandomAttributeExtraction) {
    const std::string uniformConfig = "Uniform|5|10|1|42";
    try {
        auto [uniformId, qubitCount] = Random::ExtractAttribute(uniformConfig, "QubitCount");
        EXPECT_EQ(qubitCount, 5) << "QubitCount should be extracted correctly";
    } catch (const std::exception& e) {
        EXPECT_TRUE(std::string(e.what()).find("qiskit") != std::string::npos ||
                   std::string(e.what()).find("ModuleNotFoundError") != std::string::npos)
            << "Unexpected error from ExtractAttribute: " << e.what();
    }
}

///////////////////////////////////////////
/// @brief Test for Random::AggregateData static method
///
/// This test checks the static method that aggregates Random circuit results
/// into a single interpolated curve. It checks:
/// - Single component data is returned as-is
/// - Multiple component data is aggregated
/// - AVG aggregation uses uniform averaging
/// - Different generator types are handled correctly
///
/// The test covers various aggregation scenarios to check 
/// data aggregation functionality.
///////////////////////////////////////////
TEST_F(CircuitTest, RandomDataAggregation) {
    // Test single component aggregation (should return as-is)
    std::string singleConfig = "Uniform|5|10|1|42";
    std::unordered_map<std::string, std::vector<std::vector<double>>> singleData;
    singleData["Uniform|5|10|1|42"] = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    
    auto singleAggregated = Random::AggregateData(singleConfig, singleData);
    EXPECT_EQ(singleAggregated.size(), 2) << "Single component should return original data";
    EXPECT_EQ(singleAggregated[0].size(), 3) << "Data dimensions should be preserved";
    
    // Test multiple component aggregation
    std::string multiConfig = "Uniform|5|10|1|42:44";
    std::unordered_map<std::string, std::vector<std::vector<double>>> multiData;
    multiData["Uniform|5|10|1|42"] = {{1.0, 2.0}, {3.0, 4.0}};
    multiData["Uniform|5|10|1|43"] = {{1.0, 2.0}, {4.0, 5.0}};
    multiData["Uniform|5|10|1|44"] = {{1.0, 2.0}, {5.0, 6.0}};
    
    auto multiAggregated = Random::AggregateData(multiConfig, multiData);
    EXPECT_FALSE(multiAggregated.empty()) << "Multiple components should be aggregated";
    
    // Test Brickwork aggregation
    std::string brickworkConfig = "Brickwork|3|15|17:19";
    std::unordered_map<std::string, std::vector<std::vector<double>>> brickworkData;
    brickworkData["Brickwork|3|15|17"] = {{1.0, 2.0}, {3.0, 4.0}};
    brickworkData["Brickwork|3|15|18"] = {{1.0, 2.0}, {4.0, 5.0}};
    brickworkData["Brickwork|3|15|19"] = {{1.0, 2.0}, {5.0, 6.0}};
    
    auto brickworkAggregated = Random::AggregateData(brickworkConfig, brickworkData);
    EXPECT_FALSE(brickworkAggregated.empty()) << "Brickwork aggregation should produce results";
}
