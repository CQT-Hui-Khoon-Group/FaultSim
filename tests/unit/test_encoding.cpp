////////////////////////////////////////////////////////////
/// @file test_encoding.cpp
/// @brief Encoding construction, ideal-observable agreement, and identifier-parser tests.
///
/// Identifier-parser cases inspect strings independently of encoding construction;
/// they do not establish that the supplied argument syntax is a valid encoding.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/CircuitBase.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <array>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Create and remove a temporary directory around each encoding test.
////////////////////////////////////////////////////////////
class EncodingTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Create temporary test directory
      testDir = std::filesystem::temp_directory_path() / "FaultSimEncodingTest";
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Remove the fixture's temporary directory.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up test directory
      std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief Minimal circuit subclass exposing ideal-observable calculations to tests.
////////////////////////////////////////////////////////////
class IdealExpectationProbeCircuit : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherit circuit construction for the ideal-expectation probe.
    ///
    /// @copydetails CircuitBase::CircuitBase
    ////////////////////////////////////////////////////////////
    using CircuitBase::CircuitBase;

    ////////////////////////////////////////////////////////////
    /// @brief Supply the unused clone override for this ideal-expectation probe.
    ///
    /// @return Null; this fixture does not clone the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override {
      return nullptr;
    }
};

////////////////////////////////////////////////////////////
/// @brief Test for basic encoding scheme construction
///
/// Constructs a `CliNR` instance via the public `Encoding` API with explicit
/// subcircuit count and stabilizer-set index.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, EncodingConstruction) {
  // Test that we can create an Encoding object with required parameters
  EXPECT_NO_THROW({
    Encoding encoding("CliNR(2|1)");
    // Basic construction should work
  });
}

////////////////////////////////////////////////////////////
/// @brief Concrete encodings explicitly register decoder support and distance preservation.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, DecoderCapabilitiesRequireExplicitRegistration) {
  const std::array<std::tuple<const char*, bool, bool, bool, bool>, 7> cases{{
      // Encoding, Native support, MWPM support, Native distance, MWPM distance.
      {"None", true, false, false, false},
      {"CliNR(2|1)", true, false, false, false},
      {"FourTwoTwoCode(1)", true, false, false, false},
      {"SteaneCode(1|3)", true, true, true, true},
      {"RepetitionCode(X|3)", true, true, true, true},
      {"RepetitionCode(Z|3)", true, true, true, true},
      {"RotatedSurfaceCode(3)", false, true, false, true}}};
  for (const auto& [scheme, native, mwpm, nativeDistance, mwpmDistance] : cases) {
    SCOPED_TRACE(scheme);
    Encoding encoding(scheme);
    std::unordered_set<std::string> expected;
    if (native) expected.insert(NATIVE_DECODER_IDENTIFIER);
    if (mwpm) expected.insert("MWPM");
    EXPECT_EQ(encoding().GetSupportedDecoderIdentifiers(), expected);
    EXPECT_EQ(&encoding().GetSupportedDecoderIdentifiers(), &encoding().GetSupportedDecoderIdentifiers());
    if (native) {
      // The return value indicates whether an algorithmic decoder was initialized; support is checked separately.
      EXPECT_FALSE(encoding().CheckDecoderSupport({NATIVE_DECODER_IDENTIFIER}));
    } else {
      EXPECT_THROW(encoding().CheckDecoderSupport({NATIVE_DECODER_IDENTIFIER}), std::invalid_argument);
    }
    if (mwpm) {
      EXPECT_TRUE(encoding().CheckDecoderSupport({"MWPM"}));
    } else {
      EXPECT_THROW(encoding().CheckDecoderSupport({"MWPM"}), std::invalid_argument);
    }
    for (const std::vector<std::string>& decoders :
         {std::vector<std::string>{NATIVE_DECODER_IDENTIFIER, "MWPM"}, {"MWPM", NATIVE_DECODER_IDENTIFIER}}) {
      if (native && mwpm) {
        EXPECT_TRUE(encoding().CheckDecoderSupport(decoders));
      } else {
        EXPECT_THROW(encoding().CheckDecoderSupport(decoders), std::invalid_argument);
      }
    }
    EXPECT_EQ(encoding().DecoderPreservesCodeDistance(NATIVE_DECODER_IDENTIFIER), nativeDistance);
    EXPECT_EQ(encoding().DecoderPreservesCodeDistance("MWPM"), mwpmDistance);
    EXPECT_THROW(encoding().CheckDecoderSupport({"UnknownDecoder"}), std::invalid_argument);
    EXPECT_FALSE(encoding().DecoderPreservesCodeDistance("UnknownDecoder"));
  }
}

////////////////////////////////////////////////////////////
/// @brief Filtering retains aliases and ordering, stays silent by default, and reports removed names on request.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, DecoderFilteringPreservesSelectionsAndControlsWarnings) {
  Encoding surface("RotatedSurfaceCode(3)");
  Encoding none("None");
  Encoding steane("SteaneCode(1|3)");
  const std::vector<std::string> requested{"Native", "MWPM", "Unknown", "Native"};
  testing::internal::CaptureStderr();
  EXPECT_EQ(Encoding::FilterSupportedDecoders(surface(), requested), (std::vector<std::string>{"MWPM"}));
  EXPECT_EQ(Encoding::FilterSupportedDecoders(surface(), requested, false), (std::vector<std::string>{"MWPM"}));
  EXPECT_EQ(Encoding::FilterSupportedDecoders(none(), {"none", "nAtIvE", "MWPM", "none"}),
            (std::vector<std::string>{"none", "nAtIvE", "none"}));
  EXPECT_EQ(Encoding::FilterSupportedDecoders(steane(), {"MWPM", "Native", "MWPM"}, true),
            (std::vector<std::string>{"MWPM", "Native", "MWPM"}));
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {}).empty());
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {"Native"}).empty());
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");

  testing::internal::CaptureStderr();
  EXPECT_EQ(Encoding::FilterSupportedDecoders(surface(), requested, true), (std::vector<std::string>{"MWPM"}));
  EXPECT_EQ(testing::internal::GetCapturedStderr(),
            "WARNING: RotatedSurfaceCode(3) does not support: Native, Unknown\nContinuing with: MWPM\n\n");
  testing::internal::CaptureStderr();
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {"Native"}, true).empty());
  EXPECT_EQ(testing::internal::GetCapturedStderr(),
            "WARNING: RotatedSurfaceCode(3) does not support: Native\n"
            "No supported decoders remain; skipping this configuration.\n\n");
  testing::internal::CaptureStderr();
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {}, true).empty());
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "No supported decoders remain; skipping this configuration.\n\n");
  EXPECT_THROW(surface().CheckDecoderSupport({NATIVE_DECODER_IDENTIFIER}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Every MWPM mode survives family filtering with its spelling, order, and duplicates preserved.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, DecoderFilteringRetainsAllMWPMModes) {
  const std::vector<std::string> modes = {
      "MWPM(UniformPauli)", "MWPM(Adaptive)", "MWPM(UniformGeneral)", "MWPM", "MWPM(UniformPauli)"};
  for (const auto& name :
       {"RepetitionCode(X|3)",
        "RepetitionCode(Z|5)",
        "SteaneCode(1|1)",
        "RotatedSurfaceCode(3)",
        "RotatedSurfaceCode(5)",
        "RotatedSurfaceCode(7)"}) {
    SCOPED_TRACE(name);
    Encoding encoding(name);
    testing::internal::CaptureStderr();
    EXPECT_EQ(Encoding::FilterSupportedDecoders(encoding(), modes, true), modes);
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
    for (const auto& mode : modes) {
      EXPECT_EQ(Encoding::FilterSupportedDecoders(encoding(), {mode}), std::vector<std::string>{mode});
      EXPECT_TRUE(encoding().CheckDecoderSupport({mode}));
    }
  }
  for (const auto& name : {"None", "CliNR(1|1)", "FourTwoTwoCode(1)"}) {
    SCOPED_TRACE(name);
    Encoding encoding(name);
    EXPECT_TRUE(Encoding::FilterSupportedDecoders(encoding(), modes).empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief Initialize direct encoding for a one-qubit identity circuit.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, NoneEncodingInitializes) {
  // Construct a trivial 1-qubit identity circuit layout
  CircuitLayout trivialLayout = {{{{"I", {{0}}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TrivialCircuit", trivialLayout}};

  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, "TrivialCircuit"}}}};

  // Build None encoding via top-level Encoding API
  std::tuple<double, double, std::size_t> noiseRange = {0.0, 0.0, 1};
  Encoding encoding("None");
  Noise noise("Depolarizing", noiseRange);
  EXPECT_NO_THROW({ encoding().Initialize(circuitLayouts, initObs, noise, false, false); });
}

////////////////////////////////////////////////////////////
/// @brief Verify none encoding initialize rejects empty init obs map.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, NoneEncodingInitializeRejectsEmptyInitObsMap) {
  CircuitLayout trivialLayout = {{{"I", {{0}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TrivialCircuit", trivialLayout}};
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;

  std::tuple<double, double, std::size_t> noiseRange = {0.0, 0.0, 1};
  Encoding encoding("None");
  Noise noise("Depolarizing", noiseRange);
  EXPECT_THROW(encoding().Initialize(circuitLayouts, initObs, noise, false, false), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verify same logical circuit has same ideal random Pauli projector across encodings.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, SameLogicalCircuitHasSameIdealRandomPauliProjectorAcrossEncodings) {
  const std::string circuitId = "SeededCliffordProjector";
  const CircuitLayout seededClifford = {
      {{"H", {{0}, {1}}}}, {{"CNOT", {{0}, {1}}}}, {{"H", {{1}}}}, {{"CNOT", {{1}, {0}}}}};

  std::mt19937 rng(1729);
  const std::array<char, 3> pauliLetters = {'X', 'Y', 'Z'};
  PauliOperator projector{(rng() % 2U) != 0U, {}};
  projector.second[{0}] = pauliLetters[rng() % pauliLetters.size()];
  projector.second[{1}] = pauliLetters[rng() % pauliLetters.size()];

  const PauliEigenstate initialization = {{{0}, {'Z', true}}, {{1}, {'Z', true}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, seededClifford}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {initialization, {{projector, circuitId}}}};

  const std::vector<std::string> encodings = {"None", "CliNR(100|1)", "SteaneCode(1|1)", "RotatedSurfaceCode(3)"};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-4, 2};

  std::optional<double> referenceExpectation;
  for (const std::string& encodingName : encodings) {
    IdealExpectationProbeCircuit probe(
        circuitId,
        "Depolarizing[CodeCapacity]",
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        encodingName,
        {},  // Ideal-expectation probe; no recovery is performed.
        "StabilizerState",
        true);
    probe.Setup(circuitLayouts, initObs, false, false, "StabilizerState");
    const auto& idealExpectations = probe.GetIdealCircuitObservableExpectation();
    ASSERT_TRUE(idealExpectations.contains(circuitId)) << encodingName;
    const double expectation = idealExpectations.at(circuitId);

    if (!referenceExpectation.has_value()) {
      referenceExpectation = expectation;
    }
    EXPECT_NEAR(expectation, referenceExpectation.value(), 1e-9)
        << "Ideal projector expectation drifted for " << encodingName;
  }
}

////////////////////////////////////////////////////////////
/// @brief Test for encoding parameter parsing and validation
///
/// This test checks the parameter parsing functionality for different
/// encoding schemes. It tests the ParseParameterizedIdentifier function
/// with various encoding configurations including:
/// - RotatedSurfaceCode with parameters
/// - SteaneCode without parameters
/// - None encoding scheme
///
/// The test checks that the parameter parsing correctly extracts encoding
/// types and arguments for encoding scheme
/// initialization and configuration.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterParsing) {
  // Test RotatedSurfaceCode parameter parsing
  std::string encodingConfig = "RotatedSurfaceCode(3)";
  auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingConfig);
  EXPECT_EQ(encodingType, "RotatedSurfaceCode");
  EXPECT_EQ(encodingArgs, "3");

  // Test SteaneCode parameter parsing
  std::string steaneConfig = "SteaneCode";
  auto [steaneType, steaneArgs] = ParseParameterizedIdentifier(steaneConfig);
  EXPECT_EQ(steaneType, "SteaneCode");
  EXPECT_TRUE(steaneArgs.empty());

  // Test None parameter parsing
  std::string noneConfig = "None";
  auto [noneType, noneArgs] = ParseParameterizedIdentifier(noneConfig);
  EXPECT_EQ(noneType, "None");
  EXPECT_TRUE(noneArgs.empty());
}

////////////////////////////////////////////////////////////
/// @brief Parse encoding names and argument strings, including surface-code distances 3, 5, and 7.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, GenericParserRecognizesEncodingNamesAndDistanceArguments) {
  // Test valid RotatedSurfaceCode configurations
  std::vector<std::string> validRotatedSurfaceCodeConfigs = {
      "RotatedSurfaceCode(3)", "RotatedSurfaceCode(5)", "RotatedSurfaceCode(7)"};

  for (const auto& encoding : validRotatedSurfaceCodeConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(encoding);
    EXPECT_EQ(type, "RotatedSurfaceCode");
    EXPECT_FALSE(args.empty());
  }

  // Test valid SteaneCode configurations
  std::vector<std::string> validSteaneCodeConfigs = {"SteaneCode"};

  for (const auto& encoding : validSteaneCodeConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(encoding);
    EXPECT_EQ(type, "SteaneCode");
    EXPECT_TRUE(args.empty());
  }

  // Test valid None configurations
  std::vector<std::string> validNoneConfigs = {"None"};

  for (const auto& encoding : validNoneConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(encoding);
    EXPECT_EQ(type, "None");
    EXPECT_TRUE(args.empty() || args == "default");
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify that generic parsing preserves argument text without interpreting its fields.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterExtraction) {
  // Test RotatedSurfaceCode parameter extraction
  std::string rotatedSurfaceCodeConfig = "RotatedSurfaceCode(qubits=5,depth=10)";
  auto [type, args] = ParseParameterizedIdentifier(rotatedSurfaceCodeConfig);

  EXPECT_EQ(type, "RotatedSurfaceCode");
  EXPECT_EQ(args, "qubits=5,depth=10");

  // Test SteaneCode parameter extraction
  std::string steaneCodeConfig = "SteaneCode";
  auto [steaneType, steaneArgs] = ParseParameterizedIdentifier(steaneCodeConfig);

  EXPECT_EQ(steaneType, "SteaneCode");
  EXPECT_TRUE(steaneArgs.empty());

  // Test None parameter extraction
  std::string noneConfig = "None";
  auto [noneType, noneArgs] = ParseParameterizedIdentifier(noneConfig);

  EXPECT_EQ(noneType, "None");
  EXPECT_TRUE(noneArgs.empty());
}

////////////////////////////////////////////////////////////
/// @brief Check parsed argument substrings and empty/default argument text.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, GenericParserPreservesNamedAndDefaultArgumentText) {
  // Test RotatedSurfaceCode parameter validation
  std::vector<std::string> rotatedSurfaceCodeConfigs = {
      "RotatedSurfaceCode(qubits=5,depth=10)",
      "RotatedSurfaceCode(qubits=3,depth=5)",
      "RotatedSurfaceCode(qubits=7,depth=15)"};

  for (const auto& config : rotatedSurfaceCodeConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(config);
    EXPECT_EQ(type, "RotatedSurfaceCode");
    EXPECT_FALSE(args.empty());
    EXPECT_TRUE(args.find("qubits=") != std::string::npos);
    EXPECT_TRUE(args.find("depth=") != std::string::npos);
  }

  // Test SteaneCode parameter validation
  std::vector<std::string> steaneCodeConfigs = {"SteaneCode", "SteaneCode(default)"};

  for (const auto& config : steaneCodeConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(config);
    EXPECT_EQ(type, "SteaneCode");
    EXPECT_TRUE(args.empty() || args == "default");
  }

  // Test None parameter validation
  std::vector<std::string> noneConfigs = {"None", "None(default)"};

  for (const auto& config : noneConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(config);
    EXPECT_EQ(type, "None");
    EXPECT_TRUE(args.empty() || args == "default");
  }
}

////////////////////////////////////////////////////////////
/// @brief Check that generic parsing preserves small and large numeric argument strings.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, GenericParserPreservesNumericArgumentText) {
  // Test edge case RotatedSurfaceCode configurations
  std::vector<std::string> edgeCaseRotatedSurfaceCodeConfigs = {
      "RotatedSurfaceCode(qubits=1,depth=1)",
      "RotatedSurfaceCode(qubits=100,depth=1000)",
      "RotatedSurfaceCode(qubits=5,depth=10)"};

  for (const auto& encoding : edgeCaseRotatedSurfaceCodeConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(encoding);
    EXPECT_EQ(type, "RotatedSurfaceCode");
    EXPECT_FALSE(args.empty());
    EXPECT_TRUE(args.find("qubits=") != std::string::npos);
    EXPECT_TRUE(args.find("depth=") != std::string::npos);
  }

  // Test edge case SteaneCode configurations
  std::vector<std::string> edgeCaseSteaneCodeConfigs = {"SteaneCode", "SteaneCode(default)"};

  for (const auto& encoding : edgeCaseSteaneCodeConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(encoding);
    EXPECT_EQ(type, "SteaneCode");
    EXPECT_TRUE(args.empty() || args == "default");
  }

  // Test edge case None configurations
  std::vector<std::string> edgeCaseNoneConfigs = {"None", "None(default)"};

  for (const auto& encoding : edgeCaseNoneConfigs) {
    auto [type, args] = ParseParameterizedIdentifier(encoding);
    EXPECT_EQ(type, "None");
    EXPECT_TRUE(args.empty() || args == "default");
  }
}

////////////////////////////////////////////////////////////
/// @brief Test for encoding parameter parsing edge cases
///
/// This test checks the encoding system's ability to handle edge cases
/// in parameter parsing, including:
/// - Extra whitespace in configuration strings
/// - Extra parentheses in parameter specifications
/// - Empty argument lists
/// - Malformed but parseable configurations
///
/// The test checks that the encoding system is tolerant of common formatting
/// variations and can report edge cases without failing.
/// This is important for user-friendly configuration handling.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterParsingEdgeCases) {
  // Test parsing with extra whitespace
  std::string encodingWithWhitespace = " RotatedSurfaceCode(qubits=5,depth=10) ";
  auto [type, args] = ParseParameterizedIdentifier(encodingWithWhitespace);
  EXPECT_EQ(type, "RotatedSurfaceCode");
  EXPECT_EQ(args, "qubits=5,depth=10");

  // Test parsing with extra parentheses
  std::string encodingWithExtraParens = "RotatedSurfaceCode((qubits=5,depth=10))";
  auto [type2, args2] = ParseParameterizedIdentifier(encodingWithExtraParens);
  EXPECT_EQ(type2, "RotatedSurfaceCode");
  EXPECT_EQ(args2, "(qubits=5,depth=10)");

  // Test parsing with no arguments
  std::string encodingNoArgs = "SteaneCode()";
  auto [type3, args3] = ParseParameterizedIdentifier(encodingNoArgs);
  EXPECT_EQ(type3, "SteaneCode");
  EXPECT_TRUE(args3.empty());
}
