////////////////////////////////////////////////////////////
/// @file test_encoding.cpp
/// @brief Encoding construction, decoder filtering, and ideal-observable agreement tests.
///
/// Checks that each encoding registers the decoders it accepts, that decoder filtering keeps the requested names and
/// order (including every minimum-weight perfect matching (MWPM) mode) and reports removed names only under verbose
/// logging, that the None encoding initializes, and that one logical circuit gives the same ideal Pauli expectation
/// under every encoding.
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
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for ideal expectations compared across encodings.
////////////////////////////////////////////////////////////
constexpr double EXPECTATION_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Groups the encoding tests; holds no state.
////////////////////////////////////////////////////////////
class EncodingTest : public ::testing::Test {};

////////////////////////////////////////////////////////////
/// @class IdealExpectationProbeCircuit
/// @brief Minimal circuit subclass exposing ideal-observable calculations to tests.
////////////////////////////////////////////////////////////
class IdealExpectationProbeCircuit : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherits circuit construction for the ideal-expectation probe.
    ///
    /// @copydetails CircuitBase::CircuitBase
    ////////////////////////////////////////////////////////////
    using CircuitBase::CircuitBase;

    ////////////////////////////////////////////////////////////
    /// @brief Supplies the unused clone override for this ideal-expectation probe.
    ///
    /// @return Null; this fixture does not clone the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override {
      return nullptr;
    }
};

////////////////////////////////////////////////////////////
/// @brief The `Encoding` factory builds a Clifford Noise Reduction (CliNR) encoding from an identifier with explicit
///        subcircuit count and stabilizer-set index, and keeps that identifier.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, EncodingConstruction) {
  const Encoding encoding("CliNR(2|1)");
  EXPECT_NE(dynamic_cast<const CliNR*>(&encoding()), nullptr);
  EXPECT_EQ(encoding().GetEncodingIdentifier(), "CliNR(2|1)");
}

////////////////////////////////////////////////////////////
/// @brief Concrete encodings explicitly register decoder support and distance preservation.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, DecoderCapabilitiesRequireExplicitRegistration) {
  const std::array<std::tuple<const char*, bool, bool, bool, bool>, 7> cases{
      {// Encoding, Native support, MWPM support, Native distance, MWPM distance.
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
    if (native) {
      expected.insert(NATIVE_DECODER_IDENTIFIER);
    }
    if (mwpm) {
      expected.insert("MWPM");
    }
    EXPECT_EQ(encoding().GetSupportedDecoderIdentifiers(), expected);
    EXPECT_EQ(&encoding().GetSupportedDecoderIdentifiers(), &encoding().GetSupportedDecoderIdentifiers());
    if (native) {
      // The return value says whether a supported non-native decoder was requested; unsupported requests throw.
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
    EXPECT_THROW(encoding().DecoderPreservesCodeDistance("UnknownDecoder"), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Filtering retains aliases and ordering, stays silent by default and at the base logging level even when a
///        report is requested, and reports removed names on request under verbose logging.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, DecoderFilteringPreservesSelectionsAndControlsWarnings) {
  Encoding surface("RotatedSurfaceCode(3)");
  Encoding none("None");
  Encoding steane("SteaneCode(1|3)");
  const std::vector<std::string> requested{"Native", "MWPM", "Native"};
  EXPECT_THROW(Encoding::FilterSupportedDecoders(surface(), {"Unknown"}), std::invalid_argument);
  testing::internal::CaptureStderr();
  EXPECT_EQ(Encoding::FilterSupportedDecoders(surface(), requested), (std::vector<std::string>{"MWPM"}));
  EXPECT_EQ(Encoding::FilterSupportedDecoders(surface(), requested, false), (std::vector<std::string>{"MWPM"}));
  EXPECT_EQ(
      Encoding::FilterSupportedDecoders(none(), {"none", "nAtIvE", "MWPM", "none"}),
      (std::vector<std::string>{"none", "nAtIvE", "none"}));
  EXPECT_EQ(
      Encoding::FilterSupportedDecoders(steane(), {"MWPM", "Native", "MWPM"}, true),
      (std::vector<std::string>{"MWPM", "Native", "MWPM"}));
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {}).empty());
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {"Native"}).empty());
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");

  const Logging savedLogging = LOGGING;
  LOGGING = Logging::INFO;
  testing::internal::CaptureStderr();
  EXPECT_EQ(Encoding::FilterSupportedDecoders(surface(), requested, true), (std::vector<std::string>{"MWPM"}));
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {"Native"}, true).empty());
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {}, true).empty());
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");

  LOGGING = Logging::VERBOSE;
  testing::internal::CaptureStderr();
  EXPECT_EQ(Encoding::FilterSupportedDecoders(surface(), requested, true), (std::vector<std::string>{"MWPM"}));
  EXPECT_EQ(
      testing::internal::GetCapturedStderr(),
      "Warning: RotatedSurfaceCode(3) does not support: Native\nContinuing with: MWPM\n\n");
  testing::internal::CaptureStderr();
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {"Native"}, true).empty());
  EXPECT_EQ(
      testing::internal::GetCapturedStderr(),
      "Warning: RotatedSurfaceCode(3) does not support: Native\n"
      "No supported decoders remain; skipping this configuration.\n\n");
  testing::internal::CaptureStderr();
  EXPECT_TRUE(Encoding::FilterSupportedDecoders(surface(), {}, true).empty());
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "No supported decoders remain; skipping this configuration.\n\n");
  LOGGING = savedLogging;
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
/// @brief Initializes direct encoding for a one-qubit identity circuit.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, NoneEncodingInitializes) {
  CircuitLayout trivialLayout = {{{{"I", {{0}}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TrivialCircuit", trivialLayout}};

  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{}, "TrivialCircuit"}}}};

  std::tuple<double, double, std::size_t> noiseRange = {0.0, 0.0, 1};
  Encoding encoding("None");
  Noise noise("Depolarizing", noiseRange);
  EXPECT_NO_THROW({ encoding().Initialize(circuitLayouts, initObs, noise, false, false); });
}

////////////////////////////////////////////////////////////
/// @brief None encoding initialization rejects an empty initialization/observable map.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, NoneEncodingInitializeRejectsEmptyInitObsMap) {
  CircuitLayout trivialLayout = {{{"I", {{0}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TrivialCircuit", trivialLayout}};
  CircuitConfigurationMap initObs;

  std::tuple<double, double, std::size_t> noiseRange = {0.0, 0.0, 1};
  Encoding encoding("None");
  Noise noise("Depolarizing", noiseRange);
  EXPECT_THROW(encoding().Initialize(circuitLayouts, initObs, noise, false, false), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The same logical circuit gives the same ideal expectation of a seeded random Pauli observable in every
/// encoding.
////////////////////////////////////////////////////////////
TEST_F(EncodingTest, SameLogicalCircuitHasSameIdealPauliExpectationAcrossEncodings) {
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
  const CircuitConfigurationMap initObs = {{initialization, {{projector, circuitId}}}};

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
        true);
    probe.Setup(circuitLayouts, initObs, false, false, "StabilizerState");
    const auto& idealExpectations = probe.GetIdealCircuitObservableExpectation();
    ASSERT_TRUE(idealExpectations.contains(circuitId)) << encodingName;
    const double expectation = idealExpectations.at(circuitId);

    if (!referenceExpectation.has_value()) {
      referenceExpectation = expectation;
    }
    EXPECT_NEAR(expectation, referenceExpectation.value(), EXPECTATION_TOLERANCE)
        << "Ideal projector expectation drifted for " << encodingName;
  }
}
