////////////////////////////////////////////////////////////
/// @file test_encoding_readout_regressions.cpp
/// @brief Decoder-specific readout, physical inverse, and logical-parity regressions.
///
/// Checks logical readout, inverse circuit handling and decoder-specific
/// corrections across encodings. Cases distinguish fidelity projectors from
/// ordinary signed Pauli observables and preserve recorded execution metadata.
/// Asymmetric-code cases check noise-aware sector guarantees and conservative circuit
/// handling; cache round trips preserve explicit synthetic-event identity.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////
#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/FourTwoTwoCode.hpp>
#include <Simulation/Encoding/RepetitionCode.hpp>
#include <Simulation/Encoding/RotatedSurfaceCode.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <gtest/gtest.h>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief One preparation/readout pair in a shared encoded circuit.
////////////////////////////////////////////////////////////
struct ReadoutContextCase {
    ////////////////////////////////////////////////////////////
    /// @brief Unique identifier for the preparation/readout pair.
    ////////////////////////////////////////////////////////////
    std::string id;

    ////////////////////////////////////////////////////////////
    /// @brief Signed Pauli preparation for each logical qubit.
    ////////////////////////////////////////////////////////////
    PauliEigenstate initialization;

    ////////////////////////////////////////////////////////////
    /// @brief Requested projector, with empty support selecting fidelity.
    ////////////////////////////////////////////////////////////
    PauliOperator observable;

    ////////////////////////////////////////////////////////////
    /// @brief Exact noiseless probability of the requested projector.
    ////////////////////////////////////////////////////////////
    double probability;
};

////////////////////////////////////////////////////////////
/// @brief Initialize identical logical bodies with independently specified readout contexts.
///
/// @param encoding Encoding instance receiving the contexts.
/// @param noise Channel and localization configuration for initialization.
/// @param backend Simulator used for the prepared states and circuits.
/// @param cases Preparation/readout contexts with unique identifiers.
/// @param body Shared logical body, defaulting to single-qubit identity memory.
////////////////////////////////////////////////////////////
static void ConfigureReadoutContexts(
    EncodingBase& encoding,
    Noise& noise,
    const std::string& backend,
    const std::vector<ReadoutContextCase>& cases,
    const CircuitLayout& body = {{{"I", {{0, 0}}}}}) {
  std::unordered_map<std::string, CircuitLayout> layouts;
  CircuitConfigurationMap contexts;
  for (const auto& test : cases) {
    layouts.emplace(test.id, body);
    contexts[test.initialization].emplace_back(test.observable, test.id);
  }
  encoding.Initialize(layouts, contexts, noise, false, false, backend);
}

////////////////////////////////////////////////////////////
/// @brief Install the contexts and a zero-strength localized channel schedule.
///
/// @param encoding Dynamic encoding facade receiving the contexts.
/// @param noise Channel and schedule initialized with zero physical strength.
/// @param backend Simulator used for preparation and execution.
/// @param cases Preparation/readout contexts with unique identifiers.
/// @param body Shared logical body, defaulting to single-qubit identity memory.
////////////////////////////////////////////////////////////
static void InitializeReadoutContexts(
    Encoding& encoding,
    Noise& noise,
    const std::string& backend,
    const std::vector<ReadoutContextCase>& cases,
    const CircuitLayout& body = {{{"I", {{0, 0}}}}}) {
  ConfigureReadoutContexts(encoding(), noise, backend, cases, body);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  noise.localization().UpdateNoiseParameter(0., 0);
}

////////////////////////////////////////////////////////////
/// @brief Select the production-supported decoder used for cross-encoding controls.
///
/// @param scheme Encoding identifier under test.
/// @return MWPM for Surface and Native for the remaining controls.
////////////////////////////////////////////////////////////
static std::vector<std::string> ReadoutControlDecoders(const std::string& scheme) {
  return {scheme.starts_with("RotatedSurfaceCode") ? "MWPM" : "NATIVE"};
}

////////////////////////////////////////////////////////////
/// @brief All signed preparation/projection pairs, including implicit +Z preparation.
///
/// @return The 36 Pauli pairs and their exact noiseless projector probabilities.
////////////////////////////////////////////////////////////
static std::vector<ReadoutContextCase> CrossPauliCases() {
  std::vector<ReadoutContextCase> cases;
  for (char input : {'X', 'Y', 'Z'}) {
    for (bool inputPlus : {false, true}) {
      for (char output : {'X', 'Y', 'Z'}) {
        for (bool outputPlus : {false, true}) {
          PauliEigenstate initialization;
          if (input != 'Z' || !inputPlus) {
            initialization[{0, 0}] = {input, inputPlus};
          }
          const std::string id = std::string(inputPlus ? "+" : "-") + input + "|" + (outputPlus ? "+" : "-") + output;
          cases.push_back(
              {id,
               initialization,
               {!outputPlus, {{{0, 0}, output}}},
               (input == output) ? double(inputPlus == outputPlus) : .5});
        }
      }
    }
  }
  return cases;
}

////////////////////////////////////////////////////////////
/// @brief Check the accepted projector probability for each requested decoder.
///
/// @param trace Recorded simulation result for one context.
/// @param expected Exact reference projector probability.
/// @param decoders Decoder identifiers whose probabilities must match.
////////////////////////////////////////////////////////////
static void CheckReadoutProbability(
    const CircuitExecutionTrace& trace,
    double expected,
    const std::vector<std::string>& decoders) {
  ASSERT_TRUE(trace.accepted);
  for (const auto& decoder : decoders) {
    ASSERT_TRUE(trace.expectations.contains(decoder)) << decoder;
    EXPECT_NEAR(trace.expectations.at(decoder), expected, 1e-10) << decoder;
  }
}

////////////////////////////////////////////////////////////
/// @brief Fidelity and explicit-observable contexts retain their own axes and signs.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, ContextLocalFidelityReadout) {
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
    for (const std::string scheme :
         {"RepetitionCode(X|3)",
          "RepetitionCode(Z|3)",
          "RepetitionCode(X|5)",
          "RepetitionCode(Z|5)",
          "FourTwoTwoCode(1)",
          "FourTwoTwoCode(2)"}) {
      auto cases = CrossPauliCases();
      for (char axis : {'X', 'Y', 'Z'}) {
        for (bool plus : {false, true}) {
          const std::string id = std::string("fidelity") + (plus ? "+" : "-") + axis;
          cases.push_back({id, {{{0, 0}, {axis, plus}}}, {false, {}}, 1.});
        }
      }
      cases.push_back({"fidelity-default", {}, {false, {}}, 1.});
      for (bool reversed : {false, true}) {
        SCOPED_TRACE(backend + scheme + (reversed ? " reverse" : " forward"));
        if (reversed) {
          std::reverse(cases.begin(), cases.end());
        }
        Noise noise("Depolarizing[CodeCapacity]", {.001, .001, 1});
        Encoding encoding(scheme, backend);
        InitializeReadoutContexts(encoding, noise, backend, cases);
        Decoding decoding({"NATIVE"});
        // Revisit contexts after other axes have been evaluated.
        for (int pass = 0; pass < 2; ++pass) {
          for (const auto& test : cases) {
            SCOPED_TRACE(test.id);
            CheckReadoutProbability(
                encoding().TraceFaultConfiguration(test.id, {}, noise, decoding, backend, 42),
                test.probability,
                {"NATIVE"});
          }
          std::reverse(cases.begin(), cases.end());
        }
        for (const auto& test : cases) {
          if (!test.observable.second.empty()) {
            continue;
          }
          SCOPED_TRACE(test.id + " standalone");
          Noise separateNoise("Depolarizing[CodeCapacity]", {.001, .001, 1});
          Encoding separate(scheme, backend);
          InitializeReadoutContexts(separate, separateNoise, backend, {test});
          CheckReadoutProbability(
              separate().TraceFaultConfiguration(test.id, {}, separateNoise, decoding, backend, 42), 1., {"NATIVE"});
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Cross-axis Memory components agree with standalone runs and exact projector probabilities.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, CrossPauliMemoryComponents) {
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
    for (const std::string scheme :
         {"None",
          "RepetitionCode(X|3)",
          "RepetitionCode(Z|3)",
          "RepetitionCode(X|5)",
          "RepetitionCode(Z|5)",
          "FourTwoTwoCode(1)",
          "FourTwoTwoCode(2)",
          "SteaneCode(1|1)",
          "SteaneCode(1|3)",
          "RotatedSurfaceCode(3)",
          "RotatedSurfaceCode(5)"}) {
      SCOPED_TRACE(backend + scheme);
      const auto decoders = ReadoutControlDecoders(scheme);
      Circuit shared(
          "Memory(WRST)",
          "Depolarizing[CodeCapacity]",
          {.001, .001, 1},
          "ChannelInfidelity(WRST)",
          scheme,
          decoders,
          backend);
      shared().noise.localization().UpdateNoiseParameter(0., 0);
      auto cases = CrossPauliCases();
      for (bool reverse : {false, true}) {
        if (reverse) {
          std::reverse(cases.begin(), cases.end());
        }
        std::unordered_map<std::string, double> probabilities;
        for (const auto& test : cases) {
          SCOPED_TRACE(test.id);
          const std::string id = "Memory(" + Memory::NormalizeArgumentFormat(test.id) + ")";
          const auto result =
              shared().encoding().TraceFaultConfiguration(id, {}, shared().noise, shared().decoding, backend, 42);
          CheckReadoutProbability(result, test.probability, decoders);
          probabilities[test.id] = result.expectations.at(decoders.front());
          if (!reverse) {
            Circuit separate(
                id,
                "Depolarizing[CodeCapacity]",
                {.001, .001, 1},
                "ChannelInfidelity(WRST)",
                scheme,
                decoders,
                backend);
            separate().noise.localization().UpdateNoiseParameter(0., 0);
            const auto control = separate().encoding().TraceFaultConfiguration(
                id, {}, separate().noise, separate().decoding, backend, 42);
            CheckReadoutProbability(control, test.probability, decoders);
            EXPECT_NEAR(probabilities.at(test.id), control.expectations.at(decoders.front()), 1e-10);
          }
        }
        for (const auto& test : cases) {
          auto complement = test.id;
          complement[3] = ((complement[3] == '+') ? '-' : '+');
          EXPECT_NEAR(probabilities.at(test.id) + probabilities.at(complement), 1., 1e-10);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Matching and Native retain cross-Pauli signs under shared ideal memory contexts.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, CrossPauliMatchingContexts) {
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
    for (const std::string scheme :
         {"RepetitionCode(X|3)", "RepetitionCode(Z|5)", "SteaneCode(1|1)", "RotatedSurfaceCode(3)"}) {
      SCOPED_TRACE(backend + scheme);
      std::vector<std::string> decoders{"MWPM", "MWPM(UniformGeneral)", "MWPM(UniformPauli)"};
      if (!scheme.starts_with("RotatedSurfaceCode")) {
        decoders.push_back("NATIVE");
      }
      Circuit circuit(
          "Memory(WRST)",
          "Depolarizing[CodeCapacity]",
          {.001, .001, 1},
          "ChannelInfidelity(WRST)",
          scheme,
          decoders,
          backend);
      circuit().noise.localization().UpdateNoiseParameter(0., 0);
      for (const auto& test : CrossPauliCases()) {
        SCOPED_TRACE(test.id);
        const std::string id = "Memory(" + Memory::NormalizeArgumentFormat(test.id) + ")";
        CheckReadoutProbability(
            circuit().encoding().TraceFaultConfiguration(id, {}, circuit().noise, circuit().decoding, backend, 42),
            test.probability,
            decoders);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A logical S gate transports every signed Pauli input to its exact output axis.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, CrossPauliLogicalPhaseGate) {
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
    for (const std::string scheme :
         {"None",
          "CliNR(1|1)",
          "CliNR(4|2)",
          "RepetitionCode(X|3)",
          "RepetitionCode(Z|5)",
          "FourTwoTwoCode(1)",
          "SteaneCode(1|1)",
          "RotatedSurfaceCode(3)"}) {
      SCOPED_TRACE(backend + scheme);
      for (auto test : CrossPauliCases()) {
        const char input = test.id[1];
        const char projection = test.id[4];
        const char output = ((input == 'X') ? 'Y' : (input == 'Y') ? 'X' : 'Z');
        const bool outputPlus = ((test.id[0] == '+') != (input == 'Y'));
        const double expected = ((projection == output) ? double((test.id[3] == '+') == outputPlus) : .5);
        SCOPED_TRACE(test.id);
        Noise noise("Depolarizing[CodeCapacity]", {.001, .001, 1});
        Encoding encoding(scheme, backend);
        // CliNR's circuit-layout contract requires each component to be initialized separately.
        InitializeReadoutContexts(encoding, noise, backend, {test}, {{{"S", {{0, 0}}}}});
        const auto decoders = ReadoutControlDecoders(scheme);
        Decoding decoding(decoders);
        CheckReadoutProbability(
            encoding().TraceFaultConfiguration(test.id, {}, noise, decoding, backend, 42), expected, decoders);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Sampled destructive readout preserves cross-axis probabilities and projector signs.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, CrossPauliSampledReadout) {
  constexpr std::size_t samples = 256;
  // Hoeffding plus a union bound over at most 80 tested probabilities gives
  // a fixed suite-level false-alarm bound of 1e-6.
  const double tolerance = std::sqrt(std::log(2. * 80. / 1e-6) / (2. * samples));
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
    for (const std::string scheme :
         {"RepetitionCode(X|3)",
          "RepetitionCode(Z|3)",
          "FourTwoTwoCode(1)",
          "SteaneCode(1|1)",
          "RotatedSurfaceCode(3)"}) {
      for (const auto& test : CrossPauliCases()) {
        if (test.id != "+X|-Y" && test.id != "-X|+Y" && test.id != "+Y|-Z" && test.id != "-Y|+X" &&
            test.id != "+X|+X" && test.id != "+X|-X" && test.id != "-Z|-Z" && test.id != "-Z|+Z") {
          continue;
        }
        SCOPED_TRACE(backend + scheme + test.id);
        Noise noise("Depolarizing[CodeCapacity]", {.001, .001, 1});
        Encoding encoding(scheme, backend);
        const std::string measurement = std::string("M") + test.id[4];
        encoding().Initialize(
            {{test.id, {{{"I", {{0, 0}}}}, {{measurement, {{0, 0}}}}}}},
            {{test.initialization, {{test.observable, test.id}}}},
            noise,
            false,
            true,
            backend);
        noise.localization().Initialize(encoding, noise);
        noise.localization().ConstructNoiseMap(encoding, noise);
        noise.localization().UpdateNoiseParameter(0., 0);
        const auto decoders = ReadoutControlDecoders(scheme);
        Decoding decoding(decoders);
        double sum = 0.;
        for (std::size_t sample = 0; sample < samples; ++sample) {
          const auto trace = encoding().TraceFaultConfiguration(test.id, {}, noise, decoding, backend, 1000 + sample);
          ASSERT_TRUE(trace.accepted);
          const double value = trace.expectations.at(decoders.front());
          ASSERT_TRUE(value == 0. || value == 1.);
          sum += value;
        }
        EXPECT_NEAR(sum / samples, test.probability, (test.probability == .5) ? tolerance : 1e-10);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Product observables and fidelity contexts preserve each logical block's axis.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, MixedBlockContextReadout) {
  const CircuitLayout body{{{"I", {{0, 0}, {1, 0}}}}};
  std::vector<ReadoutContextCase> cases;
  for (const auto& axes : {std::pair{'X', 'Y'}, std::pair{'Y', 'Z'}, std::pair{'Z', 'X'}}) {
    const auto [first, second] = axes;
    const std::string prefix = std::string(1, first) + second;
    const PauliEigenstate init{{{0, 0}, {first, true}}, {{1, 0}, {second, false}}};
    cases.push_back({prefix + "-fidelity", init, {false, {}}, 1.});
    cases.push_back({prefix + "-product", init, {false, {{{0, 0}, first}, {{1, 0}, second}}}, 0.});
    cases.push_back({prefix + "-negative-product", init, {true, {{{0, 0}, first}, {{1, 0}, second}}}, 1.});
    cases.push_back({prefix + "-cross-product", init, {false, {{{0, 0}, second}, {{1, 0}, first}}}, .5});
  }
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
    for (const std::string scheme :
         {"RepetitionCode(X|3)",
          "RepetitionCode(Z|3)",
          "RepetitionCode(X|5)",
          "RepetitionCode(Z|5)",
          "FourTwoTwoCode(1)",
          "FourTwoTwoCode(2)",
          "SteaneCode(1|1)",
          "RotatedSurfaceCode(3)"}) {
      SCOPED_TRACE(backend + scheme);
      for (bool reverse : {false, true}) {
        if (reverse) {
          std::reverse(cases.begin(), cases.end());
        }
        Noise noise("Depolarizing[CodeCapacity]", {.001, .001, 1});
        Encoding encoding(scheme, backend);
        InitializeReadoutContexts(encoding, noise, backend, cases, body);
        const auto decoders = ReadoutControlDecoders(scheme);
        Decoding decoding(decoders);
        for (const auto& test : cases) {
          SCOPED_TRACE(test.id);
          CheckReadoutProbability(
              encoding().TraceFaultConfiguration(test.id, {}, noise, decoding, backend, 42),
              test.probability,
              decoders);
        }
      }
    }
  }
}

/// @brief Expose preparation/body/readout stages without bypassing decoder interpretation.
////////////////////////////////////////////////////////////
template <class Code>
class ReadoutProbe : public Code {
  public:
    using Code::Code;
    using Code::ComputeFaultOutcomes;
    using Code::LoadFaultOutcomes;
    using Code::SaveFaultOutcomes;

    ////////////////////////////////////////////////////////////
    /// @brief Installs a small independent-wire support fixture without decoder calibration.
    ///
    /// @param layout Ideal circuit whose suffix propagates the localized faults.
    ////////////////////////////////////////////////////////////
    void SetAsymmetricSupportFixture(const CircuitLayout& layout) {
      this->codeDistances = {{'X', 1}, {'Z', 5}};
      this->encodedCircuit = {{layout}};
      this->noisyInitalization = false;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copy the cached encoded preparation.
    ///
    /// @param init Logical input eigenstate.
    /// @return Prepared initial simulator state.
    ////////////////////////////////////////////////////////////
    Simulator Initial(const PauliEigenstate& init) {
      return this->encodedIdealInitalizationStates.at(init);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Execute the ideal encoded body.
    ///
    /// @param state Simulator state used for the operation.
    ////////////////////////////////////////////////////////////
    void Body(Simulator& state) {
      for (const auto& batch : this->encodedCircuit) {
        state().Evolve(batch);
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Execute the body and its exact postselection with zero-strength channels.
    ///
    /// @param state Prepared simulator state, optionally containing an injected Pauli fault.
    /// @param init Preparation identifying the cached encoded body.
    /// @param noise Localized zero-strength channels for body evolution.
    /// @return Exact acceptance probability of the injected fault configuration.
    ////////////////////////////////////////////////////////////
    double AcceptedBody(Simulator& state, const PauliEigenstate& init, Noise& noise) {
      return this->EvolveAttemptAndConditionOnAcceptance(state, init, {}, noise, this->encodedCircuit.size());
    }

    ////////////////////////////////////////////////////////////
    /// @brief Execute the prepared ideal readout.
    ///
    /// @param state Simulator state used for the operation.
    /// @param init Logical input eigenstate.
    /// @param obs Logical observable defining the readout.
    ////////////////////////////////////////////////////////////
    void Readout(Simulator& state, const PauliEigenstate& init, const PauliOperator& obs) {
      for (const auto& batch : this->encodedIdealObservableCircuits.at({init, obs})) {
        state().Evolve(batch);
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Inspect the physical readout layout.
    ///
    /// @param init Logical input eigenstate.
    /// @param obs Logical observable defining the readout.
    /// @return Prepared readout layout for the requested context.
    ////////////////////////////////////////////////////////////
    const auto& Layout(const PauliEigenstate& init, const PauliOperator& obs) {
      return this->encodedIdealObservableCircuits.at({init, obs});
    }

    ////////////////////////////////////////////////////////////
    /// @brief Extract measured detector events.
    ///
    /// @param state Simulator state used for the operation.
    /// @return Detector events extracted from the supplied state.
    ////////////////////////////////////////////////////////////
    auto Defects(const Simulator& state) {
      return this->ExtractDetectorFlips(state);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Execute a localized fixed-fault body.
    ///
    /// @param state Simulator state used for the operation.
    /// @param faults Sampled fault configuration to replay.
    /// @param noise Configured noise model and localized channel schedule.
    ////////////////////////////////////////////////////////////
    void FaultBody(Simulator& state, const SampledFaultConfiguration& faults, Noise& noise) {
      for (const auto& batch : this->encodedCircuit) {
        state().Evolve(batch, faults, noise);
      }
    }
};

////////////////////////////////////////////////////////////
/// @brief Active support selects error sectors independently of calibration catalogues and probe eigenstates.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, AsymmetricStructuralNoiseSupport) {
  ApplyTestPathRedirects();
  for (const auto& channel :
       {"Depolarizing(Z)",
        "Depolarizing",
        "Unitary(Z)",
        "Depolarizing(X)",
        "Depolarizing(Y)",
        "Depolarizing(X:1|Y:0|Z:1000000000000)",
        "ScaledComposition(1|Depolarizing(Z)|1|Depolarizing(X))"}) {
    SCOPED_TRACE(channel);
    Noise noise(std::string(channel) + "[GateLevel]", {1e-4, 1e-3, 2});
    Encoding wrapper("None", "StabilizerState");
    const CircuitLayout layout = {{{"I", {{0}}}}};
    const PauliEigenstate init{{{0}, {'Z', true}}};
    wrapper().Initialize(
        {{"support", layout}}, {{init, {{{false, {{{0}, 'Z'}}}, "support"}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(wrapper, noise);
    ReadoutProbe<SteaneCode> code("1|1");
    code.SetAsymmetricSupportFixture(layout);
    const auto types = code.GetRelevantErrorTypes(noise, "support");
    if (std::string(channel) == "Depolarizing(Z)" || std::string(channel) == "Unitary(Z)") {
      EXPECT_EQ(types, (std::set<char>{'Z'}));
    } else if (std::string(channel) == "Depolarizing(X)") {
      EXPECT_EQ(types, (std::set<char>{'X'}));
    } else {
      EXPECT_EQ(types, (std::set<char>{'X', 'Z'}));
    }
    std::size_t correctable = 2;
    for (const char axis : types) {
      correctable = std::min(correctable, static_cast<std::size_t>((code.GetCodeDistances().at(axis) - 1U) / 2U));
    }
    EXPECT_EQ(correctable, ((types == std::set<char>{'Z'}) ? 2U : 0U));
    code.SetAsymmetricSupportFixture({{{"I", {{0}}}}, {{"H", {{0}}}}});
    const auto propagated = code.GetRelevantErrorTypes(noise, "support");
    EXPECT_TRUE(propagated.contains((std::string(channel) == "Depolarizing(X)") ? 'Z' : 'X'));
    code.SetAsymmetricSupportFixture({{{"I", {{0}}}}, {{"CNOT", {{0}, {1}}}}});
    EXPECT_EQ(code.GetRelevantErrorTypes(noise, "support"), (std::set<char>{'X', 'Z'}));
  }
}

////////////////////////////////////////////////////////////
/// @brief Every zero-, one-, and two-Z fault has a unique syndrome in the five-wire phase repetition fixture.
///
/// Checks X_i X_(i+1) stabilizers without relying on one logical preparation/readout.
/// The five-Z logical operator has distance five; a single X is an undetected
/// logical operator, so adding any X support must retain the weak-sector limit.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, AsymmetricRepetitionFaultCombinationClosure) {
  std::map<unsigned, unsigned> correctionBySyndrome;
  for (unsigned errors = 0; errors < 32; ++errors) {
    if (std::popcount(errors) > 2) {
      continue;
    }
    const unsigned syndrome = (errors ^ (errors >> 1U)) & 15U;
    EXPECT_TRUE(correctionBySyndrome.emplace(syndrome, errors).second);
  }
  EXPECT_EQ(correctionBySyndrome.size(), 16U);
  for (unsigned first = 0; first < 5; ++first) {
    for (unsigned second = 0; second < 5; ++second) {
      const unsigned errors = (1U << first) ^ (1U << second);
      const unsigned syndrome = (errors ^ (errors >> 1U)) & 15U;
      EXPECT_EQ(correctionBySyndrome.at(syndrome), errors);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Fault-outcome serialization preserves explicit synthetic-event provenance.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SyntheticFaultCurrentLayoutRoundTrip) {
  ApplyTestPathRedirects();
  const auto path = GetTestResultsPath() / "synthetic-fault-roundtrip.bin";
  FaultEvent physical{"Z", {0, "I", {{0}}}, {{1.0, {}, {}}}};
  FaultEvent synthetic = physical;
  synthetic.synthetic = true;
  ReadoutProbe<SteaneCode>::SaveFaultOutcomes(path, {physical, synthetic});
  const auto loaded = ReadoutProbe<SteaneCode>::LoadFaultOutcomes(path);
  ASSERT_EQ(loaded.size(), 2U);
  EXPECT_FALSE(loaded[0].synthetic);
  EXPECT_TRUE(loaded[1].synthetic);
  EXPECT_EQ(loaded[0].faultOperationType, loaded[1].faultOperationType);
  EXPECT_NE(BuildRotatedFaultEventFingerprint(loaded[0]), BuildRotatedFaultEventFingerprint(loaded[1]));
  {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(sizeof(std::uint64_t));
    const char invalid = 2;
    file.write(&invalid, 1);
  }
  EXPECT_THROW(ReadoutProbe<SteaneCode>::LoadFaultOutcomes(path), std::runtime_error);
  std::filesystem::remove(path);
}

////////////////////////////////////////////////////////////
/// @brief Steane figures retain round histories, the actual MWPM path, and native analytical recovery.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneDecoderFiguresReflectSelectedRecovery) {
  ApplyTestPathRedirects();
  for (bool fidelity : {false, true}) {
    SCOPED_TRACE(fidelity);
    Noise noise("Depolarizing[CodeCapacity]", {0.001, 0.001, 1});
    Encoding encoding("SteaneCode(1|3)", "StabilizerState");
    const PauliEigenstate init{{{0}, {'Z', true}}};
    const PauliOperator obs = (fidelity ? PauliOperator{false, {}} : PauliOperator{false, {{{0}, 'Z'}}});
    const std::string id = (fidelity ? "FigureFidelity" : "FigureObservable");
    encoding().Initialize({{id, {{{"I", {{0}}}}}}}, {{init, {{obs, id}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.001, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);
    SampledFaultConfiguration faults;
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    for (std::size_t site = 0; site < schedule.size(); ++site) {
      if (schedule[site].first.cycleIndex == 0 &&
          schedule[site].first.qubits == std::vector<QubitCoordinates>{{3, 0}}) {
        faults[0].second = {{site}, {GetSerializedFaultOperationLabelIndexMap().at("X")}};
        break;
      }
    }
    ASSERT_FALSE(faults.empty());
    Decoding decoding({"NATIVE", "MWPM"});
    const auto trace = encoding().TraceFaultConfiguration(id, faults, noise, decoding, "StabilizerState", 42);
    EXPECT_DOUBLE_EQ(trace.expectations.at("NATIVE"), 1);
    EXPECT_DOUBLE_EQ(trace.expectations.at("MWPM"), 1);
    const auto& matching = trace.decoders.at("MWPM");
    EXPECT_TRUE(matching.singleFaultLift);
    EXPECT_TRUE(
        std::any_of(matching.edges.begin(), matching.edges.end(), [](const auto& edge) { return edge.selected; }));
    EXPECT_EQ(trace.decoders.at("NATIVE").recoveryBranches.empty(), fidelity);
    const auto description = encoding().DescribeCircuit(id, noise, "StabilizerState");
    const auto directory = GetTestResultsPath() / "SteaneReadoutDecoding" / (fidelity ? "Fidelity" : "Observable");
    std::filesystem::remove_all(directory);
    const auto identity = CircuitTrajectoryKey(trace);
    ASSERT_NO_THROW(RenderDecoderDiagnostics(description, trace, directory, "Steane readout", "png", true));
    EXPECT_EQ(CircuitTrajectoryKey(trace), identity);
    for (const auto* family : {"XCheck", "ZCheck"}) {
      std::ifstream source(directory / (std::string("decoding_MWPM_") + family + ".gnuplot"));
      const std::string script(std::istreambuf_iterator<char>(source), {});
      EXPECT_NE(script.find("Preparation"), std::string::npos);
      EXPECT_NE(script.find("Round 1"), std::string::npos);
      EXPECT_EQ(script.find("Round 2"), std::string::npos);
      EXPECT_NE(script.find("single-fault lift"), std::string::npos);
      EXPECT_EQ(script.find("#e8c547"), std::string::npos);
      std::ifstream nativeSource(directory / (std::string("decoding_NATIVE_") + family + ".gnuplot"));
      const std::string nativeScript(std::istreambuf_iterator<char>(nativeSource), {});
      if (!fidelity || std::string(family) == "ZCheck") {
        EXPECT_NE(
            nativeScript.find(fidelity ? "Native recovery prediction" : "Terminal recovery marginal"),
            std::string::npos);
      } else {
        EXPECT_EQ(nativeScript.find("Native recovery prediction"), std::string::npos);
      }
    }
    auto matchingOnly = trace;
    matchingOnly.expectations.erase("NATIVE");
    const auto matchingDirectory = directory / "MatchingOnly";
    ASSERT_NO_THROW(RenderDecoderDiagnostics(description, matchingOnly, matchingDirectory, "MWPM only", "pdf", true));
    EXPECT_FALSE(std::filesystem::exists(matchingDirectory / "decoding_NATIVE_XCheck.pdf"));
    EXPECT_TRUE(std::filesystem::exists(matchingDirectory / "decoding_MWPM_ZCheck.pdf"));
    Decoding matchingDecoder({"MWPM"});
    const auto selectedTrace =
        encoding().TraceFaultConfiguration(id, faults, noise, matchingDecoder, "StabilizerState", 42);
    EXPECT_FALSE(selectedTrace.decoders.contains("NATIVE"));
    EXPECT_EQ(selectedTrace.decoders.at("MWPM").predictedFlips, matching.predictedFlips);
  }
}

////////////////////////////////////////////////////////////
/// @brief Select a real first-cycle data-fault location from the localization schedule.
///
/// @param noise Configured noise model and localized channel schedule.
/// @param qubit Physical data-qubit index.
/// @param letter Requested Pauli fault letter.
/// @return Single data fault at a matching localized noise site.
////////////////////////////////////////////////////////////
static SampledFaultConfiguration TestEncodingReadoutRegressionsDataFault(
    const Noise& noise,
    std::uint16_t qubit,
    char letter) {
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  for (std::size_t i = 0; i < schedule.size(); ++i) {
    const auto& location = schedule[i].first;
    if (location.cycleIndex == 0 && location.qubits == std::vector<QubitCoordinates>{{qubit, 0}}) {
      SampledFaultConfiguration faults;
      faults[0].second = {{i}, {GetSerializedFaultOperationLabelIndexMap().at(std::string(1, letter))}};
      return faults;
    }
  }
  throw std::runtime_error("Missing first-cycle Steane data location");
}

////////////////////////////////////////////////////////////
/// @brief Shared fidelity contexts retain protected recovery and error-detection decisions.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, ContextLocalFaultRecovery) {
  // StabilizerState replays the supplied fault list; frame-factored injection
  // is exercised explicitly in ContextLocalFrameFaultRecovery below.
  for (const std::string backend : {"StabilizerState"}) {
    for (const std::string scheme :
         {"RepetitionCode(X|3)",
          "RepetitionCode(Z|3)",
          "RepetitionCode(X|5)",
          "RepetitionCode(Z|5)",
          "FourTwoTwoCode(1)",
          "FourTwoTwoCode(2)"}) {
      const bool detects = scheme.starts_with("FourTwoTwo");
      const char fault = (scheme.starts_with("RepetitionCode(X") ? 'Z' : 'X');
      const std::string noiseName = std::string("Depolarizing(") + fault + ")[CodeCapacity]";
      const std::vector<std::string> decoders =
          (detects ? std::vector<std::string>{"NATIVE"} : std::vector<std::string>{"NATIVE", "MWPM"});
      SCOPED_TRACE(backend + scheme);
      auto cases = CrossPauliCases();
      for (char axis : {'X', 'Y', 'Z'}) {
        for (bool plus : {false, true}) {
          cases.push_back(
              {std::string("fidelity") + (plus ? "+" : "-") + axis, {{{0, 0}, {axis, plus}}}, {false, {}}, 1.});
        }
      }
      cases.push_back({"fidelity-default", {}, {false, {}}, 1.});
      Noise noise(noiseName, {.001, .001, 1});
      Encoding encoding(scheme, backend);
      InitializeReadoutContexts(encoding, noise, backend, cases);
      Decoding decoding(decoders);
      const auto faults = TestEncodingReadoutRegressionsDataFault(noise, 0, fault);
      for (const auto& test : cases) {
        SCOPED_TRACE(test.id);
        const auto trace = encoding().TraceFaultConfiguration(test.id, faults, noise, decoding, backend, 42);
        if (detects) {
          EXPECT_FALSE(trace.accepted);
          EXPECT_TRUE(trace.expectations.empty());
        } else {
          CheckReadoutProbability(trace, test.probability, decoders);
          Noise separateNoise(noiseName, {.001, .001, 1});
          Encoding separate(scheme, backend);
          InitializeReadoutContexts(separate, separateNoise, backend, {test});
          const auto separateFaults = TestEncodingReadoutRegressionsDataFault(separateNoise, 0, fault);
          Decoding separateDecoding(decoders);
          CheckReadoutProbability(
              separate().TraceFaultConfiguration(test.id, separateFaults, separateNoise, separateDecoding, backend, 42),
              test.probability,
              decoders);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Explicit frame-backend Pauli insertion checks protected recovery and detection.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, ContextLocalFrameFaultRecovery) {
  const std::string backend = "FrameFactoredStateVector";
  const auto run = [&](auto& code, const std::string& scheme, char fault, bool detects) {
    SCOPED_TRACE(scheme);
    auto cases = CrossPauliCases();
    for (char axis : {'X', 'Y', 'Z'}) {
      for (bool plus : {false, true}) {
        cases.push_back(
            {std::string("fidelity") + (plus ? "+" : "-") + axis, {{{0, 0}, {axis, plus}}}, {false, {}}, 1.});
      }
    }
    cases.push_back({"fidelity-default", {}, {false, {}}, 1.});
    Noise noise(std::string("Depolarizing(") + fault + ")[CodeCapacity]", {.001, .001, 1});
    Encoding wrapper(scheme, backend);
    InitializeReadoutContexts(wrapper, noise, backend, cases);
    ConfigureReadoutContexts(code, noise, backend, cases);
    for (const auto& test : cases) {
      SCOPED_TRACE(test.id);
      Decoding decoding(detects ? std::vector<std::string>{"NATIVE"} : std::vector<std::string>{"NATIVE", "MWPM"});
      if (!detects) {
        noise.localization().UpdateNoiseParameter(.001, 0);
        decoding.Initialize(code.ComputeFaultOutcomes(noise, test.initialization, test.observable), noise);
        noise.localization().UpdateNoiseParameter(0., 0);
      }
      auto state = code.Initial(test.initialization);
      state.ReseedMeasurementRNG(42);
      state().Evolve(CircuitLayout{{{std::string(1, fault), {{0, 0}}}}});
      EXPECT_NEAR(code.AcceptedBody(state, test.initialization, noise), detects ? 0. : 1., 1e-10);
      if (detects) {
        continue;
      }
      if (test.observable.second.empty()) {
        code.Readout(state, test.initialization, test.observable);
        const auto registers = code.DecodeLogicalRegisters(decoding, state, test.observable, test.initialization);
        for (const auto& decoder : {"NATIVE", "MWPM"}) {
          const auto target = test.initialization.find({0, 0});
          const int expectedSign = ((target == test.initialization.end() || target->second.second) ? 1 : -1);
          EXPECT_EQ(registers.at(decoder).at({0, 0}), expectedSign) << decoder;
        }
      } else {
        const auto values = code.DecodeObservableExpectations(decoding, state, test.initialization, test.observable);
        for (const auto& decoder : {"NATIVE", "MWPM"}) {
          const double probability = (1. + (test.observable.first ? -1. : 1.) * values.at(decoder)) / 2.;
          EXPECT_NEAR(probability, test.probability, 1e-10) << decoder;
        }
      }
    }
  };
  for (char checks : {'X', 'Z'}) {
    for (int distance : {3, 5}) {
      const std::string args = std::string(1, checks) + "|" + std::to_string(distance);
      ReadoutProbe<RepetitionCode> code(args, backend);
      run(code, "RepetitionCode(" + args + ")", (checks == 'X') ? 'Z' : 'X', false);
    }
  }
  for (int rounds : {1, 2}) {
    const auto args = std::to_string(rounds);
    ReadoutProbe<FourTwoTwoCode> code(args, backend);
    run(code, "FourTwoTwoCode(" + args + ")", 'X', true);
  }
}

/// @brief Exhaustive data-Pauli patterns agree between native sampled and analytical recovery.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneNativeAllDataPaulisAgreeWithAnalyticalRecovery) {
  for (char axis : {'X', 'Y', 'Z'}) {
    Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
    const PauliEigenstate init{{{0}, {axis, true}}};
    const PauliOperator fid{false, {}}, obs{false, {{{0}, axis}}};
    ReadoutProbe<SteaneCode> sampled("1|1"), analytical("1|1");
    sampled.Initialize(
        {{"exhaustive-fid", {{{"I", {{0}}}}}}},
        {{init, {{fid, "exhaustive-fid"}}}},
        noise,
        false,
        false,
        "StabilizerState");
    analytical.Initialize(
        {{"exhaustive-obs", {{{"I", {{0}}}}}}},
        {{init, {{obs, "exhaustive-obs"}}}},
        noise,
        false,
        false,
        "StabilizerState");
    Decoding decoding({"NATIVE"});
    for (unsigned pattern = 0; pattern < (1U << 14); ++pattern) {
      SCOPED_TRACE(std::string(1, axis) + std::to_string(pattern));
      auto measured = sampled.Initial(init);
      auto exact = analytical.Initial(init);
      const auto inject = [&](Simulator& state) {
        const auto coordinates = state().GetRegisteredQubits();
        for (std::uint16_t q = 0; q < 7; ++q) {
          const auto id = static_cast<std::uint64_t>(
              std::find(coordinates.begin(), coordinates.end(), QubitCoordinates{q, 0}) - coordinates.begin());
          if ((pattern >> (2 * q)) & 1U) {
            state().X({id});
          }
          if ((pattern >> (2 * q)) & 2U) {
            state().Z({id});
          }
        }
      };
      inject(measured);
      inject(exact);
      sampled.Body(measured);
      analytical.Body(exact);
      const double expected =
          (1 + analytical.DecodeObservableExpectations(decoding, exact, init, obs).at("NATIVE")) / 2;
      sampled.Readout(measured, init, fid);
      const auto registers = sampled.DecodeLogicalRegisters(decoding, measured, fid, init);
      const double actual = sampled.ComputeSampleFidelity(init, {{0}}, registers.at("NATIVE"));
      ASSERT_DOUBLE_EQ(actual, expected);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief All preparation axes retain ideal survival fidelity without new readout qubits or padded idles.
///
/// Nontrivial surgery bodies use propagated logical Pauli readout, while idle
/// memory keeps its own readout. Verify actual registered support rather
/// than assuming both paths use the same coordinate representation.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SurfaceFidelityAxesPreservePhysicalRegister) {
  for (char axis : {'X', 'Y', 'Z'}) {
    for (bool plus : {false, true}) {
      for (const std::string gate : {"I", "H", "X"}) {
        SCOPED_TRACE(std::string(1, axis) + (plus ? "+" : "-") + gate);
        Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
        PauliEigenstate init{{{0}, {axis, plus}}};
        PauliOperator fid{false, {}};
        ReadoutProbe<RotatedSurfaceCode> code("3");
        code.Initialize(
            {{"inverse", {{{gate, {{0}}}}, {{"I", {{0}}}}}}},
            {{init, {{fid, "inverse"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        for (std::uint64_t seed = 0; seed < 16; ++seed) {
          auto state = code.Initial(init);
          state.ReseedMeasurementRNG(seed);
          code.Body(state);
          const auto coordinates = state().GetRegisteredQubits();
          if (seed == 0) {
            for (const auto& batch : code.Layout(init, fid)) {
              for (const auto& layout : batch) {
                for (const auto& cycle : layout) {
                  for (const auto& [operation, targets] : cycle) {
                    EXPECT_NE(operation, "I");
                    for (const auto& target : targets) {
                      EXPECT_NE(std::find(coordinates.begin(), coordinates.end(), target), coordinates.end());
                    }
                  }
                }
              }
            }
          }
          code.Readout(state, init, fid);
          EXPECT_EQ(state().GetRegisteredQubits(), coordinates);
          Decoding decoding({"NATIVE"});
          const auto registers = code.DecodeLogicalRegisters(decoding, state, fid, init);
          EXPECT_DOUBLE_EQ(code.ComputeSampleFidelity(init, {{0}}, registers.at("NATIVE")), 1.0);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Propagated two-block Pauli readout preserves survival fidelity for mixed preparation axes.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SurfaceTwoBlockSignedFidelityReadout) {
  Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
  const PauliEigenstate init{{{0}, {'Y', true}}, {{1}, {'X', false}}};
  const PauliOperator fid{false, {}};
  ReadoutProbe<RotatedSurfaceCode> code("3");
  code.Initialize(
      {{"two", {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"I", {{0}, {1}}}}}}},
      {{init, {{fid, "two"}}}},
      noise,
      false,
      false,
      "StabilizerState");
  for (std::uint64_t seed = 0; seed < 16; ++seed) {
    auto state = code.Initial(init);
    state.ReseedMeasurementRNG(seed);
    code.Body(state);
    const auto count = state().GetNumQubits();
    code.Readout(state, init, fid);
    EXPECT_EQ(state().GetNumQubits(), count);
    Decoding decoding({"NATIVE"});
    const auto regs = code.DecodeLogicalRegisters(decoding, state, fid, init);
    EXPECT_DOUBLE_EQ(code.ComputeSampleFidelity(init, {{0}, {1}}, regs.at("NATIVE")), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Native code-capacity recovery corrects all 21 single data Paulis for all six preparations.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneNativeProductionSinglePaulis) {
  ApplyTestPathRedirects();
  for (char axis : {'X', 'Y', 'Z'}) {
    for (bool plus : {false, true}) {
      const PauliEigenstate init{{{0}, {axis, plus}}};
      for (bool fidelity : {false, true}) {
        Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
        PauliOperator obs{!plus, {}};
        if (!fidelity) {
          obs.second[{0}] = axis;
        } else {
          obs.first = false;
        }
        Encoding encoding("SteaneCode(1|1)", "StabilizerState");
        encoding().Initialize(
            {{"native-readout", {{{"I", {{0}}}}}}},
            {{init, {{obs, "native-readout"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        noise.localization().Initialize(encoding, noise);
        Decoding decoding({"NATIVE"});
        for (std::uint16_t q = 0; q < 7; ++q) {
          for (char pauli : {'X', 'Y', 'Z'}) {
            SCOPED_TRACE(
                std::string(1, axis) + (plus ? "+" : "-") + std::to_string(q) + pauli + (fidelity ? " fid" : " obs"));
            for (std::uint64_t seed = 0; seed < 4; ++seed) {
              const auto trace = encoding().TraceFaultConfiguration(
                  "native-readout",
                  TestEncodingReadoutRegressionsDataFault(noise, q, pauli),
                  noise,
                  decoding,
                  "StabilizerState",
                  seed);
              EXPECT_DOUBLE_EQ(trace.expectations.at("NATIVE"), 1.0);
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Actual Steane fault extraction and correlated matching preserve single-fault readout parity, with or without
/// diagnostics.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneMwpmSinglePaulisAndDiagnostics) {
  ApplyTestPathRedirects();
  for (char axis : {'X', 'Y', 'Z'}) {
    for (bool plus : {false, true}) {
      for (bool fidelity : {false, true}) {
        SCOPED_TRACE(std::string(1, axis) + (plus ? "+" : "-") + (fidelity ? " fid" : " obs"));
        Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
        const PauliEigenstate init{{{0}, {axis, plus}}};
        PauliOperator obs{false, {}};
        if (!fidelity) {
          obs.second[{0}] = axis;
        }
        Encoding wrapper("SteaneCode(1|1)", "StabilizerState");
        wrapper().Initialize(
            {{"matching-readout", {{{"I", {{0}}}}}}},
            {{init, {{obs, "matching-readout"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        noise.localization().Initialize(wrapper, noise);
        ReadoutProbe<SteaneCode> code("1|1");
        code.Initialize(
            {{"matching-readout", {{{"I", {{0}}}}}}},
            {{init, {{obs, "matching-readout"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        std::vector<FaultEvent> events;
        std::vector<SampledFaultConfiguration> faults;
        for (std::uint16_t q = 0; q < 7; ++q) {
          for (char pauli : {'X', 'Y', 'Z'}) {
            faults.push_back(TestEncodingReadoutRegressionsDataFault(noise, q, pauli));
            const auto index = faults.back().at(0).second.first.front();
            events.push_back(
                {std::string(1, pauli),
                 noise.localization().GetEncodedLocalizedSchedule().at(index).first,
                 code.ComputeFaultConfigurationOutcomes(faults.back(), noise, init, obs)});
          }
        }
        Decoding decoding({"MWPM", "NATIVE"});
        decoding.Initialize(events, noise);
        std::map<std::string, DecoderDiagnostic> diagnostics;
        for (std::size_t fault = 0; fault < faults.size(); ++fault) {
          SCOPED_TRACE(fault);
          for (bool diagnostic : {false, true}) {
            decoding.SetDiagnosticOutput(diagnostic ? &diagnostics : nullptr);
            auto state = code.Initial(init);
            state.ReseedMeasurementRNG(42);
            code.FaultBody(state, faults[fault], noise);
            const auto observedDefects = code.Defects(state);
            if (!fidelity) {
              const auto canonical = [](const auto& detectors) {
                std::set<std::string> parity;
                for (const auto& detector : detectors) {
                  const auto key = FaultOutcomeDetectorKey(detector);
                  if (!parity.insert(key).second) {
                    parity.erase(key);
                  }
                }
                return parity;
              };
              const auto outcomeMatches = [&](const FaultOutcome& outcome) {
                return canonical(outcome.detectors) == canonical(observedDefects);
              };
              EXPECT_TRUE(std::any_of(events[fault].outcomes.begin(), events[fault].outcomes.end(), outcomeMatches));
            }
            if (fidelity) {
              code.Readout(state, init, obs);
              const auto regs = code.DecodeLogicalRegisters(decoding, state, obs, init);
              EXPECT_DOUBLE_EQ(code.ComputeSampleFidelity(init, {{0}}, regs.at("MWPM")), 1.0);
            } else {
              const auto values = code.DecodeObservableExpectations(decoding, state, init, obs);
              EXPECT_DOUBLE_EQ(values.at("MWPM"), plus ? 1.0 : -1.0);
            }
          }
        }
        if (!fidelity) {
          // Canonical ideal terminal recovery is shared, even when matching has
          // no residual logical label. Native body-syndrome correction is outside this test.
          auto unlabeledEvents = events;
          for (auto& event : unlabeledEvents) {
            for (auto& outcome : event.outcomes) {
              outcome.observables.clear();
            }
          }
          Decoding uninformative({"MWPM", "NATIVE"});
          uninformative.Initialize(unlabeledEvents, noise);
          auto state = code.Initial(init);
          code.FaultBody(state, TestEncodingReadoutRegressionsDataFault(noise, 0, (axis == 'X') ? 'Z' : 'X'), noise);
          const auto values = code.DecodeObservableExpectations(uninformative, state, init, obs);
          EXPECT_DOUBLE_EQ(values.at("NATIVE"), plus ? 1.0 : -1.0);
          EXPECT_DOUBLE_EQ(values.at("MWPM"), plus ? 1.0 : -1.0);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Late data/ancilla faults are calibrated after recovery, even with no body detector.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneMwpmLateGateFaultUsesRecoveredCalibration) {
  ApplyTestPathRedirects();
  for (const std::string rounds : {"1|1", "1|3"}) {
    for (const char axis : {'X', 'Y', 'Z'}) {
      for (const bool plus : {false, true}) {
        SCOPED_TRACE(rounds + axis + (plus ? "+" : "-"));
        Noise noise("Depolarizing[GateLevel(1)]", {1e-5, 1e-3, 3});
        const PauliEigenstate init{{{0}, {axis, plus}}};
        const PauliOperator obs{false, {{{0}, axis}}};
        Encoding wrapper("SteaneCode(" + rounds + ")", "StabilizerState");
        wrapper().Initialize(
            {{"late-fault", {{{"I", {{0}}}}}}},
            {{init, {{obs, "late-fault"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        noise.localization().Initialize(wrapper, noise);
        ReadoutProbe<SteaneCode> code(rounds);
        code.Initialize(
            {{"late-fault", {{{"I", {{0}}}}}}},
            {{init, {{obs, "late-fault"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
        std::optional<std::size_t> lateSite;
        for (std::size_t site = 0; site < schedule.size(); ++site) {
          if (schedule[site].first.qubits == std::vector<QubitCoordinates>{{5, 0}, {10, 0}}) {
            lateSite = site;
          }
        }
        ASSERT_TRUE(lateSite.has_value());
        const auto& location = schedule[*lateSite].first;
        if (rounds == "1|1") {
          EXPECT_EQ(location.cycleIndex, 13U);  // Saved GateLevel(1) counterexample.
        }
        std::vector<SampledFaultConfiguration> faults;
        std::vector<FaultEvent> events;
        for (const char data : {'I', 'X', 'Y', 'Z'}) {
          for (const char ancilla : {'I', 'X', 'Y', 'Z'}) {
            if (data == 'I' && ancilla == 'I') {
              continue;
            }
            const auto label = std::string(1, data) + "|" + ancilla;
            SCOPED_TRACE(label);
            SampledFaultConfiguration fault;
            fault[location.cycleIndex].second = {{*lateSite}, {GetSerializedFaultOperationLabelIndexMap().at(label)}};
            const auto outcomes = code.ComputeFaultConfigurationOutcomes(fault, noise, init, obs);
            ASSERT_FALSE(outcomes.empty());
            double mass = 0.0;
            for (const auto& outcome : outcomes) {
              mass += outcome.probability;
              if (label == "X|Z") {
                EXPECT_TRUE(outcome.detectors.empty());
              }
              EXPECT_TRUE(outcome.observables.empty());
            }
            EXPECT_NEAR(mass, 1.0, 1e-12);
            faults.push_back(fault);
            events.push_back({label, location, outcomes});
          }
        }
        Decoding decoding({"MWPM", "NATIVE"});
        decoding.Initialize(code.ComputeFaultOutcomes(noise, init, obs), noise);
        for (std::size_t index = 0; index < faults.size(); ++index) {
          SCOPED_TRACE(events[index].faultOperationType);
          auto state = code.Initial(init);
          state.ReseedMeasurementRNG(48009000100004ULL);
          code.FaultBody(state, faults[index], noise);
          if (events[index].faultOperationType == "X|Z") {
            EXPECT_TRUE(code.Defects(state).empty());
          }
          const auto values = code.DecodeObservableExpectations(decoding, state, init, obs);
          EXPECT_DOUBLE_EQ(values.at("MWPM"), plus ? 1.0 : -1.0);
          EXPECT_DOUBLE_EQ(values.at("NATIVE"), plus ? 1.0 : -1.0);
        }

        // A Clifford fault is a coherent superposition of correctable Paulis:
        // calibration must enumerate terminal syndrome branches. Rounding a fractional
        // raw logical expectation would misclassify the residual error.
        SampledFaultConfiguration clifford;
        clifford[location.cycleIndex].second = {{*lateSite}, {GetSerializedFaultOperationLabelIndexMap().at("H|I")}};
        const auto cliffordOutcomes = code.ComputeFaultConfigurationOutcomes(clifford, noise, init, obs);
        ASSERT_FALSE(cliffordOutcomes.empty());
        double cliffordMass = 0.0;
        for (const auto& outcome : cliffordOutcomes) {
          // Different syndrome histories may remain distinct detector classes.
          cliffordMass += outcome.probability;
          EXPECT_TRUE(outcome.observables.empty());
        }
        EXPECT_NEAR(cliffordMass, 1.0, 1e-12);
        auto cliffordState = code.Initial(init);
        code.FaultBody(cliffordState, clifford, noise);
        EXPECT_DOUBLE_EQ(
            code.DecodeObservableExpectations(decoding, cliffordState, init, obs).at("MWPM"), plus ? 1.0 : -1.0);

        // A genuine undetectable logical Pauli must remain a failure after ideal recovery;
        // the prepared sign cannot replace the observed logical outcome.
        auto logicalError = code.Initial(init);
        code.Body(logicalError);
        for (std::uint16_t q = 0; q < 7; ++q) {
          logicalError().Evolve(CircuitLayout{{{(axis == 'X') ? "Z" : "X", {{q, 0}}}}});
        }
        const auto failed = code.DecodeObservableExpectations(decoding, logicalError, init, obs);
        EXPECT_DOUBLE_EQ(failed.at("MWPM"), plus ? -1.0 : 1.0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Cleared fault tables rebuild with recovered logical labels.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneClearedCalibrationRebuildsRecoveredLabels) {
  ApplyTestPathRedirects();

  ////////////////////////////////////////////////////////////
  /// @brief Restores the caller's cache-reset flag after the regression fixture.
  ////////////////////////////////////////////////////////////
  struct RestoreResetFlag {
      ////////////////////////////////////////////////////////////
      /// @brief Cache-reset policy saved before entering the fixture.
      ////////////////////////////////////////////////////////////
      bool saved;

      ////////////////////////////////////////////////////////////
      /// @brief Restores the saved cache-reset policy on scope exit.
      ////////////////////////////////////////////////////////////
      ~RestoreResetFlag() {
        RESET_CACHE = saved;
      }
  } restore{RESET_CACHE};
  RESET_CACHE = false;
  Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
  const PauliEigenstate init{{{0}, {'Z', true}}};
  const PauliOperator obs{false, {{{0}, 'Z'}}};
  Encoding wrapper("SteaneCode(1|1)", "StabilizerState");
  wrapper().Initialize(
      {{"cache-policy", {{{"I", {{0}}}}}}}, {{init, {{obs, "cache-policy"}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(wrapper, noise);
  const auto& code = dynamic_cast<const ErrorCorrectionCodeBase&>(wrapper());
  // Clear a stale raw-parity table before creating a fresh encoding.
  auto stale = code.GetFaultOutcomes(noise, "cache-policy");
  ASSERT_FALSE(stale.empty());
  for (auto& event : stale) {
    for (auto& outcome : event.outcomes) {
      outcome.observables = {{{0}, {'X'}}};
    }
  }
  const auto path = BuildFaultOutcomeCachePath(code, noise, "cache-policy", init, obs);
  ReadoutProbe<SteaneCode>::SaveFaultOutcomes(path, stale);
  ASSERT_TRUE(std::filesystem::remove(path));
  std::filesystem::remove(path.string() + ".model");
  ReadoutProbe<SteaneCode> fresh("1|1");
  fresh.Initialize(
      {{"cache-policy", {{{"I", {{0}}}}}}}, {{init, {{obs, "cache-policy"}}}}, noise, false, false, "StabilizerState");
  const auto regenerated = fresh.GetFaultOutcomes(noise, "cache-policy");
  ASSERT_FALSE(regenerated.empty());
  for (const auto& event : regenerated) {
    for (const auto& outcome : event.outcomes) {
      EXPECT_TRUE(outcome.observables.empty());
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Dense and frame-factored coherent readouts agree without converting expectations to bits.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneMwpmRecoveredCoherentExpectationMatchesDense) {
  ApplyTestPathRedirects();
  const PauliEigenstate init{{{0}, {'X', true}}};
  const PauliOperator obs{false, {{{0}, 'X'}}};
  for (const std::string rounds : {"1|1", "1|3"}) {
    std::vector<double> expectations;
    for (const std::string backend : {"StateVector", "FrameFactoredStateVector"}) {
      SCOPED_TRACE(rounds + backend);
      Noise noise("Unitary(Z)[CodeCapacity]", {0.03, 0.03, 1});
      Encoding wrapper("SteaneCode(" + rounds + ")", backend);
      wrapper().Initialize(
          {{"coherent-recovery", {{{"I", {{0}}}}}}},
          {{init, {{obs, "coherent-recovery"}}}},
          noise,
          false,
          false,
          backend);
      noise.localization().Initialize(wrapper, noise);
      noise.localization().UpdateNoiseParameter(0.03, 0);
      noise.localization().ConstructNoiseMap(wrapper, noise);
      ReadoutProbe<SteaneCode> code(rounds, backend);
      code.Initialize(
          {{"coherent-recovery", {{{"I", {{0}}}}}}},
          {{init, {{obs, "coherent-recovery"}}}},
          noise,
          false,
          false,
          backend);
      auto state = code.Initial(init);
      // Match the same syndrome trajectory in the independent dense and frame backends.
      state().BeginConditionedMeasurements(std::vector<std::int8_t>(64, 1));
      code.FaultBody(state, {}, noise);
      state().EndConditionedMeasurements();
      ASSERT_TRUE(code.Defects(state).empty());
      Decoding decoding({"MWPM", "NATIVE"});
      decoding.Initialize(code.ComputeFaultOutcomes(noise, init, obs), noise);
      const auto values = code.DecodeObservableExpectations(decoding, state, init, obs);
      EXPECT_NEAR(values.at("MWPM"), values.at("NATIVE"), 1e-12);
      EXPECT_GT(values.at("MWPM"), 0.0);
      EXPECT_LT(values.at("MWPM"), 1.0 - 1e-8);
      expectations.push_back(values.at("MWPM"));
    }
    EXPECT_NEAR(expectations[0], expectations[1], 1e-10);
  }
}

////////////////////////////////////////////////////////////
/// @brief Matching still corrects a calibrated residual; it is not an alias for native recovery.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneMwpmAppliesResidualParityAfterTerminalRecovery) {
  ApplyTestPathRedirects();
  for (const char axis : {'X', 'Y', 'Z'}) {
    SCOPED_TRACE(axis);
    const char error = ((axis == 'X') ? 'Z' : 'X');
    const PauliEigenstate init{{{0}, {axis, true}}};
    const PauliOperator obs{false, {{{0}, axis}}};
    Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
    Encoding wrapper("SteaneCode(1|1)", "StabilizerState");
    wrapper().Initialize(
        {{"residual", {{{"I", {{0}}}}}}}, {{init, {{obs, "residual"}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(wrapper, noise);
    ReadoutProbe<SteaneCode> code("1|1");
    code.Initialize(
        {{"residual", {{{"I", {{0}}}}}}}, {{init, {{obs, "residual"}}}}, noise, false, false, "StabilizerState");
    auto faults = TestEncodingReadoutRegressionsDataFault(noise, 0, error);
    const auto second = TestEncodingReadoutRegressionsDataFault(noise, 1, error);
    faults[0].second.first.push_back(second.at(0).second.first.front());
    faults[0].second.second.push_back(second.at(0).second.second.front());
    const auto outcomes = code.ComputeFaultConfigurationOutcomes(faults, noise, init, obs);
    ASSERT_FALSE(outcomes.empty());
    for (const auto& outcome : outcomes) {
      EXPECT_FALSE(outcome.detectors.empty());
      EXPECT_FALSE(outcome.observables.empty());
    }
    // Deliberately label a complete-support model with this compound residual.
    // This fixture tests parity composition without assuming two-fault correction.
    auto model = code.ComputeFaultOutcomes(noise, init, obs);
    for (auto& event : model) {
      for (auto& outcome : event.outcomes) {
        outcome.observables = outcomes.front().observables;
      }
    }
    Decoding decoding({"MWPM", "NATIVE"});
    decoding.Initialize(model, noise);
    auto state = code.Initial(init);
    code.FaultBody(state, faults, noise);
    const auto values = code.DecodeObservableExpectations(decoding, state, init, obs);
    EXPECT_DOUBLE_EQ(values.at("NATIVE"), -1.0);
    EXPECT_DOUBLE_EQ(values.at("MWPM"), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Matching calibration uses the post-H readout axis and sign, including the Y sign reversal.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneMwpmLogicalGateReadoutContext) {
  for (char preparedAxis : {'X', 'Y', 'Z'}) {
    Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
    const PauliEigenstate init{{{0}, {preparedAxis, true}}};
    const char readoutAxis = ((preparedAxis == 'X') ? 'Z' : (preparedAxis == 'Z') ? 'X' : 'Y');
    const PauliOperator obs{false, {{{0}, readoutAxis}}};
    const CircuitLayout body{{{"H", {{0}}}}};
    Encoding wrapper("SteaneCode(1|1)", "StabilizerState");
    wrapper().Initialize(
        {{"matching-H", body}}, {{init, {{obs, "matching-H"}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(wrapper, noise);
    ReadoutProbe<SteaneCode> code("1|1");
    code.Initialize({{"matching-H", body}}, {{init, {{obs, "matching-H"}}}}, noise, false, false, "StabilizerState");
    std::vector<FaultEvent> events;
    for (std::uint16_t q = 0; q < 7; ++q) {
      for (char p : {'X', 'Y', 'Z'}) {
        const auto faults = TestEncodingReadoutRegressionsDataFault(noise, q, p);
        const auto site = faults.at(0).second.first.front();
        events.push_back(
            {std::string(1, p),
             noise.localization().GetEncodedLocalizedSchedule()[site].first,
             code.ComputeFaultConfigurationOutcomes(faults, noise, init, obs)});
      }
    }
    Decoding decoding({"MWPM"});
    decoding.Initialize(events, noise);
    for (std::uint16_t q = 0; q < 7; ++q) {
      for (char p : {'X', 'Y', 'Z'}) {
        SCOPED_TRACE(std::string(1, preparedAxis) + std::to_string(q) + p);
        auto state = code.Initial(init);
        code.FaultBody(state, TestEncodingReadoutRegressionsDataFault(noise, q, p), noise);
        EXPECT_DOUBLE_EQ(
            code.DecodeObservableExpectations(decoding, state, init, obs).at("MWPM"),
            (preparedAxis == 'Y') ? -1.0 : 1.0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Repeated syndrome rounds and noisy readout retain decoder parity under data and measurement faults.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneRepeatedRoundsNoisyReadout) {
  for (char axis : {'X', 'Y', 'Z'}) {
    Noise noise("Depolarizing[CircuitLevel]", {1e-5, 1e-3, 3});
    const PauliEigenstate init{{{0}, {axis, true}}};
    const PauliOperator obs{false, {{{0}, axis}}};
    const CircuitLayout body{{{"I", {{0}}}}, {{SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis), {{0}}}}};
    Encoding wrapper("SteaneCode(1|3)", "StabilizerState");
    wrapper().Initialize(
        {{"repeated-readout", body}}, {{init, {{obs, "repeated-readout"}}}}, noise, false, true, "StabilizerState");
    noise.localization().Initialize(wrapper, noise);
    ReadoutProbe<SteaneCode> code("1|3");
    code.Initialize(
        {{"repeated-readout", body}}, {{init, {{obs, "repeated-readout"}}}}, noise, false, true, "StabilizerState");
    std::vector<SampledFaultConfiguration> faults;
    for (std::uint16_t q = 0; q < 7; ++q) {
      for (char p : {'X', 'Y', 'Z'}) {
        faults.push_back(TestEncodingReadoutRegressionsDataFault(noise, q, p));
      }
    }
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    for (std::size_t site = 0; site < schedule.size(); ++site) {
      const auto& location = schedule[site].first;
      if (location.operationType == "MZ" && location.qubits.front().front() >= 7) {
        SampledFaultConfiguration fault;
        auto& slots = fault[location.cycleIndex];
        auto& slot =
            ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::before) ? slots.first
                                                                                                      : slots.second);
        slot = {{site}, {GetSerializedFaultOperationLabelIndexMap().at("X")}};
        faults.push_back(std::move(fault));
        break;
      }
    }
    ASSERT_EQ(faults.size(), 22U);
    const auto events = code.ComputeFaultOutcomes(noise, init, obs);
    Decoding decoding({"MWPM", "NATIVE"});
    decoding.Initialize(events, noise);
    for (std::size_t i = 0; i < faults.size(); ++i) {
      for (std::uint64_t seed = 0; seed < 4; ++seed) {
        SCOPED_TRACE(std::string(1, axis) + std::to_string(i) + ":" + std::to_string(seed));
        auto state = code.Initial(init);
        state.ReseedMeasurementRNG(seed);
        code.FaultBody(state, faults[i], noise);
        const auto values = code.DecodeLogicalRegisters(decoding, state, obs, init);
        EXPECT_EQ(values.at("NATIVE").at({0}), 1);
        EXPECT_EQ(values.at("MWPM").at({0}), 1);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Conflicting single-fault logical labels fall back to weighted matching, independent of input order and
/// diagnostics.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, AmbiguousHyperedgeUsesMatching) {
  const std::vector<Detector> defects{Detector{{{0, 0}, {0}}}, Detector{{{1, 0}, {0}}}, Detector{{{2, 0}, {0}}}};
  Noise noise("Depolarizing[GateLevel]", {0.001, 0.01, 2});
  Encoding encoding("None", "StabilizerState");
  const PauliEigenstate init{{{0}, {'Z', true}}};
  const PauliOperator obs{false, {{{0}, 'Z'}}};
  encoding().Initialize(
      {{"ambiguous", {{{"I", {{0}}}}}}}, {{init, {{obs, "ambiguous"}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  const auto location = noise.localization().GetEncodedLocalizedSchedule().front().first;
  FaultEvent event{"X", location, {{0.01, defects, {{{0}, {'Z'}}}, 0}, {0.99, defects, {}, 1}}};
  const FaultEvent y{"Y", location, {{1.0, {}, {}}}}, z{"Z", location, {{1.0, {}, {}}}};
  for (bool reversed : {false, true}) {
    if (reversed) {
      std::reverse(event.outcomes.begin(), event.outcomes.end());
    }
    Decoding decoding({"MWPM"});
    decoding.Initialize({event, y, z}, noise);
    const auto result = decoding.Decode(defects);
    EXPECT_TRUE(result.at("MWPM").empty());
    std::map<std::string, DecoderDiagnostic> diagnostics;
    decoding.SetDiagnosticOutput(&diagnostics);
    EXPECT_EQ(decoding.Decode(defects), result);
    Decoding copy(decoding);
    EXPECT_EQ(copy.Decode(defects), result);
  }
}

////////////////////////////////////////////////////////////
/// @brief Noisy preparation is executed once, with identical calibration and runtime detector identities.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneNoisyPreparationCalibrationMatchesExecution) {
  Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
  const PauliEigenstate init{{{0}, {'Z', true}}};
  const PauliOperator obs{false, {{{0}, 'Z'}}};
  const auto setup = [&](auto& code) {
    code.Initialize(
        {{"noisy-init", {{{"RZ", {{0}}}}, {{"I", {{0}}}}}}},
        {{init, {{obs, "noisy-init"}}}},
        noise,
        true,
        false,
        "StabilizerState");
  };
  Encoding wrapper("SteaneCode(1|1)", "StabilizerState");
  setup(wrapper());
  noise.localization().Initialize(wrapper, noise);
  ReadoutProbe<SteaneCode> code("1|1");
  setup(code);
  const auto parity = [](const auto& detectors) {
    std::set<std::string> keys;
    for (const auto& detector : detectors) {
      const auto key = FaultOutcomeDetectorKey(detector);
      if (!keys.insert(key).second) {
        keys.erase(key);
      }
    }
    return keys;
  };
  for (std::uint16_t q = 0; q < 7; ++q) {
    for (char p : {'X', 'Y', 'Z'}) {
      SCOPED_TRACE(std::to_string(q) + p);
      const auto fault = TestEncodingReadoutRegressionsDataFault(noise, q, p);
      const auto outcomes = code.ComputeFaultConfigurationOutcomes(fault, noise, init, obs);
      for (std::uint64_t seed = 0; seed < 4; ++seed) {
        Simulator state("StabilizerState", 11);
        state.ReseedMeasurementRNG(seed);
        code.FaultBody(state, fault, noise);
        const auto defects = parity(code.Defects(state));
        EXPECT_TRUE(std::any_of(outcomes.begin(), outcomes.end(), [&](const auto& outcome) {
          return parity(outcome.detectors) == defects;
        }));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Native physical recovery is conjugated through the fidelity inverse after a logical H.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneNativeFidelityTransportsCorrectionThroughInverse) {
  for (char axis : {'X', 'Y', 'Z'}) {
    for (bool plus : {false, true}) {
      Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
      const PauliEigenstate init{{{0}, {axis, plus}}};
      const PauliOperator fidelity{false, {}};
      Encoding encoding("SteaneCode(1|1)", "StabilizerState");
      encoding().Initialize(
          {{"native-H", {{{"H", {{0}}}}, {{"I", {{0}}}}}}},
          {{init, {{fidelity, "native-H"}}}},
          noise,
          false,
          false,
          "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      Decoding decoding({"NATIVE"});
      for (std::uint16_t q = 0; q < 7; ++q) {
        for (char p : {'X', 'Y', 'Z'}) {
          SCOPED_TRACE(std::string(1, axis) + (plus ? "+" : "-") + std::to_string(q) + p);
          const auto trace = encoding().TraceFaultConfiguration(
              "native-H", TestEncodingReadoutRegressionsDataFault(noise, q, p), noise, decoding, "StabilizerState", 42);
          EXPECT_DOUBLE_EQ(trace.expectations.at("NATIVE"), 1.0);
        }
      }
    }
  }
}

/// @brief Protected faults retain every memory eigenstate under both repetition decoders.
TEST(EncodingReadoutRegression, RepetitionProtectedDataFaults) {
  for (int distance : {3, 5}) {
    for (char checks : {'X', 'Z'}) {
      for (char axis : {'X', 'Y', 'Z'}) {
        for (char sign : {'+', '-'}) {
          const std::string id = std::string("Memory(") + sign + axis + ")";
          const std::string code = std::string("RepetitionCode(") + checks + "|" + std::to_string(distance) + ")";
          SCOPED_TRACE(code + id);
          const std::string noiseName =
              std::string("Depolarizing(") + ((checks == 'X') ? 'Z' : 'X') + ")[CodeCapacity]";
          Circuit circuit(id, noiseName, {.001, .001, 1}, "ChannelInfidelity(WRST)", code, {"Native", "MWPM"});
          auto& noise = circuit().noise;
          noise.localization().UpdateNoiseParameter(.001, 0);
          for (std::uint16_t q = 0; q < distance; ++q) {
            const auto first = TestEncodingReadoutRegressionsDataFault(noise, q, (checks == 'X') ? 'Z' : 'X');
            std::vector<SampledFaultConfiguration> configurations{first};
            if (distance == 5) {
              for (std::uint16_t r = q + 1; r < distance; ++r) {
                auto pair = first;
                const auto second = TestEncodingReadoutRegressionsDataFault(noise, r, (checks == 'X') ? 'Z' : 'X');
                for (const auto& [cycle, slots] : second) {
                  pair[cycle].second.first.insert(
                      pair[cycle].second.first.end(), slots.second.first.begin(), slots.second.first.end());
                  pair[cycle].second.second.insert(
                      pair[cycle].second.second.end(), slots.second.second.begin(), slots.second.second.end());
                }
                configurations.push_back(std::move(pair));
              }
            }
            for (const auto& faults : configurations) {
              const auto trace = circuit().encoding().TraceFaultConfiguration(
                  id, faults, noise, circuit().decoding, "StabilizerState", 42);
              EXPECT_DOUBLE_EQ(trace.expectations.at("NATIVE"), 1.0) << q;
              EXPECT_DOUBLE_EQ(trace.expectations.at("MWPM"), 1.0) << q;
            }
          }
        }
      }
    }
  }
}

/// @brief Aggregate memory initializes its deferred matching readout contexts.
TEST(EncodingReadoutRegression, RepetitionAggregateMemoryContexts) {
  for (char checks : {'X', 'Z'}) {
    for (const std::string id : {"Memory(AVG)", "Memory(WRST)"}) {
      Circuit circuit(
          id,
          "Depolarizing[CodeCapacity]",
          {.001, .001, 1},
          "ChannelInfidelity(WRST)",
          std::string("RepetitionCode(") + checks + "|3)",
          {"Native", "MWPM"});
      circuit().noise.localization().UpdateNoiseParameter(.001, 0);
      EXPECT_NO_THROW(circuit().encoding().Run(circuit().noise, circuit().decoding, "StabilizerState"));
    }
  }
}

/// @brief Terminal protected faults are corrected before undoing a logical phase gate.
TEST(EncodingReadoutRegression, RepetitionFidelityInverseAndTerminalRecovery) {
  for (char checks : {'X', 'Z'}) {
    for (char axis : {'X', 'Y', 'Z'}) {
      for (const std::string gate : {"I", "S", "St"}) {
        Noise noise("Depolarizing[CircuitLevel(0)]", {.001, .001, 1});
        const PauliEigenstate init{{{0}, {axis, true}}};
        Encoding encoding(std::string("RepetitionCode(") + checks + "|3)");
        encoding().Initialize(
            {{"terminal", {{{gate, {{0}}}}, {{"I", {{0}}}}}}},
            {{init, {{{false, {}}, "terminal"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        noise.localization().Initialize(encoding, noise);
        noise.localization().UpdateNoiseParameter(.001, 0);
        Decoding decoding({"Native"});
        const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
        for (std::uint16_t q = 0; q < 3; ++q) {
          std::optional<std::size_t> last;
          for (std::size_t site = 0; site < schedule.size(); ++site) {
            if (schedule[site].first.qubits == std::vector<QubitCoordinates>{{q, 0}}) {
              last = site;
            }
          }
          ASSERT_TRUE(last.has_value());
          const auto cycle = schedule[*last].first.cycleIndex;
          const auto indices = noise.localization().GetEncodedLocalizedScheduleIndices(cycle);
          const bool pre = (std::find(indices.first.begin(), indices.first.end(), *last) != indices.first.end());
          SampledFaultConfiguration faults;
          auto& slot = (pre ? faults[cycle].first : faults[cycle].second);
          slot = {{*last}, {GetSerializedFaultOperationLabelIndexMap().at((checks == 'X') ? "Z" : "X")}};
          SCOPED_TRACE(std::string(1, checks) + axis + gate + std::to_string(q));
          const auto trace =
              encoding().TraceFaultConfiguration("terminal", faults, noise, decoding, "StabilizerState", 42);
          EXPECT_DOUBLE_EQ(trace.expectations.at("NATIVE"), 1.0);
        }
      }
    }
  }
}

/// @brief Exact terminal recovery agrees across dense/frame backends and retains unprotected logical faults.
TEST(EncodingReadoutRegression, RepetitionRecoveredExpectationBackends) {
  for (char checks : {'X', 'Z'}) {
    std::vector<double> expectations;
    const char axis = 'Z';
    const PauliEigenstate init{{{0}, {axis, true}}};
    const PauliOperator obs{false, {{{0}, axis}}};
    for (const std::string backend : {"StateVector", "FrameFactoredStateVector"}) {
      const std::string args = std::string(1, checks) + "|3";
      SCOPED_TRACE(args + backend);
      Noise noise(std::string("Unitary(") + ((checks == 'X') ? 'Z' : 'X') + ")[CodeCapacity]", {.03, .03, 1});
      Encoding wrapper("RepetitionCode(" + args + ")", backend);
      wrapper().Initialize(
          {{"coherent-repetition", {{{"I", {{0}}}}}}},
          {{init, {{obs, "coherent-repetition"}}}},
          noise,
          false,
          false,
          backend);
      noise.localization().Initialize(wrapper, noise);
      noise.localization().UpdateNoiseParameter(.03, 0);
      noise.localization().ConstructNoiseMap(wrapper, noise);
      ReadoutProbe<RepetitionCode> code(args, backend);
      code.Initialize(
          {{"coherent-repetition", {{{"I", {{0}}}}}}},
          {{init, {{obs, "coherent-repetition"}}}},
          noise,
          false,
          false,
          backend);
      auto state = code.Initial(init);
      state().BeginConditionedMeasurements(std::vector<std::int8_t>(64, 1));
      code.FaultBody(state, {}, noise);
      state().EndConditionedMeasurements();
      Decoding decoding({"NATIVE", "MWPM"});
      decoding.Initialize(code.ComputeFaultOutcomes(noise, init, obs), noise);
      const auto values = code.DecodeObservableExpectations(decoding, state, init, obs);
      EXPECT_NEAR(values.at("NATIVE"), values.at("MWPM"), 1e-12);
      EXPECT_GT(values.at("NATIVE"), 0.0);
      EXPECT_LT(values.at("NATIVE"), 1.0 - 1e-8);
      expectations.push_back(values.at("NATIVE"));

      const PauliEigenstate unprotectedInit{{{0}, {'X', true}}};
      const PauliOperator unprotectedObs{false, {{{0}, 'X'}}};
      auto unprotected = code.EncodeState(unprotectedInit, noise, backend);
      code.Body(unprotected);
      unprotected().Evolve(CircuitLayout{{{std::string(1, checks), {{0, 0}}}}});
      Decoding native({"NATIVE"});
      EXPECT_NEAR(
          code.DecodeObservableExpectations(native, unprotected, unprotectedInit, unprotectedObs).at("NATIVE"),
          -1.0,
          1e-12);
    }
    EXPECT_NEAR(expectations[0], expectations[1], 1e-10);
  }
}

/// @brief Matching residuals use logical coordinates and an anticommuting label for every readout axis.
TEST(EncodingReadoutRegression, RepetitionMatchingResidualParity) {
  for (char checks : {'X', 'Z'}) {
    for (char axis : {'Y', 'Z'}) {
      Noise noise("Depolarizing[CodeCapacity]", {.001, .001, 1});
      const PauliEigenstate init{{{0, 0}, {axis, true}}};
      const PauliOperator obs{false, {{{0, 0}, axis}}};
      const CircuitLayout body{{{"I", {{0, 0}}}}};
      const std::string args = std::string(1, checks) + "|3";
      Encoding wrapper("RepetitionCode(" + args + ")");
      wrapper().Initialize({{"residual", body}}, {{init, {{obs, "residual"}}}}, noise, false, false, "StabilizerState");
      noise.localization().Initialize(wrapper, noise);
      ReadoutProbe<RepetitionCode> code(args);
      code.Initialize({{"residual", body}}, {{init, {{obs, "residual"}}}}, noise, false, false, "StabilizerState");
      auto faults = TestEncodingReadoutRegressionsDataFault(noise, 0, (checks == 'X') ? 'Z' : 'X');
      const auto second = TestEncodingReadoutRegressionsDataFault(noise, 1, (checks == 'X') ? 'Z' : 'X');
      faults[0].second.first.push_back(second.at(0).second.first.front());
      faults[0].second.second.push_back(second.at(0).second.second.front());
      const auto outcomes = code.ComputeFaultConfigurationOutcomes(faults, noise, init, obs);
      ASSERT_FALSE(outcomes.empty());
      ASSERT_FALSE(outcomes.front().observables.empty());
      auto model = code.ComputeFaultOutcomes(noise, init, obs);
      // A synthetic residual on each event isolates parity composition from
      // the distance-three code's two-fault correction limit.
      for (auto& event : model) {
        for (auto& outcome : event.outcomes) {
          outcome.observables = outcomes.front().observables;
        }
      }
      Decoding decoding({"NATIVE", "MWPM"});
      decoding.Initialize(model, noise);
      auto state = code.Initial(init);
      code.FaultBody(state, faults, noise);
      const auto values = code.DecodeObservableExpectations(decoding, state, init, obs);
      EXPECT_DOUBLE_EQ(values.at("NATIVE"), -1.0);
      EXPECT_DOUBLE_EQ(values.at("MWPM"), 1.0);
    }
  }
}

/// @brief Mixed Pauli faults can share a repetition syndrome while having opposite logical effects.
TEST(EncodingReadoutRegression, RepetitionMixedNoiseSyndromeAmbiguity) {
  for (char checks : {'X', 'Z'}) {
    Noise noise("Depolarizing[CodeCapacity]", {.001, .001, 1});
    const PauliEigenstate init{{{0, 0}, {'Y', true}}};
    const PauliOperator obs{false, {{{0, 0}, 'Y'}}};
    Encoding encoding(std::string("RepetitionCode(") + checks + "|3)");
    encoding().Initialize(
        {{"ambiguity", {{{"I", {{0, 0}}}}}}}, {{init, {{obs, "ambiguity"}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    auto& code = dynamic_cast<RepetitionCode&>(encoding());
    const auto protectedOutcomes = code.ComputeFaultConfigurationOutcomes(
        TestEncodingReadoutRegressionsDataFault(noise, 0, (checks == 'X') ? 'Z' : 'X'), noise, init, obs);
    const auto mixedOutcomes = code.ComputeFaultConfigurationOutcomes(
        TestEncodingReadoutRegressionsDataFault(noise, 0, 'Y'), noise, init, obs);
    ASSERT_EQ(protectedOutcomes.size(), 1U);
    ASSERT_EQ(mixedOutcomes.size(), 1U);
    EXPECT_EQ(protectedOutcomes.front().detectors, mixedOutcomes.front().detectors);
    EXPECT_TRUE(protectedOutcomes.front().observables.empty());
    EXPECT_FALSE(mixedOutcomes.front().observables.empty());
  }
}

/// @brief All distance-three Pauli patterns match an independent majority/parity oracle.
TEST(EncodingReadoutRegression, RepetitionTerminalRecoveryPauliOracle) {
  for (char checks : {'X', 'Z'}) {
    for (char axis : {'X', 'Y', 'Z'}) {
      for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
        Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
        const PauliEigenstate init{{{0}, {axis, true}}};
        const PauliOperator obs{false, {{{0}, axis}}}, fid{false, {}};
        const CircuitLayout body{{{"I", {{0}}}}};
        const std::string args = std::string(1, checks) + "|3";
        ReadoutProbe<RepetitionCode> analytical(args, backend);
        ReadoutProbe<RepetitionCode> sampled(args, backend);
        analytical.Initialize({{"oracle", body}}, {{init, {{obs, "oracle"}}}}, noise, false, false, backend);
        sampled.Initialize({{"oracle", body}}, {{init, {{fid, "oracle"}}}}, noise, false, false, backend);
        auto prepared = analytical.Initial(init);
        analytical.Body(prepared);
        Decoding native({"NATIVE"});
        for (unsigned mask = 0; mask < 64; ++mask) {
          SCOPED_TRACE(args + axis + backend + std::to_string(mask));
          auto state = prepared;
          unsigned protectedCount = 0;
          unsigned unprotectedCount = 0;
          for (unsigned q = 0; q < 3; ++q) {
            const char letter = "IXYZ"[(mask >> (2 * q)) & 3];
            protectedCount += (letter == 'Y' || letter == ((checks == 'X') ? 'Z' : 'X'));
            unprotectedCount += (letter == 'Y' || letter == checks);
            if (letter != 'I') {
              state().Evolve(CircuitLayout{{{std::string(1, letter), {{static_cast<std::uint16_t>(q), 0}}}}});
            }
          }
          const bool flip = ((axis != 'X') && protectedCount > 1) ^ ((axis != 'Z') && (unprotectedCount % 2));
          const double expected = (flip ? -1.0 : 1.0);
          EXPECT_NEAR(analytical.DecodeObservableExpectations(native, state, init, obs).at("NATIVE"), expected, 1e-12);
          sampled.Readout(state, init, fid);
          EXPECT_EQ(sampled.DecodeLogicalRegisters(native, state, fid, init).at("NATIVE").at({0}), expected);
        }
      }
    }
  }
}
