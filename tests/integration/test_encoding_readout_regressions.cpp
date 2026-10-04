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
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/RotatedSurfaceCode.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <bit>
#include <fstream>
#include <gtest/gtest.h>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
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
      for (const auto& batch : this->encodedCircuit)
        state().Evolve(batch);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Execute the prepared ideal readout.
    ///
    /// @param state Simulator state used for the operation.
    /// @param init Logical input eigenstate.
    /// @param obs Logical observable defining the readout.
    ////////////////////////////////////////////////////////////
    void Readout(Simulator& state, const PauliEigenstate& init, const PauliOperator& obs) {
      for (const auto& batch : this->encodedIdealObservableCircuits.at({init, obs}))
        state().Evolve(batch);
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
      for (const auto& batch : this->encodedCircuit)
        state().Evolve(batch, faults, noise);
    }
};

////////////////////////////////////////////////////////////
/// @brief Active support, not a calibration catalogue or probe eigenstate, selects error sectors.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, AsymmetricStructuralNoiseSupport) {
  ApplyTestPathRedirects();
  for (const auto& channel : {"Depolarizing(Z)", "Depolarizing", "Unitary(Z)", "Depolarizing(X)",
                            "Depolarizing(Y)", "Depolarizing(X:1|Y:0|Z:1000000000000)",
                            "ScaledComposition(1|Depolarizing(Z)|1|Depolarizing(X))"}) {
    SCOPED_TRACE(channel);
    Noise noise(std::string(channel) + "[GateLevel]", {1e-4, 1e-3, 2});
    Encoding wrapper("None", "StabilizerState");
    const CircuitLayout layout = {{{"I", {{0}}}}};
    const PauliEigenstate init{{{0}, {'Z', true}}};
    wrapper().Initialize({{"support", layout}}, {{init, {{{false, {{{0}, 'Z'}}}, "support"}}}},
                         noise, false, false, "StabilizerState");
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
    for (const char axis : types) correctable = std::min(correctable,
        static_cast<std::size_t>((code.GetCodeDistances().at(axis) - 1U) / 2U));
    EXPECT_EQ(correctable, (types == std::set<char>{'Z'} ? 2U : 0U));
    code.SetAsymmetricSupportFixture({{{"I", {{0}}}}, {{"H", {{0}}}}});
    const auto propagated = code.GetRelevantErrorTypes(noise, "support");
    EXPECT_TRUE(propagated.contains(std::string(channel) == "Depolarizing(X)" ? 'Z' : 'X'));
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
    if (std::popcount(errors) > 2) continue;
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
      if (!fidelity || std::string(family) == "ZCheck")
        EXPECT_NE(
            nativeScript.find(fidelity ? "Native recovery prediction" : "Terminal recovery marginal"),
            std::string::npos);
      else
        EXPECT_EQ(nativeScript.find("Native recovery prediction"), std::string::npos);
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
      auto measured = sampled.Initial(init), exact = analytical.Initial(init);
      const auto inject = [&](Simulator& state) {
        const auto coordinates = state().GetRegisteredQubits();
        for (std::uint16_t q = 0; q < 7; ++q) {
          const auto id = static_cast<std::uint64_t>(
              std::find(coordinates.begin(), coordinates.end(), QubitCoordinates{q, 0}) - coordinates.begin());
          if ((pattern >> (2 * q)) & 1U)
            state().X({id});
          if ((pattern >> (2 * q)) & 2U)
            state().Z({id});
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
/// memory retains its legacy readout. Verify actual registered support rather
/// than assuming both paths use the same coordinate representation.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SurfaceFidelityAxesPreservePhysicalRegister) {
  for (char axis : {'X', 'Y', 'Z'})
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
          if (seed == 0)
            for (const auto& batch : code.Layout(init, fid))
              for (const auto& layout : batch)
                for (const auto& cycle : layout)
                  for (const auto& [operation, targets] : cycle) {
                    EXPECT_NE(operation, "I");
                    for (const auto& target : targets)
                      EXPECT_NE(std::find(coordinates.begin(), coordinates.end(), target), coordinates.end());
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
  for (char axis : {'X', 'Y', 'Z'})
    for (bool plus : {false, true}) {
      const PauliEigenstate init{{{0}, {axis, plus}}};
      for (bool fidelity : {false, true}) {
        Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
        PauliOperator obs{!plus, {}};
        if (!fidelity)
          obs.second[{0}] = axis;
        else
          obs.first = false;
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
        for (std::uint16_t q = 0; q < 7; ++q)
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

////////////////////////////////////////////////////////////
/// @brief Actual Steane fault extraction and correlated matching preserve single-fault readout parity, with or without diagnostics.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneMwpmSinglePaulisAndDiagnostics) {
  ApplyTestPathRedirects();
  for (char axis : {'X', 'Y', 'Z'})
    for (bool plus : {false, true})
      for (bool fidelity : {false, true}) {
        SCOPED_TRACE(std::string(1, axis) + (plus ? "+" : "-") + (fidelity ? " fid" : " obs"));
        Noise noise("Depolarizing[CodeCapacity]", {1e-5, 1e-3, 3});
        const PauliEigenstate init{{{0}, {axis, plus}}};
        PauliOperator obs{false, {}};
        if (!fidelity)
          obs.second[{0}] = axis;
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
        for (std::uint16_t q = 0; q < 7; ++q)
          for (char pauli : {'X', 'Y', 'Z'}) {
            faults.push_back(TestEncodingReadoutRegressionsDataFault(noise, q, pauli));
            const auto index = faults.back().at(0).second.first.front();
            events.push_back(
                {std::string(1, pauli),
                 noise.localization().GetEncodedLocalizedSchedule().at(index).first,
                 code.ComputeFaultConfigurationOutcomes(faults.back(), noise, init, obs)});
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
                  if (!parity.insert(key).second)
                    parity.erase(key);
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
          // A model predicting no logical flips must not secretly receive native recovery.
          auto unlabeledEvents = events;
          for (auto& event : unlabeledEvents)
            for (auto& outcome : event.outcomes)
              outcome.observables.clear();
          Decoding uninformative({"MWPM", "NATIVE"});
          uninformative.Initialize(unlabeledEvents, noise);
          auto state = code.Initial(init);
          code.FaultBody(state, TestEncodingReadoutRegressionsDataFault(noise, 0, (axis == 'X') ? 'Z' : 'X'), noise);
          const auto values = code.DecodeObservableExpectations(uninformative, state, init, obs);
          EXPECT_DOUBLE_EQ(values.at("NATIVE"), plus ? 1.0 : -1.0);
          EXPECT_DOUBLE_EQ(values.at("MWPM"), plus ? -1.0 : 1.0);
        }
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
    for (std::uint16_t q = 0; q < 7; ++q)
      for (char p : {'X', 'Y', 'Z'}) {
        const auto faults = TestEncodingReadoutRegressionsDataFault(noise, q, p);
        const auto site = faults.at(0).second.first.front();
        events.push_back(
            {std::string(1, p),
             noise.localization().GetEncodedLocalizedSchedule()[site].first,
             code.ComputeFaultConfigurationOutcomes(faults, noise, init, obs)});
      }
    Decoding decoding({"MWPM"});
    decoding.Initialize(events, noise);
    for (std::uint16_t q = 0; q < 7; ++q)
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
    for (std::uint16_t q = 0; q < 7; ++q)
      for (char p : {'X', 'Y', 'Z'})
        faults.push_back(TestEncodingReadoutRegressionsDataFault(noise, q, p));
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
    for (std::size_t i = 0; i < faults.size(); ++i)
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

////////////////////////////////////////////////////////////
/// @brief Conflicting single-fault logical labels fall back to weighted matching, independent of input order and diagnostics.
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
    if (reversed)
      std::reverse(event.outcomes.begin(), event.outcomes.end());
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
      if (!keys.insert(key).second)
        keys.erase(key);
    }
    return keys;
  };
  for (std::uint16_t q = 0; q < 7; ++q)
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

////////////////////////////////////////////////////////////
/// @brief Native physical recovery is conjugated through the fidelity inverse after a logical H.
////////////////////////////////////////////////////////////
TEST(EncodingReadoutRegression, SteaneNativeFidelityTransportsCorrectionThroughInverse) {
  for (char axis : {'X', 'Y', 'Z'})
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
      for (std::uint16_t q = 0; q < 7; ++q)
        for (char p : {'X', 'Y', 'Z'}) {
          SCOPED_TRACE(std::string(1, axis) + (plus ? "+" : "-") + std::to_string(q) + p);
          const auto trace = encoding().TraceFaultConfiguration(
              "native-H", TestEncodingReadoutRegressionsDataFault(noise, q, p), noise, decoding, "StabilizerState", 42);
          EXPECT_DOUBLE_EQ(trace.expectations.at("NATIVE"), 1.0);
        }
    }
}
