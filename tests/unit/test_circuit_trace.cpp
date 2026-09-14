////////////////////////////////////////////////////////////
/// @file test_circuit_trace.cpp
/// @brief Seeded replay, execution recording, and circuit/decoder visualization tests.
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <visualization_test_theme.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Decoding/MWPM.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>
#include <Simulation/Visualization/Visualization.hpp>

#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Recording preserves seeded measurements and the final two-qubit state on every backend.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, RecordingPreservesSeededExecutionAndResetState) {
  const CircuitLayout layout = {{{"H", {{0}}}}, {{"CX", {{0}, {1}}}}, {{"MZ", {{0}, {1}}}}, {{"RX", {{0}}}}, {{"RY", {{1}}}}, {{"MX", {{0}}}}, {{"MY", {{1}}}}, {}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (std::uint64_t seed = 1; seed <= 12; ++seed) {
      SCOPED_TRACE(backend + "/" + std::to_string(seed));
      Simulator ordinary(backend, 2), recorded(backend, 2);
      ordinary().RegisterQubits({{0}, {1}});
      recorded().RegisterQubits({{0}, {1}});
      ordinary.ReseedMeasurementRNG(seed);
      recorded.ReseedMeasurementRNG(seed);
      SimulatorBase::ExecutionRecord record;
      recorded().SetExecutionRecord(&record);
      ordinary().Evolve(layout);
      recorded().Evolve(layout);
      EXPECT_EQ(ordinary().GetMeasurementRegister(), recorded().GetMeasurementRegister());
      EXPECT_EQ(ordinary().GetCycleIndex(), recorded().GetCycleIndex());
      EXPECT_EQ(record.firstCycle, 0U);
      EXPECT_EQ(record.endCycle, layout.size());
      ASSERT_GE(record.measurements.size(), 4U);
      for (const auto& measurement : record.measurements) {
        EXPECT_GT(measurement.probability, 0.0);
        EXPECT_LE(measurement.probability, 1.0);
        EXPECT_FALSE(measurement.conditioned);
      }
      for (const char first : std::string("IXYZ")) {
        for (const char second : std::string("IXYZ")) {
          const PauliOperator pauli{false, {{{0}, first}, {{1}, second}}};
          EXPECT_NEAR(ordinary().PeekPauliExpectation(pauli), recorded().PeekPauliExpectation(pauli), 1e-10);
        }
      }
    }
  }
  Simulator prefixed("StabilizerState", 1);
  prefixed().Evolve(CircuitLayout(3));
  SimulatorBase::ExecutionRecord later;
  prefixed().SetExecutionRecord(&later);
  prefixed().Evolve(CircuitLayout(2));
  EXPECT_EQ(later.firstCycle, 3U);
  EXPECT_EQ(later.endCycle, 5U);
}

////////////////////////////////////////////////////////////
/// @brief Diagnostic recording observes native conditioning without opening a second branch session.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, ConditioningRetainsPrecollapseProbabilityAndSign) {
  Simulator simulator("StabilizerState", 1);
  simulator().RegisterQubits({{0}});
  SimulatorBase::ExecutionRecord record;
  simulator().SetExecutionRecord(&record);
  simulator().BeginConditionedMeasurements({-1});
  simulator().Evolve(CircuitLayout{{{"H", {{0}}}}, {{"MZ", {{0}}}}});
  const auto branches = simulator().EndConditionedMeasurements();
  ASSERT_EQ(branches.size(), 1U);
  ASSERT_EQ(record.measurements.size(), 1U);
  EXPECT_EQ(record.measurements.front().eigenvalue, -1);
  EXPECT_DOUBLE_EQ(record.measurements.front().probability, 0.5);
  EXPECT_TRUE(record.measurements.front().conditioned);
  EXPECT_EQ(branches.front().measurementEigenvalue, -1);
}

////////////////////////////////////////////////////////////
/// @brief Fixed-fault execution accepts noiseless direct, mitigation, and QEC protocols without resampling faults.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, FixedFaultExecutionPreservesIdealAndExplicitInitialization) {
  ApplyTestPathRedirects();
  for (const std::string scheme : {"None", "CliNR(1|1)", "SteaneCode(1|1)", "RotatedSurfaceCode(3)"}) {
    for (const bool explicitPreparation : {false, true}) {
      SCOPED_TRACE(scheme + (explicitPreparation ? "/explicit" : "/cached"));
      const std::string identifier = explicitPreparation ? "CircuitTraceMemoryExplicit_n1" : "CircuitTraceMemoryCached_n1";
      CircuitLayout layout = {{{"I", {{0}}}}};
      if (explicitPreparation) {
        layout.insert(layout.begin(), {{"RZ", {{0}}}});
        layout.push_back({{"MZ", {{0}}}});
      }
      Noise noise("Unitary(Z)[GateLevel]", {0.0, 0.0, 1});
      Encoding encoding(scheme, "StabilizerState");
      const PauliEigenstate initial = {{{0}, {'Z', true}}};
      encoding().Initialize({{identifier, layout}}, {{initial, {{PauliOperator{false, {}}, identifier}}}}, noise, explicitPreparation, explicitPreparation, "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(0.0, 0);
      Decoding decoding({NATIVE_DECODER_IDENTIFIER});
      const auto description = encoding().DescribeCircuit(identifier, noise, "StabilizerState");
      EXPECT_FALSE(description.wires.empty());
      const auto trace = encoding().TraceFaultConfiguration(identifier, {}, noise, decoding, "StabilizerState", 42);
      ASSERT_TRUE(trace.accepted);
      ASSERT_TRUE(trace.expectations.contains(NATIVE_DECODER_IDENTIFIER));
      EXPECT_NEAR(trace.expectations.at(NATIVE_DECODER_IDENTIFIER), 1.0, 1e-12);
      EXPECT_FALSE(trace.execution.operations.empty());
      const auto repeated = encoding().TraceFaultConfiguration(identifier, {}, noise, decoding, "StabilizerState", 42);
      EXPECT_EQ(CircuitTrajectoryKey(trace), CircuitTrajectoryKey(repeated));
      for (std::uint64_t seed = 1; seed <= 12; ++seed) {
        const auto memory = encoding().TraceFaultConfiguration(identifier, {}, noise, decoding, "StabilizerState", seed);
        ASSERT_TRUE(memory.accepted);
        EXPECT_NEAR(memory.expectations.at(NATIVE_DECODER_IDENTIFIER), 1.0, 1e-12) << seed;
      }
      const auto ordinary = encoding().Run(noise, decoding, "StabilizerState");
      EXPECT_NEAR(ordinary.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(identifier).trialExpectation, 1.0, 1e-12);
      if (!explicitPreparation && (scheme == "CliNR(1|1)" || scheme == "RotatedSurfaceCode(3)")) {
        const auto directory = GetTestResultsPath() / "CircuitTraceProtocols" / encoding().GetEncodingIdentifier(true);
        ASSERT_NO_THROW(RenderConceptualCircuit(description, directory / "Conceptual", TEST_PLOT_DARK_MODE));
        ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory / "Execution", 1, 1, "TestFixture", "png", TEST_PLOT_DARK_MODE));
      }
      for (const auto& control : trace.controls) {
        EXPECT_LT(control.measurement, trace.execution.measurements.size());
        bool found = false;
        for (const auto& operation : trace.execution.operations) {
          if (operation.cycle != control.cycle || !operation.ideal) {
            continue;
          }
          for (const auto& qubit : operation.qubits) {
            if (control.correction.second.contains(qubit) && operation.label == std::string(1, control.correction.second.at(qubit))) {
              found = true;
            }
          }
        }
        EXPECT_TRUE(found);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Recorded reset outcomes agree with the surviving half of an entangled Bell pair.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, ResetRecordsFollowNativeEntangledCollapse) {
  for (const char basis : {'X', 'Y', 'Z'}) {
    for (std::uint64_t seed = 1; seed <= 32; ++seed) {
      SCOPED_TRACE(std::string(1, basis) + "/" + std::to_string(seed));
      Simulator state("StabilizerState", 2);
      state().RegisterQubits({{0}, {1}});
      state.ReseedMeasurementRNG(seed);
      SimulatorBase::ExecutionRecord record;
      state().SetExecutionRecord(&record);
      state().Evolve(CircuitLayout{{{"H", {{0}}}}, {{"CX", {{0}, {1}}}}, {{std::string("R") + basis, {{0}}}}, {{std::string("M") + basis, {{1}}}}});
      ASSERT_EQ(record.measurements.size(), 2U);
      EXPECT_TRUE(record.measurements[0].reset);
      EXPECT_EQ(record.measurements[0].basis, basis);
      EXPECT_DOUBLE_EQ(record.measurements[0].probability, 0.5);
      EXPECT_EQ(record.measurements[0].eigenvalue, (basis == 'Y' ? -1 : 1) * record.measurements[1].eigenvalue);
      EXPECT_DOUBLE_EQ(record.measurements[1].probability, 1.0);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Visible trajectories distinguish branch probabilities and rejection but ignore the seed.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, TrajectoryIdentityIncludesOutcomesAndIgnoresSeed) {
  CircuitExecutionTrace first;
  first.execution.measurements.push_back({2, {0}, 'Z', -1, 0.5, false, false});
  auto second = first;
  second.seed = 53;
  EXPECT_EQ(CircuitTrajectoryKey(first), CircuitTrajectoryKey(second));
  second.execution.measurements.front().probability = 1.0;
  EXPECT_NE(CircuitTrajectoryKey(first), CircuitTrajectoryKey(second));
  second = first;
  second.accepted = true;
  EXPECT_NE(CircuitTrajectoryKey(first), CircuitTrajectoryKey(second));
}

////////////////////////////////////////////////////////////
/// @brief Recording selected matching paths preserves ordinary logical parity, including boundaries.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, MatchingDiagnosticsPreserveOrdinaryDecoderDecision) {
  ApplyTestPathRedirects();
  Noise noise("Depolarizing", {0.01, 0.01, 1});
  const Detector first{{{0}, {0}}}, second{{{1}, {1}}};
  FaultEvent boundary, connecting;
  boundary.faultOperationType = "X";
  boundary.circuitLocation = {0, "I", {{0}}};
  boundary.outcomes.push_back({0.1, {first}, {{{0}, {'Z'}}}});
  connecting.faultOperationType = "X";
  connecting.circuitLocation = {0, "I", {{1}}};
  connecting.outcomes.push_back({0.1, {first, second}, {}});
  MWPM ordinary({boundary, connecting}, noise);
  MWPM traced(ordinary);
  for (const auto& syndrome : std::vector<std::vector<Detector>>{{}, {first}, {second}, {first, second}}) {
    DecoderDiagnostic diagnostic;
    EXPECT_EQ(ordinary.Decode(syndrome), traced.DecodeWithDiagnostics(syndrome, diagnostic));
    EXPECT_EQ(diagnostic.flips.size(), syndrome.size());
    EXPECT_FALSE(diagnostic.edges.empty());
    if (!syndrome.empty()) {
      EXPECT_TRUE(std::any_of(diagnostic.edges.begin(), diagnostic.edges.end(), [](const auto& edge) { return edge.selected; }));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A physical surface-code fault produces the same logical decision with and without graph diagnostics.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, SurfaceFaultProducesMeasuredSyndromeAndMatchingView) {
  ApplyTestPathRedirects();
  Circuit circuit("Memory(+Z)", "Depolarizing[GateLevel(0)]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)", "RotatedSurfaceCode(3)", {"MWPM"}, "StabilizerState", true);
  auto& noise = circuit().noise;
  noise.localization().UpdateNoiseParameter(0.001, 1);
  noise.localization().ConstructNoiseMap(circuit().encoding, noise);
  circuit().decoding.RefreshDecoderWeights(circuit().encoding, noise, circuit().GetCircuitIdentifier());
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto location = std::find_if(schedule.begin(), schedule.end(), [](const auto& item) {
    return item.first.qubits.size() == 1 && item.first.qubits.front().size() == 4 && item.first.qubits.front().back() == 0;
  });
  ASSERT_NE(location, schedule.end());
  SampledFaultConfiguration faults;
  faults[location->first.cycleIndex].second.first.push_back(std::distance(schedule.begin(), location));
  faults[location->first.cycleIndex].second.second.push_back(GetSerializedFaultOperationLabelIndexMap().at("X"));
  const auto trace = circuit().encoding().TraceFaultConfiguration("Memory(+Z)", faults, noise, circuit().decoding, "StabilizerState", 31);
  ASSERT_TRUE(trace.accepted);
  ASSERT_TRUE(trace.decoders.contains("MWPM"));
  Decoding contextOnly({"MWPM"});
  const auto contextTrace = circuit().encoding().TraceFaultConfiguration("Memory(+Z)", faults, noise, contextOnly, "StabilizerState", 31);
  EXPECT_EQ(contextTrace.expectations, trace.expectations);
  ASSERT_TRUE(contextTrace.decoders.contains("MWPM"));
  EXPECT_EQ(contextTrace.decoders.at("MWPM").predictedFlips, trace.decoders.at("MWPM").predictedFlips);
  const auto& diagnostic = trace.decoders.at("MWPM");
  ASSERT_EQ(diagnostic.executionCycles.size(), diagnostic.detectors.size());
  for (const auto cycle : diagnostic.executionCycles) {
    ASSERT_TRUE(cycle.has_value());
  }
  EXPECT_FALSE(diagnostic.edges.empty());
  EXPECT_FALSE(diagnostic.flips.empty());
  std::vector<Detector> defects;
  for (const auto row : diagnostic.flips) {
    defects.push_back(diagnostic.detectors.at(row));
    EXPECT_GT(*diagnostic.executionCycles.at(row), 3U);
  }
  const auto ordinary = circuit().decoding.Decode(defects).at("MWPM");
  EXPECT_EQ((std::map<QubitCoordinates, std::vector<char>>(ordinary.begin(), ordinary.end())), diagnostic.predictedFlips);
  const auto description = circuit().encoding().DescribeCircuit("Memory(+Z)", noise, "StabilizerState");
  const auto directory = GetTestResultsPath() / "CircuitTraceSurfaceFault";
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "TestFixture", "png", TEST_PLOT_DARK_MODE));
  EXPECT_GT(std::filesystem::file_size(directory / "decoding_MWPM.png"), 0U);
  EXPECT_GT(std::filesystem::file_size(directory / "decoding_MWPM_XCheck.png"), 0U);
  EXPECT_GT(std::filesystem::file_size(directory / "decoding_MWPM_ZCheck.png"), 0U);
  for (const auto* family : {"XCheck", "ZCheck"}) {
    std::ifstream script(directory / (std::string("decoding_MWPM_") + family + ".gnuplot"));
    std::string line;
    while (std::getline(script, line)) {
      EXPECT_EQ(line.find("set label 902"), std::string::npos);
      EXPECT_EQ(line.find("set label 903"), std::string::npos);
      if (line.starts_with("set arrow") && line.find("#65d6a0") != std::string::npos) {
        EXPECT_NE(line.find("dt 1"), std::string::npos) << line;
        EXPECT_NE(line.find("lw 3.8"), std::string::npos) << line;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Native Steane exposes check history and normalized analytical recovery without matching edges.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, NativeSteaneRecordsSeparatedSyndromesAndExactRecovery) {
  ApplyTestPathRedirects();
  Noise noise("Depolarizing[GateLevel(0)]", {0.001, 0.001, 1});
  Encoding encoding("SteaneCode(1|3)", "StabilizerState");
  const std::string id = "NativeObservable_n1";
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  encoding().Initialize({{id, CircuitLayout{{{"I", {{0}}}}}}},
      {{initial, {{PauliOperator{false, {{{0}, 'Z'}}}, id}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.001, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
  Decoding decoding({"Native", "MWPM"});
  const auto trace = encoding().TraceFaultConfiguration(id, {}, noise, decoding, "StabilizerState", 42);
  ASSERT_TRUE(trace.accepted);
  const auto ordinary = encoding().Run(noise, decoding, "StabilizerState");
  EXPECT_DOUBLE_EQ(ordinary.acceptedTrials.at("NATIVE").at(id).trialExpectation,
      trace.expectations.at("NATIVE"));
  ASSERT_TRUE(trace.decoders.contains("NATIVE"));
  const auto& native = trace.decoders.at("NATIVE");
  EXPECT_TRUE(native.edges.empty());
  ASSERT_FALSE(native.detectors.empty());
  EXPECT_EQ(native.spatialSupports.size(), native.detectors.size());
  EXPECT_EQ(native.executionCycles.size(), native.detectors.size());
  std::set<std::vector<QubitCoordinates>> supports;
  for (std::size_t i = 0; i < native.detectors.size(); ++i) {
    EXPECT_TRUE(native.executionCycles[i].has_value());
    EXPECT_EQ(native.spatialSupports[i].size(), 4U);
    supports.insert(native.spatialSupports[i]);
  }
  EXPECT_EQ(supports.size(), 3U);
  std::map<std::pair<std::size_t, DetectorFamily>, double> sums;
  for (const auto& branch : native.recoveryBranches) {
    EXPECT_GT(branch.probability, 0);
    EXPECT_LE(branch.probability, 1 + 1e-10);
    sums[{branch.block, branch.family}] += branch.probability;
    for (const auto& [q, letter] : branch.correction.second)
      EXPECT_EQ(letter, branch.family == DetectorFamily::XCheck ? 'Z' : 'X');
  }
  ASSERT_EQ(sums.size(), 2U);
  for (const auto& [key, sum] : sums) EXPECT_NEAR(sum, 1, 1e-10);
  const auto description = encoding().DescribeCircuit(id, noise, "StabilizerState");
  const auto directory = GetTestResultsPath() / "NativeSteaneDecoding";
  const auto identity = CircuitTrajectoryKey(trace);
  ASSERT_NO_THROW(RenderDecoderDiagnostics(description, trace, directory, "Native test", "png", true));
  EXPECT_EQ(CircuitTrajectoryKey(trace), identity);
  for (const auto* family : {"XCheck", "ZCheck"}) {
    const auto prefix = directory / (std::string("decoding_NATIVE_") + family);
    EXPECT_GT(std::filesystem::file_size(prefix.string() + ".png"), 0U);
    std::ifstream input(prefix.string() + ".gnuplot");
    const std::string script(std::istreambuf_iterator<char>(input), {});
    EXPECT_EQ(script.find("selected path"), std::string::npos);
    EXPECT_NE(script.find("Terminal recovery marginal"), std::string::npos);
    EXPECT_NE(script.find("Analytical recovery probability"), std::string::npos);
    std::ifstream matchingInput(directory / (std::string("decoding_MWPM_") + family + ".gnuplot"));
    const std::string matchingScript(std::istreambuf_iterator<char>(matchingInput), {});
    EXPECT_NE(matchingScript.find("Round 3"), std::string::npos);
    EXPECT_EQ(matchingScript.find("Round 4"), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Traces without a decoder do not acquire synthetic decoding artifacts.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, NoDecoderProducesNoAdditionalView) {
  ApplyTestPathRedirects();
  const auto directory = GetTestResultsPath() / "NoDecoderView";
  for (const auto* encoding : {"None", "CliNR(1|1)"}) {
    CircuitDiagramDescription description;
    description.encodingIdentifier = encoding;
    CircuitExecutionTrace trace;
    EXPECT_NO_THROW(RenderDecoderDiagnostics(description, trace, directory, "No decoder", "png", true));
  }
  EXPECT_FALSE(std::filesystem::exists(directory));
}

////////////////////////////////////////////////////////////
/// @brief Exploded layers preserve supplied detector-event bits, not persistent negative syndrome values.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, DetectorLayersPreserveEventBitsAndGroupNativeRounds) {
  ApplyTestPathRedirects();
  CircuitDiagramDescription description;
  description.positions = {{{0}, {0,3}}, {{1}, {-2,0}}, {{2}, {2,0}}, {{3}, {0,1}}};
  const std::vector<std::vector<QubitCoordinates>> supports = {{{0},{3}}, {{1},{3}}, {{2},{3}}};
  DecoderDiagnostic diagnostic;
  for (unsigned round = 0; round < 2; ++round) for (unsigned check = 0; check < 3; ++check) {
    Detector detector; detector.family = DetectorFamily::XCheck;
    detector[{static_cast<std::uint16_t>(check)}] = {round};
    diagnostic.detectors.push_back(detector);
    diagnostic.spatialSupports.push_back(supports[check]);
    diagnostic.executionCycles.push_back(10 + 10*round + check);
  }
  // Check zero stays negative in round two, so its second event is zero.
  // Check one changes in round two, so its second event is one.
  diagnostic.flips = {0,4};
  const auto directory = GetTestResultsPath() / "DetectorLayerEvents";
  std::filesystem::create_directories(directory);
  const auto prefix = directory / "native";
  ASSERT_NO_THROW(RenderDetectorLayers(description, diagnostic, prefix, "Native event fixture", "png", true));
  std::ifstream rows(prefix.string() + "_layers.tsv");
  std::string row; std::getline(rows,row);
  std::size_t count = 0;
  while (std::getline(rows,row)) {
    std::istringstream input(row);
    std::size_t detector, layer; double cycle,x,y; bool fired;
    input >> detector >> layer >> cycle >> x >> y >> fired;
    ASSERT_TRUE(input);
    EXPECT_EQ(detector,count);
    EXPECT_EQ(layer,count / 3 + 1);
    EXPECT_EQ(fired,count == 0 || count == 4);
    ++count;
  }
  EXPECT_EQ(count,6U);
  std::ifstream script(prefix.string() + ".gnuplot");
  const std::string source(std::istreambuf_iterator<char>(script),{});
  EXPECT_EQ(source.find("Not a matching graph"),std::string::npos);
  EXPECT_EQ(source.find("Time increases upward"),std::string::npos);
  EXPECT_NE(source.find("Round 1"),std::string::npos);
  EXPECT_NE(source.find("with points pt 7 ps 1.75"),std::string::npos);
  EXPECT_NE(source.find("lw 1.3 dt 2"),std::string::npos);
  EXPECT_NE(source.find(",530 background"),std::string::npos);
  EXPECT_EQ(source.find("size 1250,"),std::string::npos);
  EXPECT_EQ(source.find("lc rgb '#e8c547'"),std::string::npos);
  EXPECT_EQ(diagnostic.flips,(std::vector<std::uint64_t>{0,4}));
}

////////////////////////////////////////////////////////////
/// @brief A deterministic failed verification ends the fixed-fault attempt without drawing a replacement.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, RejectedFixedFaultAttemptStopsBeforeTeleportation) {
  ApplyTestPathRedirects();
  Noise noise("Unitary(X)[GateLevel(1|1|SPAM)]", {0.01, 0.01, 1});
  Encoding encoding("CliNR(1|1)", "StabilizerState");
  const std::string identifier = "CircuitTraceRejection_n1";
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  encoding().Initialize({{identifier, CircuitLayout{{{"H", {{0}}}}, {{"H", {{0}}}}}}},
      {{initial, {{PauliOperator{false, {}}, identifier}}}},
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.01, 1);
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto measurement = std::find_if(schedule.begin(), schedule.end(), [](const auto& item) {
    return item.first.operationType == "MZ" && item.first.qubits == std::vector<QubitCoordinates>{{0}};
  });
  ASSERT_NE(measurement, schedule.end());
  SampledFaultConfiguration faults;
  const auto index = std::distance(schedule.begin(), measurement);
  faults[measurement->first.cycleIndex].first.first.push_back(index);
  faults[measurement->first.cycleIndex].first.second.push_back(GetSerializedFaultOperationLabelIndexMap().at("X"));
  Decoding decoding({"Native"});
  const auto trace = encoding().TraceFaultConfiguration(identifier, faults, noise, decoding, "StabilizerState", 17);
  EXPECT_FALSE(trace.accepted);
  EXPECT_TRUE(trace.expectations.empty());
  EXPECT_TRUE(trace.controls.empty());
  EXPECT_FALSE(trace.notes.empty());
  EXPECT_EQ(trace.faults, faults);
}

////////////////////////////////////////////////////////////
/// @brief Deferred rendering preserves provenance in sources and emits clean circuit, topology, and decoder artifacts.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, DeferredRenderingProducesAllSupportedViews) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceRendering");
  CircuitDiagramDescription description;
  description.circuitConfig = "Diagnostic(+Z)";
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 1}}};
  description.preparation = {{{"RZ", {{0}, {1}}}}};
  CircuitExecutionTrace trace;
  trace.circuitConfig = description.circuitConfig;
  trace.accepted = true;
  trace.execution.operations = {{0, "H", {{0}}, false, 0}, {1, "CX", {{0}, {1}}, false, 0}, {2, "X", {{1}}, false, 1}, {3, "MZ", {{0}, {1}}, false, 0}, {4, "X", {{1}}, true, 0}};
  trace.execution.measurements = {{3, {0}, 'Z', -1, 0.5, false, false}, {3, {1}, 'Z', 1, 1.0, false, false}};
  trace.execution.endCycle = 6;
  trace.controls.push_back({0, 4, {false, {{{1}, 'X'}}}});
  trace.expectations["MWPM"] = 1.0;
  auto& diagnostic = trace.decoders["MWPM"];
  diagnostic.detectors = {Detector{{{0}, {3}}}, Detector{{{1}, {4}}}};
  diagnostic.executionCycles = {3, 4};
  diagnostic.flips = {0, 1};
  diagnostic.edges.push_back({0, 1, 2.0, true, {"X", "H"}});
  const auto identity = CircuitTrajectoryKey(trace);
  for (const bool dark : {false, true}) {
    const auto themedDirectory = directory / (dark ? "dark" : "light");
    ASSERT_NO_THROW(RenderCircuitTrace(description, trace, themedDirectory, 2, 10, "RejectedSource", "svg", dark));
    for (const auto* script : {"topology.gnuplot", "decoding_MWPM.gnuplot"}) {
      std::ifstream input(themedDirectory / script);
      const std::string source(std::istreambuf_iterator<char>(input), {});
      const std::string background = dark ? "background rgb 'black'" : "background rgb 'white'";
      const auto first = source.find(background);
      ASSERT_NE(first, std::string::npos);
      EXPECT_NE(source.find(background, first + background.size()), std::string::npos);
    }
    std::ifstream input(themedDirectory / "circuit.tex");
    const std::string source(std::istreambuf_iterator<char>(input), {});
    EXPECT_NE(source.find(dark ? "{fsBackground}{HTML}{000000}" : "{fsBackground}{HTML}{FFFFFF}"), std::string::npos);
    EXPECT_NE(source.find("draw=fsBackground"), std::string::npos);
    EXPECT_NE(source.find("red!8!fsBackground"), std::string::npos);
    std::ifstream edgeFile(themedDirectory / "decoding_MWPM_edges.tsv");
    const std::string edges(std::istreambuf_iterator<char>(edgeFile), {});
    EXPECT_NE(edges.find("H X "), std::string::npos);
    std::ifstream decodingFile(themedDirectory / "decoding_MWPM.gnuplot");
    const std::string decoding(std::istreambuf_iterator<char>(decodingFile), {});
    EXPECT_NE(decoding.find("selected path"), std::string::npos);
    EXPECT_NE(decoding.find("injected fault"), std::string::npos);
    EXPECT_EQ(decoding.find("set label 1 \"X/H\""), std::string::npos);
    EXPECT_EQ(CircuitTrajectoryKey(trace), identity);
  }
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 2, 10, "RejectedSource", "png", TEST_PLOT_DARK_MODE));
  for (const std::string file : {"circuit.tex", "circuit.pdf", "topology.gif", "topology.png", "decoding_MWPM.gif", "decoding_MWPM.png"}) {
    EXPECT_GT(std::filesystem::file_size(directory / file), 0U) << file;
  }
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  EXPECT_NE(text.find("RejectedSource"), std::string::npos);
  EXPECT_NE(text.find("execution: accepted"), std::string::npos);
  EXPECT_NE(text.find("-1 : 0.5"), std::string::npos);
  EXPECT_NE(text.find("\\coordinate (m0) at (g4q0.east)"), std::string::npos);
  EXPECT_NE(text.find("(m0) --"), std::string::npos);
  EXPECT_NE(text.find("(g5q0) at (6.68,1)"), std::string::npos);
  EXPECT_NE(text.find("(m0) -- (6.68,0) -- (g5q0.north)"), std::string::npos);
  EXPECT_NE(text.find("\\documentclass[multi=circuitpage,border=4mm]{standalone}"), std::string::npos);
  EXPECT_NE(text.find("\\hbox to \\circuitwidth"), std::string::npos);
  EXPECT_EQ(text.find("paperwidth"), std::string::npos);
  EXPECT_EQ(text.find("\\par\\begin{tikzpicture}"), std::string::npos);
  EXPECT_EQ(text.find("Measurement register (including"), std::string::npos);
  EXPECT_EQ(text.find("logical result"), std::string::npos);
  EXPECT_EQ(text.find("{m0:"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief A short continuation page preserves top-entry control spacing and the shared PDF width.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, ContinuationPageReservesClassicalControlApproach) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceControlContinuation");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  for (std::size_t cycle = 0; cycle < 22; ++cycle) {
    trace.execution.operations.push_back({cycle, "H", {{0}}, false, 0});
  }
  trace.execution.operations.push_back({22, "MZ", {{0}}, false, 0});
  trace.execution.operations.push_back({23, "X", {{1}}, true, 0});
  trace.execution.measurements = {{22, {0}, 'Z', -1, 0.5, false, false}};
  trace.controls.push_back({0, 23, {false, {{{1}, 'X'}}}});
  trace.execution.endCycle = 24;
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  const auto firstPage = text.find("\\begin{tikzpicture}");
  ASSERT_NE(firstPage, std::string::npos);
  const auto secondPage = text.find("\\begin{tikzpicture}", firstPage + 1);
  ASSERT_NE(secondPage, std::string::npos);
  EXPECT_EQ(text.find("\\begin{tikzpicture}", secondPage + 1), std::string::npos);
  const auto continuation = text.substr(secondPage);
  EXPECT_NE(continuation.find("(g23q0) at (1.3,1)"), std::string::npos);
  EXPECT_NE(continuation.find("(0.5,0) -- (1.3,0) -- (g23q0.north)"), std::string::npos);
  EXPECT_NE(continuation.find("(1.3,1) -- (2.1,1)"), std::string::npos);
  EXPECT_NE(text.find("\\documentclass[multi=circuitpage,border=4mm]{standalone}"), std::string::npos);
  EXPECT_NE(text.find("\\box\\circuitbox\\hfil"), std::string::npos);
  EXPECT_NE(text.find("\\InputIfFileExists{circuit-width.tex}"), std::string::npos);
  EXPECT_EQ(text.find("\\newbox\\csname"), std::string::npos);
  EXPECT_GT(std::filesystem::file_size(directory / "circuit-width.tex"), 0U);
  EXPECT_EQ(text.find("\\newpage"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Compact columns fill available page width while preserving every gate in execution order.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, PaginationPacksCompactColumnsByWidth) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceWidthPagination");
  CircuitDiagramDescription description;
  description.wires = {{0}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  for (std::size_t i = 0; i < 40; ++i) {
    trace.execution.operations.push_back({0, "H", {{0}}, false, 0});
  }
  trace.execution.endCycle = 1;
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  const auto firstPage = text.find("\\begin{tikzpicture}");
  ASSERT_NE(firstPage, std::string::npos);
  const auto secondPage = text.find("\\begin{tikzpicture}", firstPage + 1);
  ASSERT_NE(secondPage, std::string::npos);
  const auto first = text.substr(firstPage, secondPage - firstPage);
  EXPECT_NE(first.find("(g32q0) at (23.4,0)"), std::string::npos);
  EXPECT_EQ(first.find("(g33q0)"), std::string::npos);
  EXPECT_NE(text.substr(secondPage).find("(g33q0) at (1,0)"), std::string::npos);
  EXPECT_EQ(text.find("\\begin{tikzpicture}", secondPage + 1), std::string::npos);
  for (std::size_t i = 0; i < 40; ++i) {
    const auto node = "(g" + std::to_string(i) + "q0)";
    const auto position = text.find(node);
    ASSERT_NE(position, std::string::npos);
    EXPECT_EQ(text.find(node, position + node.size()), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief Clock packing separates crossing gate spans, aligns resets, and hides inactive wires and reset outcomes.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, PackedClockColumnsPreserveWireLifetimeAndMeasurementLabels) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTracePackedLayout");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}, {2}, {3}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 0}}, {{2}, {0, 1}}, {{3}, {1, 1}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "RX", {{0}, {2}}, false, 0}, {0, "RZ", {{1}, {3}}, false, 0}, {1, "CX", {{0}, {2}, {1}, {3}}, false, 0}, {2, "SWAP", {{0}, {2}, {1}, {3}}, true, 0}, {3, "MZ", {{0}, {1}, {2}, {3}}, false, 0}, {4, "I", {{1}}, false, 0}, {5, "RZ", {{0}}, false, 0}, {6, "X", {{0}}, false, 1}};
  trace.execution.measurements = {{0, {0}, 'X', -1, 0.5, false, true}, {0, {1}, 'Z', 1, 1.0, false, true}, {3, {0}, 'Z', -1, 0.5, false, false}, {3, {1}, 'Z', 1, 1.0, false, false}, {3, {2}, 'Z', 1, 0.52, false, false}, {3, {3}, 'Z', -1, 0.00123, false, false}};
  trace.execution.endCycle = 7;
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  EXPECT_NE(text.find("{(0)}"), std::string::npos);
  EXPECT_NE(text.find("(g0q0) at (1,0)"), std::string::npos);
  EXPECT_NE(text.find("(g1q0) at (1,1)"), std::string::npos);
  EXPECT_NE(text.find("(g2q0) at (2,0)"), std::string::npos);
  EXPECT_NE(text.find("(g2q2) at (2.7,1)"), std::string::npos);
  EXPECT_NE(text.find("(g3q0) at (3.7,0)"), std::string::npos);
  EXPECT_NE(text.find("(g3q2) at (4.06,1)"), std::string::npos);
  EXPECT_NE(text.find("\\draw[densely dashed,fsGrid] (3.2"), std::string::npos);
  EXPECT_EQ(text.find("\\draw[densely dashed,fsGrid] (2.5"), std::string::npos);
  EXPECT_EQ(text.find("\\coordinate (m0)"), std::string::npos);
  EXPECT_EQ(text.find("\\coordinate (m1)"), std::string::npos);
  EXPECT_NE(text.find("{-1 : 0.5}"), std::string::npos);
  EXPECT_NE(text.find("{+1 : 1.0}"), std::string::npos);
  EXPECT_NE(text.find("{+1 : 0.52}"), std::string::npos);
  EXPECT_NE(text.find("{-1 : 0.0012}"), std::string::npos);
  EXPECT_EQ(text.find("\\draw[fsWire] (0,0)"), std::string::npos);
  EXPECT_EQ(text.find("\\draw[fsWire] (5.395,0) -- (6.23,0)"), std::string::npos);
  EXPECT_EQ(text.find("\\draw[fsWire] (7.23,0) -- (7.73,0)"), std::string::npos);
  EXPECT_NE(text.find("\\draw[fsWire] (7.73,0) -- (8.23,0)"), std::string::npos);
  EXPECT_NE(text.find("% Fault inset: X"), std::string::npos);
  EXPECT_NE(text.find("draw=red!80!black,fill=red!8!fsBackground"), std::string::npos);
  EXPECT_EQ(text.find("{cycle "), std::string::npos);
  std::ifstream topology(directory / "topology.gnuplot");
  const std::string script(std::istreambuf_iterator<char>(topology), {});
  const auto start = script.find("# cycle 0\n");
  ASSERT_NE(start, std::string::npos);
  const auto resetFrame = script.substr(start, script.find("plot ", start) - start);
  EXPECT_EQ(resetFrame.find(" : "), std::string::npos);
  EXPECT_NE(script.find("\"+1 : 1.0\""), std::string::npos);
  EXPECT_NE(script.find("Execution - cycle"), std::string::npos);
  EXPECT_NE(script.find("Injected fault locations - all cycles"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Virtual swaps transfer live quantum wires without displaying internal reset records.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, VirtualSwapTransfersLiveWireAfterMeasurement) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceSwapLifetime");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "RZ", {{0}, {1}}, false, 0}, {1, "MZ", {{0}}, false, 0}, {2, "SWAP", {{0}, {1}}, true, 0}, {3, "RZ", {{1}}, false, 0}};
  trace.execution.measurements = {{1, {0}, 'Z', 1, 1.0, false, false}};
  trace.execution.endCycle = 4;
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  EXPECT_EQ(text.find("\\draw[fsWire] (2.14,0) -- (2.78,0)"), std::string::npos);
  EXPECT_NE(text.find("\\draw[fsWire] (3.28,0) -- (3.78,0)"), std::string::npos);
  EXPECT_EQ(text.find("\\draw[fsWire] (3.28,1) -- (3.78,1)"), std::string::npos);
  EXPECT_NE(text.find("\\draw[fsWire] (4.28,1) -- (4.78,1)"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Distinct correction occurrences keep their own control sources and columns with room for decimal labels.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, ClassicalControlsEnterSeparateGateTopsWithoutDuplicateDependencies) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceSeparateControls");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}, {2}, {3}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "MZ", {{0}, {1}}, false, 0}, {1, "X", {{2}, {3}, {2}}, true, 0}};
  trace.execution.measurements = {{0, {0}, 'Z', -1, 0.25, false, false}, {0, {1}, 'Z', -1, 0.75, false, false}};
  trace.controls = {{0, 1, {false, {{{2}, 'X'}, {{3}, 'X'}}}}, {1, 1, {false, {{{2}, 'X'}}}}};
  trace.execution.endCycle = 2;
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  EXPECT_NE(text.find("{-1 : 0.25}"), std::string::npos);
  EXPECT_NE(text.find("(g0q0) at (1.205,0)"), std::string::npos);
  EXPECT_NE(text.find("\\draw[densely dashed,fsGrid] (1.91"), std::string::npos);
  EXPECT_NE(text.find("(m0) -- (2.71,0) -- (g1q0.north)"), std::string::npos);
  EXPECT_NE(text.find("(m0) -- (3.71,0) -- (g1q1.north)"), std::string::npos);
  EXPECT_NE(text.find("(m1) -- (4.71,1) -- (g1q2.north)"), std::string::npos);
  EXPECT_EQ(text.find("(m1) -- (2.71"), std::string::npos);
  EXPECT_EQ(text.find("(m0) -- (4.71"), std::string::npos);
  EXPECT_EQ(text.find("-{Stealth}"), std::string::npos);
  EXPECT_EQ(text.find("g1q0.west"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Fault insets enclose single gates, tensor factors, and execution-ordered Clifford primitives on the original targets.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, FaultInsetsPreserveTensorTargetsAndCliffordExecutionOrder) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceFaultInsets");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "I|X", {{1}, {0}}, false, 1}, {1, "HX|I", {{1}, {0}}, false, 1}, {2, "I|ICNOTI|I", {{1}, {0}}, false, 1}, {3, "X", {{0}}, false, 1}, {4, "Y", {{1}}, false, 1}, {5, "Z", {{0}}, false, 1}};
  trace.execution.endCycle = 6;
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  EXPECT_NE(text.find("% Fault inset: I|X"), std::string::npos);
  EXPECT_NE(text.find("at (1.05,1) {I}"), std::string::npos);
  EXPECT_NE(text.find("at (1.05,0) {X}"), std::string::npos);
  EXPECT_NE(text.find("at (2.15,1) {X}"), std::string::npos);
  EXPECT_NE(text.find("at (2.87,1) {H}"), std::string::npos);
  EXPECT_NE(text.find("at (2.15,0) {I}"), std::string::npos);
  EXPECT_NE(text.find("\\draw (3.97,1) -- (3.97,0)"), std::string::npos);
  EXPECT_NE(text.find("at (3.97,0) {$+$}"), std::string::npos);
  EXPECT_NE(text.find("at (3.97,1) {}"), std::string::npos);
  EXPECT_NE(text.find("(0.7,-0.35) rectangle (1.4,1.35)"), std::string::npos);
  EXPECT_NE(text.find("(1.8,-0.35) rectangle (3.22,1.35)"), std::string::npos);
  EXPECT_NE(text.find("(4.72,-0.35) rectangle (5.42,0.35)"), std::string::npos);
  EXPECT_NE(text.find("draw=red!80!black,fill=red!8!fsBackground"), std::string::npos);
  EXPECT_NE(text.find("decoration={zigzag,segment length=3pt,amplitude=0.6pt}"), std::string::npos);
  EXPECT_NE(text.find("\\usetikzlibrary{arrows.meta,decorations.pathmorphing}"), std::string::npos);
  for (const auto& label : {"X", "Y", "Z"}) {
    const auto start = text.find(std::string("% Fault inset: ") + label + '\n');
    ASSERT_NE(start, std::string::npos);
    const auto inset = text.substr(start, text.find("% Fault inset:", start + 1) - start);
    EXPECT_NE(inset.find("draw=red!80!black,fill=red!8!fsBackground,decorate,decoration={zigzag"), std::string::npos);
    EXPECT_NE(inset.find("\\node[draw,fill=fsBackground,inner sep=1.5pt]"), std::string::npos);
    EXPECT_NE(inset.find(std::string("{") + label + "};"), std::string::npos);
  }
  EXPECT_EQ(text.find("{I-X}"), std::string::npos);
  EXPECT_EQ(text.find("{HX-I}"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief The standalone sweep samples both source files, honors limits, and never rewrites saved data.
////////////////////////////////////////////////////////////
TEST(
    CircuitTraceTest, SavedRecordSweepHonorsLimitsAndPreservesSources) {
  ApplyTestPathRedirects();
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceSweep");
  std::filesystem::create_directories(root);
  const auto config = root / "diagnostic.ini";
  {
    std::ofstream out(config);
    out << "[CodeInit]\nCircuitLayouts = Memory(+Z)\nEncodings = None\nNoises = Unitary(X)[GateLevel], Unitary(X)[GateLevel(0)]\n"
        << "Decoders = Native\nSimulators = StabilizerState\nLogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\nMinPhysicalMetric = 0.001\nMaxPhysicalMetric = 0.001\nResolution = 1\nUseRejectionSampling = False\n"
        << "[DataProcessing]\nDarkMode = True\nSweepFactors = CircuitDiagrams(2)\nConfidenceLevel = 95\nSimulate = False\nCollate = False\nVisualize = True\n"
        << "ResultsDirectory = " << (root / "Results").string() << '\n'
        << "DataDirectory = " << (root / "Data").string() << '\n'
        << "LogsDirectory = " << (root / "Logs").string() << '\n'
        << "[General]\nVerbose = False\nParallel = True\n";
  }
  const std::string filename = config.string();
  const char* argv[] = {"FaultSim", filename.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  RESOURCES_PATH = GetTestResourcesPath();
  ASSERT_EQ(cfg.sweepFactors, std::vector<std::string>{"CircuitDiagrams(2)"});
  const auto experiment = Experiment::GetExperimentPath("Memory(+Z)", "None", "Unitary(X)[GateLevel]", "ChannelInfidelity(WRST)", "StabilizerState", "Native", cfg.noisePlacement, cfg.decompositionApproximationTolerance);
  Circuit setup("Memory(+Z)", "Unitary(X)[GateLevel]", {0.001, 0.001, 1},
      cfg.physicalMetric, "None", {"Native"}, "StabilizerState", cfg.quickSimulation);
  setup().encoding().SaveReplaySetup(DATA_PATH / experiment / "ReplaySetup");
  const auto directory = DATA_PATH / experiment / ToScientificString(0.001);
  std::filesystem::create_directories(directory);
  const auto acceptedFile = directory / "0_data.bin.zst";
  const auto rejectedFile = directory / "0_rejected_configurations.bin.zst";
  {
    std::ofstream accepted(acceptedFile, std::ios::binary);
    TrialData record;
    record.trialWeight = 1.0;
    record.trialExpectation = 1.0;
    record.SetFaultConfiguration({});
    WriteCompressedTrialDataBatch(accepted, std::vector<TrialData>(3, record));
    WriteCompressedTrialDataBatch(accepted, std::vector<TrialData>(9, record));
    std::ofstream rejected(rejectedFile, std::ios::binary);
    WriteCompressedRejectedConfigurationBatch(rejected, {});
  }
  const auto acceptedTime = std::filesystem::last_write_time(acceptedFile);
  const auto rejectedTime = std::filesystem::last_write_time(rejectedFile);
  const auto countPDFs = [&]() {
    std::size_t count = 0;
    if (std::filesystem::exists(RESULTS_PATH)) {
      for (const auto& entry : std::filesystem::recursive_directory_iterator(RESULTS_PATH)) {
        if (entry.path().extension() == ".pdf") {
          ++count;
        }
      }
    }
    return count;
  };
  const auto before = countPDFs();
  ASSERT_NO_THROW(Visualization(cfg));
  EXPECT_EQ(countPDFs() - before, 3U);
  EXPECT_EQ(std::filesystem::last_write_time(acceptedFile), acceptedTime);
  EXPECT_EQ(std::filesystem::last_write_time(rejectedFile), rejectedTime);
  cfg.sweepFactors = {"CircuitDiagrams(0)"};
  const auto after = countPDFs();
  ASSERT_NO_THROW(Visualization(cfg));
  EXPECT_EQ(countPDFs(), after);
  cfg.sweepFactors = {"CircuitDiagrams"};
  ASSERT_NO_THROW(Visualization(cfg));
  // Ten saved trials plus the conceptual overview, even though twelve records exist.
  EXPECT_EQ(countPDFs() - after, 11U);
  EXPECT_EQ(std::filesystem::last_write_time(acceptedFile), acceptedTime);
  EXPECT_EQ(std::filesystem::last_write_time(rejectedFile), rejectedTime);
  ApplyTestPathRedirects();
}

////////////////////////////////////////////////////////////
/// @brief Gate boxes fit their labels and overlapping swaps remain distinct in compact subcolumns.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TextSizedGatesAndCompactSwapColumns) {
  ApplyTestPathRedirects();
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}, {2}, {3}, {4}, {5}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "H", {{0}}, false, 0}, {0, "St", {{1}}, true, 0}, {0, "Z", {{2}}, false, 0},
      {1, "SWAP", {{0}, {3}, {1}, {4}, {2}, {5}}, true, 0}, {2, "H", {{0}}, false, 0}};
  trace.execution.endCycle = 3;
  const auto key = CircuitTrajectoryKey(trace);
  for (const bool dark : {false, true}) {
    const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceCompactGates" / (dark ? "dark" : "light"));
    ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", dark));
    std::ifstream input(directory / "circuit.tex");
    const std::string text(std::istreambuf_iterator<char>(input), {});
    EXPECT_EQ(text.find("minimum width="), std::string::npos);
    EXPECT_EQ(text.find("minimum height="), std::string::npos);
    EXPECT_NE(text.find("inner sep=1.5pt"), std::string::npos);
    EXPECT_NE(text.find("(g3q0) at (2,0)"), std::string::npos);
    EXPECT_NE(text.find("(g3q2) at (2.36,1)"), std::string::npos);
    EXPECT_NE(text.find("(g3q4) at (2.72,2)"), std::string::npos);
    EXPECT_NE(text.find("(g4q0) at (3.72,0)"), std::string::npos);
    EXPECT_EQ(CircuitTrajectoryKey(trace), key);
  }
}

////////////////////////////////////////////////////////////
/// @brief Atomic GHZ resets render once per target group with full-height blocks in either theme.
/// Batched and unordered targets retain their grouping without exposing internal reset measurements.
/// Block columns reserve label clearance at clock boundaries and between overlapping groups.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, GHZResetsRenderAsAtomicBlocks) {
  ApplyTestPathRedirects();
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "RGHZ2", {{0}, {1}}, true, 0},
      {1, "RGHZ4", {{1}, {3}, {0}, {2}, {4}, {5}, {6}, {7}}, false, 0},
      {2, "RGHZ9", {{1}, {8}, {0}, {3}, {4}, {5}, {6}, {7}, {2}}, false, 0}};
  trace.execution.endCycle = 3;
  const auto key = CircuitTrajectoryKey(trace);
  for (const bool dark : {false, true}) {
    const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceGHZBlocks" / (dark ? "dark" : "light"));
    ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", dark));
    std::ifstream input(directory / "circuit.tex");
    const std::string text(std::istreambuf_iterator<char>(input), {});
    std::size_t blocks = 0;
    for (std::size_t pos = 0; (pos = text.find("% Atomic GHZ reset block", pos)) != std::string::npos; ++pos) {
      ++blocks;
    }
    EXPECT_EQ(blocks, 4U);
    EXPECT_NE(text.find("minimum height=1.27cm] (g0q0)"), std::string::npos);
    EXPECT_NE(text.find("minimum height=3.17cm] (g1q0)"), std::string::npos);
    EXPECT_NE(text.find("minimum height=3.17cm] (g1q4)"), std::string::npos);
    EXPECT_NE(text.find("minimum height=7.92cm] (g2q0)"), std::string::npos);
    EXPECT_EQ(text.find("(g1q1)"), std::string::npos);
    EXPECT_EQ(text.find("(g2q1)"), std::string::npos);
    EXPECT_NE(text.find("(g0q0) at (1.25,0.5)"), std::string::npos);
    EXPECT_NE(text.find("(2,-0.5)"), std::string::npos);
    EXPECT_NE(text.find("(g1q0) at (2.75,1.5)"), std::string::npos);
    EXPECT_NE(text.find("(g1q4) at (2.75,5.5)"), std::string::npos);
    EXPECT_EQ(CircuitTrajectoryKey(trace), key);
  }
}

////////////////////////////////////////////////////////////
/// @brief Schematic Steane faces match check supports and surface boundary checks lie outside the data patch.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TopologyUsesCodeGeometry) {
  ApplyTestPathRedirects();
  for (const std::string scheme : {"SteaneCode(1|3)", "RotatedSurfaceCode(3)", "RotatedSurfaceCode(5)", "RotatedSurfaceCode(7)"}) {
    Noise noise("Unitary(Z)[GateLevel]", {0,0,1});
    Encoding encoding(scheme, "StabilizerState");
    const std::string id = "TopologyGeometryMemory_n1";
    const PauliEigenstate initial = {{{0}, {'Z', true}}};
    encoding().Initialize({{id, {{{"I", {{0}}}}}}}, {{initial, {{PauliOperator{false, {}}, id}}}}, noise, false, false, "StabilizerState");
    const auto description = encoding().DescribeCircuit(id, noise, "StabilizerState");
    if (scheme.starts_with("Steane")) {
      ASSERT_EQ(description.topologyRegions.size(), 3U);
      const std::vector<std::set<std::uint16_t>> checks = {{0,3,5,6},{1,3,4,6},{2,3,4,5}};
      for (std::size_t i = 0; i < 3; ++i) {
        std::set<std::uint16_t> support;
        for (const auto& q : description.topologyRegions[i].boundary) support.insert(q[0]);
        EXPECT_EQ(support, checks[i]);
        EXPECT_EQ(description.topologyRegions[i].ancillas.size(), 4U);
      }
    } else {
      double maximum = 0;
      for (const auto& [q,xy] : description.positions) if (q[3] == 0) maximum = std::max(maximum, xy.first);
      EXPECT_EQ(description.positions.at(QubitCoordinates{0,1,0,1}), (std::pair<double,double>{-.5,.5}));
      EXPECT_EQ(description.topologyRegions.size(),static_cast<std::size_t>((maximum+1)*(maximum+1)-1));
      std::size_t xChecks=0, zChecks=0, boundaryChecks=0;
      for (const auto& region : description.topologyRegions) {
        ASSERT_EQ(region.ancillas.size(),1U);
        EXPECT_TRUE(region.pauliType=='X' || region.pauliType=='Z');
        xChecks += region.pauliType=='X'; zChecks += region.pauliType=='Z';
        boundaryChecks += region.boundary.size()==2;
        EXPECT_TRUE(region.boundary.size()==2 || region.boundary.size()==4);
        if (region.boundary.size()==2) {
          const auto check=description.positions.at(region.ancillas.front());
          EXPECT_EQ(region.pauliType,(check.first<0 || check.first>maximum) ? 'X' : 'Z');
        }
      }
      EXPECT_EQ(xChecks,zChecks);
      EXPECT_EQ(boundaryChecks,static_cast<std::size_t>(2*maximum));
      for (const auto& [q,xy] : description.positions) {
        if (q[3] == 0) continue;
        if (q[0] == 0) { EXPECT_EQ(xy.first, -.5); }
        if (q[1] == 0) { EXPECT_EQ(xy.second, -.5); }
        if (q[0] == 2*maximum) { EXPECT_EQ(xy.first, maximum+.5); }
        if (q[1] == 2*maximum) { EXPECT_EQ(xy.second, maximum+.5); }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Fixed X/Z plaquettes shade real supports and exterior boundary halves in both themes.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TopologyStabilizerPlaquettes) {
  ApplyTestPathRedirects();
  CircuitDiagramDescription description;
  description.wires={{0},{1},{2},{3},{4},{5}};
  description.positions={{{0},{0,0}},{{1},{1,0}},{{2},{1,1}},{{3},{0,1}},{{4},{.5,.5}},{{5},{-.5,.5}}};
  description.topologyRegions={{{{0},{1},{2},{3}},{{4}},'Z'},{{{0},{3}},{{5}},'X'}};
  CircuitExecutionTrace trace;
  trace.execution.endCycle=1;
  const auto key=CircuitTrajectoryKey(trace);
  for (const bool dark : {false,true}) {
    const auto directory=std::filesystem::absolute(GetTestResultsPath()/"TopologyPlaquettes"/(dark?"dark":"light"));
    ASSERT_NO_THROW(RenderCircuitTrace(description,trace,directory,1,1,"Fixture","png",dark));
    std::ifstream input(directory/"topology.gnuplot");
    const std::string script(std::istreambuf_iterator<char>(input),{});
    EXPECT_NE(script.find("# Z stabilizer plaquette"),std::string::npos);
    EXPECT_NE(script.find("# X stabilizer plaquette"),std::string::npos);
    EXPECT_EQ(script.find("polygon from 0,0 to 0,1 to -0.5,1 to -0.5,0 to 0,0"),std::string::npos);
    EXPECT_NE(script.find("to -0.5,0.5"),std::string::npos);
    const auto boundaryStart=script.find("# X stabilizer plaquette");
    const auto boundaryEnd=script.find(" behind",boundaryStart);
    const auto boundary=script.substr(boundaryStart,boundaryEnd-boundaryStart);
    EXPECT_NE(boundary.find("to 0,1 to 0,0"),std::string::npos);
    EXPECT_GT(std::count(boundary.begin(),boundary.end(),','),30);
    EXPECT_NE(script.find(dark?"#102b47":"#d4e7fa"),std::string::npos);
    EXPECT_NE(script.find(dark?"#463d0d":"#faf1c4"),std::string::npos);
    EXPECT_NE(script.find("fs solid 1.0 noborder"),std::string::npos);
    EXPECT_EQ(script.find("Ancilla relocation"),std::string::npos);
    EXPECT_EQ(CircuitTrajectoryKey(trace),key);
  }
}

////////////////////////////////////////////////////////////
/// @brief Reused ancillas move at reset boundaries according to actual couplings, not display-frame order.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TopologyAncillasFollowActiveFace) {
  ApplyTestPathRedirects();
  CircuitDiagramDescription description;
  description.positions = {{{0},{0,0}},{{1},{2,0}},{{2},{2,2}},{{3},{0,2}},
      {{4},{4,0}},{{5},{6,0}},{{6},{6,2}},{{7},{4,2}},
      {{8},{.5,.5}},{{9},{1.5,.5}},{{10},{1.5,1.5}},{{11},{.5,1.5}}};
  description.topologyRegions = {{{{0},{1},{2},{3}},{{8},{9},{10},{11}}}, {{{4},{5},{6},{7}},{{8},{9},{10},{11}}}};
  for (const auto& [q,xy] : description.positions) { (void)xy; description.wires.push_back(q); }
  CircuitExecutionTrace trace;
  trace.execution.operations = {{1,"RGHZ4",{{8},{9},{10},{11}},true,0},
      {2,"CNOT",{{8},{0},{9},{1},{10},{2},{11},{3}},true,0},
      {3,"RGHZ4",{{8},{9},{10},{11}},false,0},
      {4,"CNOT",{{4},{8},{5},{9},{6},{10},{7},{11}},false,0}};
  trace.execution.endCycle = 5;
  for (const bool dark : {false,true}) {
    const auto directory = std::filesystem::absolute(GetTestResultsPath()/"TopologyMovingAncillas"/(dark?"dark":"light"));
    ASSERT_NO_THROW(RenderCircuitTrace(description,trace,directory,1,1,"Fixture","png",dark));
    std::ifstream input(directory/"topology.gnuplot");
    const std::string script(std::istreambuf_iterator<char>(input),{});
    EXPECT_NE(script.find("\"(8)\" at 0.58,0.58"),std::string::npos);
    EXPECT_NE(script.find("\"(8)\" at 4.58,0.58"),std::string::npos);
    const auto execution = script.find("Execution - cycle 1");
    EXPECT_LT(script.find("\"(8)\" at 0.58,0.58"), execution);
    EXPECT_NE(script.find("polygon from 0,0 to 2,0 to 2,2 to 0,2 to 0,0"),std::string::npos);
    EXPECT_NE(script.find("not a physical SWAP"),std::string::npos);
    const auto hubStart = script.find("# GHZ hub: RGHZ4");
    ASSERT_NE(hubStart,std::string::npos);
    const auto hub = script.substr(hubStart,script.find("plot '-'",hubStart)-hubStart);
    EXPECT_NE(hub.find("rect from 0.65,0.84 to 1.35,1.16"),std::string::npos);
    EXPECT_NE(hub.find("# dashed ideal/virtual outline"),std::string::npos);
    for (const auto* corner : {"0.58,0.58","1.42,0.58","1.42,1.42","0.58,1.42"})
      EXPECT_NE(hub.find(std::string(" to ")+corner+'\n'),std::string::npos);
    EXPECT_NE(hub.find("# topology connector: ideal"),std::string::npos);
    EXPECT_NE(script.find("# dashed ideal/virtual target"),std::string::npos);
    EXPECT_NE(script.find("# topology connector: physical"),std::string::npos);
    if (std::system("command -v ffmpeg >/dev/null 2>&1") == 0) { EXPECT_GT(std::filesystem::file_size(directory/"topology.mp4"),0U); }
  }
}

////////////////////////////////////////////////////////////
/// @brief Noise frames preserve tensor targets, primitive order, cycle numbers, and the immutable trajectory.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TopologySeparatesNoiseSubsteps) {
  ApplyTestPathRedirects();
  CircuitDiagramDescription description;
  description.wires = {{0},{1}};
  description.positions = {{{0},{0,0}},{{1},{1,1}}};
  description.preparation = {{{"RZ",{{0},{1}}}}};
  description.recoveryWires = description.wires;
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0,"HX|I",{{1},{0}},false,-1},
      {0,"CNOT",{{0},{1}},false,0}, {0,"I|X",{{1},{0}},false,1},
      {1,"MZ",{{0}},false,0}, {1,"Z",{{0}},false,1}};
  trace.execution.measurements = {{1,{0},'Z',-1,.5,false,false}};
  trace.execution.endCycle = 2;
  const auto key = CircuitTrajectoryKey(trace);
  const auto directory = std::filesystem::absolute(GetTestResultsPath()/"TopologyNoiseSubsteps");
  ASSERT_NO_THROW(RenderCircuitTrace(description,trace,directory,1,1,"Fixture","png",TEST_PLOT_DARK_MODE));
  std::ifstream input(directory/"topology.gnuplot");
  const std::string script(std::istreambuf_iterator<char>(input),{});
  std::ifstream tableInput(directory/"topology_frames.tsv");
  const std::string table(std::istreambuf_iterator<char>(tableInput),{});
  if (std::system("command -v ffmpeg >/dev/null 2>&1") == 0) {
    EXPECT_NE(script.find("set term pngcairo"),std::string::npos);
    EXPECT_GT(std::filesystem::file_size(directory/"topology_frames/frame-000000.png"),0U);
  } else {
    EXPECT_NE(script.find("animate delay 100"),std::string::npos);
  }
  EXPECT_NE(table.find("1\t1\texecution"),std::string::npos);
  EXPECT_NE(script.find("from 0.93,1 to 1.07,1 nohead front"),std::string::npos);
  EXPECT_NE(script.find("from 1,0.93 to 1,1.07 nohead front"),std::string::npos);
  EXPECT_EQ(script.find("'+' at"),std::string::npos);
  EXPECT_NE(table.find("execution\t0\tNoise: HX|I step 1/2"),std::string::npos);
  EXPECT_NE(table.find("execution\t0\tNoise: HX|I step 2/2"),std::string::npos);
  EXPECT_LT(table.find("Noise: HX|I step 2/2"),table.find("execution\t0\tOperations"));
  EXPECT_LT(table.find("execution\t0\tOperations"),table.find("Noise: I|X step 1/1"));
  const auto firstNoise = script.find("Execution - cycle 0 | Noise: HX|I step 1/2");
  const auto secondNoise = script.find("Execution - cycle 0 | Noise: HX|I step 2/2");
  ASSERT_NE(firstNoise,std::string::npos);
  ASSERT_NE(secondNoise,std::string::npos);
  const auto first = script.substr(firstNoise,secondNoise-firstNoise);
  EXPECT_NE(first.find("\"X\" at 1,1"),std::string::npos);
  EXPECT_NE(first.find("\"I\" at 0,0"),std::string::npos);
  EXPECT_EQ(first.find("circle at"),std::string::npos);
  EXPECT_NE(script.substr(secondNoise).find("\"H\" at 1,1"),std::string::npos);
  EXPECT_NE(script.find("# dashed ideal/virtual outline"),std::string::npos);
  EXPECT_NE(script.find("\"RZ\" at 0,0"),std::string::npos);
  EXPECT_NE(script.find("center offset char 0,-0.05 front font ',8'"),std::string::npos);
  const auto recoveryStart = script.find("set title \"Virtual recovery / readout interpretation\"");
  ASSERT_NE(recoveryStart,std::string::npos);
  const auto recoveryFrame = script.substr(recoveryStart,script.find("unset output",recoveryStart)-recoveryStart);
  EXPECT_NE(recoveryFrame.find("rect from -0.15,-0.12 to 0.15,0.12"),std::string::npos);
  EXPECT_NE(recoveryFrame.find("'R' at 0,0 center"),std::string::npos);
  EXPECT_NE(recoveryFrame.find("'R' at 1,1 center"),std::string::npos);
  const auto lastNoise = script.find("Execution - cycle 1 | Noise: Z step 1/1");
  ASSERT_NE(lastNoise,std::string::npos);
  EXPECT_EQ(script.substr(lastNoise,script.find("unset output",lastNoise)-lastNoise).find("-1 : 0.5"),std::string::npos);
  EXPECT_EQ(script.substr(0,script.find("Injected fault locations - all cycles")).find("\"F2\""),std::string::npos);
  EXPECT_EQ(CircuitTrajectoryKey(trace),key);
}

////////////////////////////////////////////////////////////
/// @brief Mandatory seeds round-trip without narrowing, including zero and high-bit values.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, SeedsRoundTripInBothStoragePaths) {
  for (const std::uint64_t seed : {0ULL, 1ULL, 0xfedcba9876543210ULL}) {
    TrialData trial;
    trial.randomSeed = seed;
    trial.trialWeight = -0.5;
    trial.trialExpectation = 0.75;
    trial.configurationAcceptanceProbability = 0.25;
    trial.SetFaultConfiguration({});
    std::stringstream plain(std::ios::in | std::ios::out | std::ios::binary);
    trial.Write(plain);
    TrialData loaded;
    loaded.Read(plain);
    ASSERT_TRUE(plain);
    EXPECT_EQ(loaded.randomSeed, seed);
    EXPECT_EQ(loaded.trialFaultConfiguration, trial.trialFaultConfiguration);
    std::stringstream compressed(std::ios::in | std::ios::out | std::ios::binary);
    WriteCompressedTrialDataBatch(compressed, {trial});
    std::vector<TrialData> records;
    ASSERT_TRUE(ReadCompressedTrialDataBatch(compressed, records));
    ASSERT_EQ(records.size(), 1U);
    EXPECT_EQ(records.front().randomSeed, seed);
    EXPECT_DOUBLE_EQ(records.front().trialWeight, trial.trialWeight);
    EXPECT_DOUBLE_EQ(records.front().trialExpectation, trial.trialExpectation);
    EXPECT_DOUBLE_EQ(records.front().configurationAcceptanceProbability, 0.25);
  }
}

////////////////////////////////////////////////////////////
/// @brief Replay preserves shared-state readout ordering and noisy preparation on every backend.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, SavedTrialsReproduceAllObservableContributions) {
  ApplyTestPathRedirects();
  const CircuitLayout layout = {{{"RZ", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}};
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Noise noise("Unitary(X)[GateLevel]", {0.05, 0.05, 1});
    Encoding encoding("None", backend);
    encoding().Initialize({{"First", layout}}, {{initial,
        {{observable, "First"}, {observable, "Second"}, {observable, "Third"}}}},
        noise, true, true, backend);
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.05, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);
    Decoding decoder({"Native"});
    std::set<std::uint64_t> seeds;
    bool stochastic = false;
    for (int shot = 0; shot < 20; ++shot) {
      const auto ordinary = encoding().Run(noise, decoder, backend);
      const auto& trials = ordinary.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
      ASSERT_EQ(trials.size(), 3U);
      seeds.insert(trials.at("First").randomSeed);

      for (const std::string identifier : {"First", "Second", "Third"}) {
        const auto& trial = trials.at(identifier);
        const auto replay = encoding().ReplayTrial(identifier, trial, noise, decoder, backend);
        ASSERT_TRUE(replay.accepted);
        EXPECT_DOUBLE_EQ(replay.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
        const auto again = encoding().ReplayTrial(identifier, trial, noise, decoder, backend);
        EXPECT_EQ(CircuitTrajectoryKey(replay), CircuitTrajectoryKey(again));
        EXPECT_FALSE(replay.execution.measurements.empty());
        for (const auto& measurement : replay.execution.measurements) {
          stochastic |= !measurement.reset && measurement.probability < 0.999;
        }
        if (backend != "StabilizerState") {
          EXPECT_TRUE(std::any_of(replay.execution.operations.begin(), replay.execution.operations.end(),
              [](const auto& operation) { return operation.faultSlot != 0; }));
        }
      }
    }
    EXPECT_EQ(seeds.size(), 20U);
    EXPECT_TRUE(stochastic);
  }
}

////////////////////////////////////////////////////////////
/// @brief Cached preparation, randomized CliNR setup, QEC, and rejected attempts replay faithfully.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, EncodingsRestoreSetupAndReplayAcceptedAndRejectedAttempts) {
  ApplyTestPathRedirects();
  for (const std::string scheme : {"None", "CliNR(1|1)", "SteaneCode(1|1)", "RotatedSurfaceCode(3)"}) {
    SCOPED_TRACE(scheme);
    const std::string identifier = "ReplayChecks_n1";
    const CircuitLayout layout = {{{"H", {{0}}}}, {{"I", {{0}}}}};
    const PauliEigenstate initial = {{{0}, {'Z', true}}};
    Noise noise("Unitary(X)[GateLevel]", {0.02, 0.02, 1});
    Encoding encoding(scheme, "StabilizerState");
    encoding().Initialize({{identifier, layout}},
        {{initial, {{PauliOperator{false, {}}, identifier}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.02, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);
    Decoding decoder({"Native"});
    decoder.Initialize(encoding, noise, identifier);
    const auto setup = GetTestResultsPath() / "TrialReplaySetup" / FilesystemPathSanitizer(scheme);
    encoding().SaveReplaySetup(setup);
    // Restore without inheriting any prepared state or randomized checks from a clone.
    Encoding restored(scheme, "StabilizerState");
    restored().LoadReplaySetup(setup, noise, "StabilizerState");
    EXPECT_EQ(restored().GetEncodedCircuit(), encoding().GetEncodedCircuit());
    std::size_t rejected = 0;
    for (int shot = 0; shot < 8 || (scheme == "CliNR(1|1)" && rejected == 0 && shot < 100); ++shot) {
      const auto ordinary = encoding().Run(noise, decoder, "StabilizerState");
      const auto& trial = ordinary.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(identifier);
      const auto replay = restored().ReplayTrial(identifier, trial, noise, decoder, "StabilizerState");
      ASSERT_TRUE(replay.accepted);
      EXPECT_DOUBLE_EQ(replay.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
      for (const auto& [resultKey, contexts] : ordinary.rejectedConfigurations) {
        (void)resultKey;
        std::stringstream rejectedStorage(std::ios::in | std::ios::out | std::ios::binary);
        WriteCompressedRejectedConfigurationBatch(rejectedStorage, contexts.at(identifier));
        std::vector<RejectedTrialData> persistedFailures;
        ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(rejectedStorage, persistedFailures));
        EXPECT_EQ(persistedFailures, contexts.at(identifier));
        for (const auto& failed : persistedFailures) {
          const auto failure = restored().TraceFaultConfiguration(identifier, failed.faultConfiguration,
              noise, decoder, "StabilizerState", failed.randomSeed);
          EXPECT_FALSE(failure.accepted);
          ++rejected;
        }
      }
    }
    if (scheme == "CliNR(1|1)") { EXPECT_GT(rejected, 0U); }
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct exports use their own directory, retain trial seeds, and resume statistics.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, DirectExportsImportAndResumeWithoutFaultStrata) {
  ApplyTestPathRedirects();
  DATA_PATH = GetTestDataPath() / "TrialReplayDirect";
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  for (const std::string backend : {"StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    const std::string circuitName = "Memory(+X)";
    const std::string noiseName = "Unitary(Z)[GateLevel]";
    Experiment experiment(circuitName, noiseName, {0.01, 0.01, 1},
        "ChannelInfidelity(WRST)", "None", {"Native"}, backend, false, false);
    experiment.UpdateNoiseParameter(0.01, 0);
    experiment.Run(4, false);
    experiment.Export();
    const auto path = DATA_PATH / Experiment::GetExperimentPath(circuitName, "None", noiseName,
        "ChannelInfidelity(WRST)", backend, "Native") / ToScientificString(0.01);
    EXPECT_FALSE(std::filesystem::exists(path / "0_data.bin.zst"));
    const auto file = path / TrialStorageFile(backend, 0, "data.bin.zst");
    std::ifstream input(file, std::ios::binary);
    std::vector<TrialData> records;
    ASSERT_TRUE(ReadCompressedTrialDataBatch(input, records));
    ASSERT_EQ(records.size(), 4U);
    std::set<std::uint64_t> seeds;
    for (const auto& trial : records) seeds.insert(trial.randomSeed);
    EXPECT_EQ(seeds.size(), records.size());
    EXPECT_EQ(experiment.GetFaultCountsWithDataOnDisk(0.01, "Native"), std::set<std::size_t>{0});
    const auto stats = ReadExperimentStatsFromFile(path / TrialStorageFile(backend, 0, "cumulative_stats.bin"));
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 4.0);
    std::filesystem::create_directories(RESULTS_PATH / "CollatedData" /
        Experiment::GetExperimentPath(circuitName, "None", noiseName,
            "ChannelInfidelity(WRST)", backend, "Native"));
    const auto imported = experiment.Import(0.01, {0.01}, {0}, "Native", 10, 95, false);
    ASSERT_FALSE(imported.empty());
    EXPECT_DOUBLE_EQ(imported.begin()->second.at(0).totalNumTrials, 4.0);
    Experiment resumed(circuitName, noiseName, {0.01, 0.01, 1},
        "ChannelInfidelity(WRST)", "None", {"Native"}, backend, false, false);
    resumed.UpdateNoiseParameter(0.01, 0);
    EXPECT_EQ(resumed.GetCumulativeTrialCount(), 4U);
    resumed.Run(2, false);
    resumed.Export();
    EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(path /
        TrialStorageFile(backend, 0, "cumulative_stats.bin")).totalNumTrials, 6.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Density-matrix replay retains the Kraus channel, not a sampled Pauli substitute.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, DensityMatrixKrausChannelReplay) {
  ApplyTestPathRedirects();
  Noise noise("AmplitudeDamping[GateLevel]", {0.1, 0.1, 1});
  Encoding encoding("None", "DensityMatrix");
  const CircuitLayout layout = {{{"RZ", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}};
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  encoding().Initialize({{"KrausReplay", layout}},
      {{initial, {{PauliOperator{false, {}}, "KrausReplay"}}}}, noise, true, true, "DensityMatrix");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.1, 0);
  Decoding decoder({"Native"});
  for (int shot = 0; shot < 12; ++shot) {
    const auto run = encoding().Run(noise, decoder, "DensityMatrix");
    const auto& trial = run.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("KrausReplay");
    const auto trace = encoding().ReplayTrial("KrausReplay", trial, noise, decoder, "DensityMatrix");
    ASSERT_TRUE(trace.accepted);
    EXPECT_DOUBLE_EQ(trace.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
    EXPECT_TRUE(trial.trialFaultConfiguration.front().empty());
    EXPECT_TRUE(std::any_of(trace.execution.operations.begin(), trace.execution.operations.end(),
        [](const auto& op) { return op.faultSlot && op.label.starts_with("AmplitudeDamping"); }));
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct-backend sweeps replay saved records and reject mismatched contributions.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, DirectVisualizationSweepUsesSavedSeeds) {
  ApplyTestPathRedirects();
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "DirectReplaySweep");
  const auto data = root / "Data";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  DATA_PATH = data;
  for (const std::string backend : {"StateVector", "DensityMatrix"}) {
    Experiment experiment("Memory(+X)", "Unitary(Z)[GateLevel]", {0.01, 0.01, 1},
        "ChannelInfidelity(WRST)", "None", {"Native"}, backend, false, false);
    experiment.UpdateNoiseParameter(0.01, 0);
    experiment.Run(2, false);
    experiment.Export();
  }
  const auto config = root / "replay.ini";
  {
    std::ofstream out(config);
    out << "[CodeInit]\nCircuitLayouts = Memory(+X)\nEncodings = None\nNoises = Unitary(Z)[GateLevel]\n"
        << "Decoders = Native\nSimulators = StateVector, DensityMatrix\nLogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 2\nConvergenceThreshold = 0.1\nMinPhysicalMetric = 0.01\nMaxPhysicalMetric = 0.01\nResolution = 1\nUseRejectionSampling = False\n"
        << "[DataProcessing]\nDarkMode = True\nSweepFactors = CircuitDiagrams(1)\nConfidenceLevel = 95\nSimulate = False\nCollate = False\nVisualize = True\n"
        << "ResultsDirectory = " << (root / "Results").string() << '\n'
        << "DataDirectory = " << data.string() << '\n'
        << "LogsDirectory = " << (root / "Logs").string() << '\n'
        << "[General]\nVerbose = False\nParallel = False\n";
  }
  const auto name = config.string();
  const char* argv[] = {"FaultSim", name.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  RESOURCES_PATH = GetTestResourcesPath();
  ASSERT_NO_THROW(Visualization(cfg));
  std::size_t replays = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(root / "Results")) {
    if (entry.path().filename() != "circuit.pdf" ||
        entry.path().string().find("AcceptedSource") == std::string::npos) continue;
    EXPECT_NE(entry.path().string().find("/Direct/"), std::string::npos);
    EXPECT_EQ(entry.path().string().find("trajectory_"), std::string::npos);
    std::ifstream tex(entry.path().parent_path() / "circuit.tex");
    const std::string text(std::istreambuf_iterator<char>(tex), {});
    const auto gate = text.find("{I}");
    const auto channel = text.find("{Unitary(Z)}");
    ASSERT_NE(gate, std::string::npos);
    ASSERT_NE(channel, std::string::npos);
    const auto gateAt = text.rfind(" at (", gate);
    const auto channelAt = text.rfind(" at (", channel);
    ASSERT_NE(gateAt, std::string::npos);
    ASSERT_NE(channelAt, std::string::npos);
    // In the renderer's 1.1 cm x-units, this leaves space for both visible boxes.
    EXPECT_GT(std::stod(text.substr(channelAt + 5)) - std::stod(text.substr(gateAt + 5)), 1.0);
    ++replays;
  }
  EXPECT_EQ(replays, 2U);
  // A corrupted saved contribution must not silently produce a plausible-looking replay.
  std::map<std::filesystem::path, std::vector<TrialData>> originalRecords;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(data)) {
    if (entry.path().filename() != "trials_data.bin.zst") continue;
    std::ifstream input(entry.path(), std::ios::binary);
    std::vector<TrialData> records;
    ASSERT_TRUE(ReadCompressedTrialDataBatch(input, records));
    originalRecords.emplace(entry.path(), records);
    for (auto& trial : records) trial.trialExpectation = 42.0;
    std::ofstream output(entry.path(), std::ios::binary | std::ios::trunc);
    WriteCompressedTrialDataBatch(output, records);
  }
  ASSERT_EQ(originalRecords.size(), 2U);
  EXPECT_THROW(Visualization(cfg), std::runtime_error);
  for (const auto& [file, records] : originalRecords) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    WriteCompressedTrialDataBatch(output, records);
  }
  ApplyTestPathRedirects();
}

////////////////////////////////////////////////////////////
/// @brief Rejected-record frames retain zero/high-bit seeds and fail closed on truncation.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, RejectedSeedsSurviveAppendedFramesAndRejectTruncation) {
  SampledFaultConfiguration faults;
  faults[3].second = {{4}, {GetSerializedFaultOperationLabelIndexMap().at("Z")}};
  const std::vector<RejectedTrialData> first{{{}, 0}, {faults, 0xffffffffffffffffULL}};
  const std::vector<RejectedTrialData> second{{faults, 0x8000000000000000ULL}};
  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  WriteCompressedRejectedConfigurationBatch(stream, first);
  const auto frame = stream.str();
  WriteCompressedRejectedConfigurationBatch(stream, second);
  std::vector<RejectedTrialData> actual;
  ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(stream, actual));
  EXPECT_EQ(actual, first);
  ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(stream, actual));
  EXPECT_EQ(actual, second);
  EXPECT_FALSE(ReadCompressedRejectedConfigurationBatch(stream, actual));
  for (std::size_t length = 1; length < frame.size(); ++length) {
    SCOPED_TRACE(length);
    std::stringstream truncated(frame.substr(0, length), std::ios::in | std::ios::binary);
    EXPECT_THROW(ReadCompressedRejectedConfigurationBatch(truncated, actual), std::runtime_error);
  }
}

////////////////////////////////////////////////////////////
/// @brief Setup snapshots are sufficient with empty resource caches and reject incompatible data.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, FreshSetupRestorationAndValidation) {
  ApplyTestPathRedirects();
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "ReplaySetupValidation");
  std::filesystem::remove_all(root);
  for (const std::string scheme : {"None", "CliNR(1|1)", "CliNR(2|1)"}) {
    SCOPED_TRACE(scheme);
    const auto setup = root / FilesystemPathSanitizer(scheme);
    Noise noise("Unitary(X)[GateLevel]", {0.02, 0.02, 1});
    Encoding original(scheme, "StabilizerState");
    const PauliEigenstate initial = {{{0}, {'Z', true}}};
    const CircuitLayout layout = {{{"H", {{0}}}}, {{"I", {{0}}}}};
    original().Initialize({{"Snapshot", layout}},
        {{initial, {{PauliOperator{false, {}}, "Snapshot"}}}},
        noise, false, false, "StabilizerState", 2);
    original().SaveReplaySetup(setup);
    const auto modified = std::filesystem::last_write_time(setup / "setup.json");
    std::ifstream savedFile(setup / "setup.json");
    const auto saved = nlohmann::json::parse(savedFile);
    EXPECT_EQ(saved.at("declaredWidth"), 2);
    const auto previousResources = RESOURCES_PATH;
    RESOURCES_PATH = setup / "EmptyResources";
    std::filesystem::create_directories(RESOURCES_PATH);
    for (int pass = 0; pass < 2; ++pass) {
      SCOPED_TRACE(pass == 0 ? "cold" : "warm");
      Encoding fresh(scheme, "StabilizerState");
      ASSERT_NO_THROW(fresh().LoadReplaySetup(setup, noise, "StabilizerState"));
      EXPECT_EQ(fresh().GetEncodedCircuit(), original().GetEncodedCircuit());
      EXPECT_NO_THROW(fresh().SaveReplaySetup(setup));
      EXPECT_EQ(std::filesystem::last_write_time(setup / "setup.json"), modified);
    }
    RESOURCES_PATH = previousResources;
    Encoding missing(scheme, "StabilizerState");
    EXPECT_THROW(missing().LoadReplaySetup(setup / "Missing", noise, "StabilizerState"), std::runtime_error);
    auto corrupt = saved;
    corrupt["encodedCircuit"] = nlohmann::json::array();
    { std::ofstream out(setup / "setup.json"); out << corrupt; }
    EXPECT_THROW(original().SaveReplaySetup(setup), std::runtime_error);
    EXPECT_THROW(missing().LoadReplaySetup(setup, noise, "StabilizerState"), std::runtime_error);
    { std::ofstream out(setup / "setup.json"); out << saved; }
    if (scheme.starts_with("CliNR")) {
      ASSERT_TRUE(std::filesystem::remove(setup / "checks_0.bin"));
      EXPECT_THROW(missing().LoadReplaySetup(setup, noise, "StabilizerState"), std::runtime_error);
    }
  }
  ApplyTestPathRedirects();
}

////////////////////////////////////////////////////////////
/// @brief Invalid contexts, multiple trajectories, and sampled faults on direct backends fail explicitly.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, InvalidReplayInputsAreRejected) {
  ApplyTestPathRedirects();
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Noise noise("Unitary(X)[GateLevel]", {0.01, 0.01, 1});
    Encoding encoding("None", backend);
    Decoding decoder({"Native"});
    TrialData trial;
    trial.randomSeed = 0;
    EXPECT_THROW(encoding().ReplayTrial("Valid", trial, noise, decoder, backend), std::runtime_error);
    encoding().Initialize({{"Valid", CircuitLayout{{{"H", {{0}}}}}}},
        {{PauliEigenstate{{{0}, {'Z', true}}}, {{PauliOperator{false, {}}, "Valid"}}}},
        noise, false, false, backend);
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.01, 0);
    EXPECT_THROW(encoding().ReplayTrial("Unknown", trial, noise, decoder, backend), std::invalid_argument);
    trial.trialFaultConfiguration.resize(2);
    EXPECT_THROW(encoding().ReplayTrial("Valid", trial, noise, decoder, backend), std::invalid_argument);
    trial.trialFaultConfiguration.resize(1);
    const auto zeroSeed = encoding().ReplayTrial("Valid", trial, noise, decoder, backend);
    ASSERT_TRUE(zeroSeed.seed.has_value());
    EXPECT_EQ(*zeroSeed.seed, 0U);
    if (backend != "StabilizerState") {
      trial.trialFaultConfiguration.front()[0].first = {{0}, {GetSerializedFaultOperationLabelIndexMap().at("X")}};
      EXPECT_THROW(encoding().ReplayTrial("Valid", trial, noise, decoder, backend), std::invalid_argument);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every noisy evolution overload records without changing measurements, resets, or final state.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, NoisyRecordingPreservesAllEvolutionOverloads) {
  ApplyTestPathRedirects();
  const CircuitLayout layout = {{{"H", {{0}}}}, {{"CX", {{0}, {1}}}},
      {{"MZ", {{0}}}}, {{"RX", {{0}}}}, {{"RY", {{1}}}}, {{"MX", {{0}}}}, {{"MY", {{1}}}}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const auto placement : {NoisePlacement::before, NoisePlacement::after}) {
      Noise noise("Unitary(X)[GateLevel]", {0.05, 0.05, 1}, "ChannelInfidelity(WRST)", placement);
      Encoding encoding("None", backend);
      encoding().Initialize({{"NoisyOverloads", layout}},
          {{PauliEigenstate{{{0}, {'Z', true}}, {{1}, {'Z', true}}},
              {{PauliOperator{false, {{{0}, 'Z'}}}, "NoisyOverloads"}}}}, noise, false, false, backend);
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(0.05, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      for (int overload = 0; overload < 3; ++overload) {
        for (const std::uint64_t seed : {0ULL, 1ULL, 0xfedcba9876543210ULL}) {
          SCOPED_TRACE(backend + "/" + std::to_string(static_cast<int>(placement)) + "/" +
              std::to_string(overload) + "/" + std::to_string(seed));
          Simulator ordinary(backend, 2), recorded(backend, 2);
          ordinary().RegisterQubits({{0}, {1}});
          recorded().RegisterQubits({{0}, {1}});
          ordinary.ReseedMeasurementRNG(seed);
          recorded.ReseedMeasurementRNG(seed);
          SimulatorBase::ExecutionRecord record;
          recorded().SetExecutionRecord(&record);
          const auto evolve = [&](Simulator& state) {
            if (overload == 0) state().Evolve(layout, {}, noise);
            if (overload == 1) state().Evolve(std::vector<CircuitLayout>{layout}, {}, noise);
            if (overload == 2) state().Evolve(*state().PrepareCircuit(layout), {}, noise);
          };
          evolve(ordinary);
          evolve(recorded);
          EXPECT_EQ(ordinary().GetMeasurementRegister(), recorded().GetMeasurementRegister());
          EXPECT_EQ(ordinary().GetCycleIndex(), recorded().GetCycleIndex());
          ASSERT_FALSE(record.measurements.empty());
          // Density-matrix reset is a channel, not a sampled internal measurement.
          EXPECT_TRUE(std::any_of(record.operations.begin(), record.operations.end(),
              [](const auto& operation) { return operation.label == "RX"; }));
          EXPECT_TRUE(std::any_of(record.operations.begin(), record.operations.end(),
              [](const auto& operation) { return operation.label == "RY"; }));
          if (backend != "StabilizerState") {
            EXPECT_TRUE(std::any_of(record.operations.begin(), record.operations.end(),
                [](const auto& op) { return op.faultSlot != 0 && op.label.starts_with("Unitary(X)"); }));
          }
          for (const char first : std::string("IXYZ")) {
            for (const char second : std::string("IXYZ")) {
              const PauliOperator pauli{false, {{{0}, first}, {{1}, second}}};
              EXPECT_NEAR(ordinary().PeekPauliExpectation(pauli), recorded().PeekPauliExpectation(pauli), 1e-10);
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Parallel batches persist independent seeds that replay after a new process-style setup load.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, ParallelExportsReplayAcrossStorageFrames) {
  ApplyTestPathRedirects();
  DATA_PATH = GetTestDataPath() / "ParallelReplayCoverage";
  std::filesystem::remove_all(DATA_PATH);
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    const std::string name = "Memory(+X)";
    const std::string channel = "Unitary(Z)[GateLevel]";
    Experiment experiment(name, channel, {0.01, 0.01, 1},
        "ChannelInfidelity(WRST)", "None", {"Native"}, backend, false, false);
    experiment.UpdateNoiseParameter(0.01, 0);
    for (const auto count : {8U, 5U}) {
      experiment.Run(count, true);
      experiment.Export();
    }
    const auto path = DATA_PATH / Experiment::GetExperimentPath(name, "None", channel,
        "ChannelInfidelity(WRST)", backend, "Native");
    Noise noise(channel, {0.01, 0.01, 1});
    Encoding restored("None", backend);
    restored().LoadReplaySetup(path / "ReplaySetup", noise, backend);
    noise.localization().Initialize(restored, noise);
    noise.localization().UpdateNoiseParameter(0.01, 0);
    noise.localization().ConstructNoiseMap(restored, noise);
    Decoding decoder({"Native"});
    const auto file = path / ToScientificString(0.01) / TrialStorageFile(backend, 0, "data.bin.zst");
    const auto modified = std::filesystem::last_write_time(file);
    std::ifstream input(file, std::ios::binary);
    std::set<std::uint64_t> seeds;
    std::vector<TrialData> trials;
    double sum = 0;
    for (const auto count : {8U, 5U}) {
      ASSERT_TRUE(ReadCompressedTrialDataBatch(input, trials));
      ASSERT_EQ(trials.size(), count);
      for (const auto& trial : trials) {
        EXPECT_TRUE(seeds.insert(trial.randomSeed).second);
        const auto trace = restored().ReplayTrial(name, trial, noise, decoder, backend);
        EXPECT_TRUE(trace.accepted);
        EXPECT_DOUBLE_EQ(trace.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
        EXPECT_EQ(*trace.seed, trial.randomSeed);
        sum += trial.trialExpectation;
      }
    }
    EXPECT_FALSE(ReadCompressedTrialDataBatch(input, trials));
    EXPECT_EQ(std::filesystem::last_write_time(file), modified);
    const auto stats = ReadExperimentStatsFromFile(path / ToScientificString(0.01) /
        TrialStorageFile(backend, 0, "cumulative_stats.bin"));
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 13);
    EXPECT_DOUBLE_EQ(stats.totalExpectationSum, sum);
  }
  ApplyTestPathRedirects();
}
