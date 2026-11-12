////////////////////////////////////////////////////////////
/// @file test_circuit_trace.cpp
/// @brief Seeded replay, execution recording, and circuit/decoder visualization tests.
///
/// Exercises saved-trial replay, trace metadata and complete visualization
/// bundles. Tests check decoder diagnostics, shared frame and page reuse,
/// selection limits and preservation of the underlying trial records.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Decoding/MWPM.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Encoding/SteaneCode.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>
#include <Simulation/Visualization/Visualization.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <atomic>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <regex>
#include <set>
#include <sstream>
#include <test_paths.hpp>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for ideal expectations that equal one up to floating-point rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for probabilities and expectations computed along different but equivalent
///        floating-point paths, such as a replay against the original run.
////////////////////////////////////////////////////////////
constexpr double EVALUATION_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Slack, in diagram x units, when comparing a wire segment's printed end coordinates with an interval.
////////////////////////////////////////////////////////////
constexpr double WIRE_COORDINATE_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Materializes manifest layers solely for lossless reference comparisons.
///
/// @param path Frame-table filename.
/// @return Metadata and reconstructed Portable Network Graphics (PNG) paths in animation order.
/// @throws std::runtime_error If @p path cannot be opened.
////////////////////////////////////////////////////////////
static std::vector<std::pair<std::string, std::filesystem::path>> TestCircuitTraceFrames(
    const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Missing frame manifest.");
  }
  std::vector<std::pair<std::string, std::filesystem::path>> frames;
  std::string line;
  std::getline(file, line);
  while (std::getline(file, line)) {
    const auto last = line.rfind('\t'), before = line.rfind('\t', last - 1);
    const auto body = (path.parent_path() / line.substr(before + 1, last - before - 1)).lexically_normal();
    const auto header = line.substr(last + 1);
    auto output = body;
    if (header != "-") {
      const auto label = (path.parent_path() / header).lexically_normal();
      output = body.parent_path() /
          ("test-frame-" + std::to_string(std::hash<std::string>{}(body.string() + label.string())) + ".png");
      ComposePlotFrames({{body, label}}, {output});
    }
    frames.emplace_back(line.substr(0, before), output);
  }
  return frames;
}

////////////////////////////////////////////////////////////
/// @brief Reconstructs decoder frames and a test-only FFmpeg comparison timeline.
///
/// @param directory Trial directory containing the layer manifest.
/// @return Reconstructed PNG paths in playback order.
////////////////////////////////////////////////////////////
static std::vector<std::filesystem::path> TestCircuitTraceDecoderFrames(const std::filesystem::path& directory) {
  std::vector<std::filesystem::path> frames;
  std::ofstream timeline(directory / "test-decoder.ffconcat");
  timeline << "ffconcat version 1.0\n";
  for (const auto& [metadata, path] : TestCircuitTraceFrames(directory / "decoding_MWPM_frames.tsv")) {
    frames.push_back(path);
    timeline << "file " << ShellPath(path) << "\noption framerate 1\nduration 1\n";
  }
  return frames;
}

////////////////////////////////////////////////////////////
/// @brief Publication replaces complete artifacts without consuming another writer's temporary file.
///
/// Destination parents are created on demand. A blocked parent fails without
/// changing the existing artifact or leaving an owned staging directory behind.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, FramePublicationIsAtomic) {
  RenderScratch scratch;
  const auto source = scratch.directory / "source.png";
  const auto target = scratch.directory / "target.png";
  const auto partial = std::filesystem::path(target.string() + ".part");
  const auto ReadContents = [](const auto& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  RenderScratch::PublishBytes("first", source);
  RenderScratch::PublishBytes("second", target);
  EXPECT_EQ(ReadContents(target), "second");
  EXPECT_FALSE(std::filesystem::exists(partial));
  std::ofstream(partial) << "unfinished";
  RenderScratch::PublishBytes("third", target);
  EXPECT_EQ(ReadContents(target), "third");
  EXPECT_EQ(ReadContents(source), "first");
  EXPECT_EQ(ReadContents(partial), "unfinished");
  const auto nested = scratch.directory / "missing/target.png";
  RenderScratch::PublishBytes("bytes", nested);
  EXPECT_EQ(ReadContents(nested), "bytes");
  EXPECT_THROW(RenderScratch::PublishBytes("bytes", source / "target.png"), std::filesystem::filesystem_error);
  EXPECT_EQ(ReadContents(source), "first");
  EXPECT_EQ(ReadContents(target), "third");
  for (const auto& entry : std::filesystem::recursive_directory_iterator(scratch.directory)) {
    EXPECT_FALSE(entry.path().filename().string().starts_with("faultsim-render-"));
  }
  RenderScratch::Publish(source, target);
  EXPECT_EQ(ReadContents(target), "first");
  EXPECT_FALSE(std::filesystem::exists(source));
}

////////////////////////////////////////////////////////////
/// @brief Scratch stays under configured logs and cleans up on normal and exceptional exits.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, ScratchUsesLogsAndCleansUp) {
  std::filesystem::path completed;
  std::filesystem::path failed;
  {
    RenderScratch scratch;
    completed = scratch.directory;
    EXPECT_EQ(completed.parent_path(), std::filesystem::absolute(LOGGING_PATH / "Temporary"));
    std::ofstream(completed / "temporary") << "scratch";
  }
  EXPECT_FALSE(std::filesystem::exists(completed));
  EXPECT_THROW(
      ([&] {
        RenderScratch scratch;
        failed = scratch.directory;
        throw std::runtime_error("test unwind");
      }()),
      std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(failed));
  RenderScratch owner;
  const auto original = LOGGING_PATH;
  const auto blocked = owner.directory / "not-a-directory";
  std::ofstream(blocked) << "blocked";
  LOGGING_PATH = blocked;
  EXPECT_THROW((RenderScratch{}), std::filesystem::filesystem_error);
  LOGGING_PATH = original;
}

////////////////////////////////////////////////////////////
/// @brief Concurrent readers share mappings and release backing files without destroying the registry.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, PixelMappingsReleaseAfterLastConsumer) {
  RenderScratch scratch;
  const auto path = scratch.directory / "body.png";
  auto image = cairo_image_surface_create(CAIRO_FORMAT_RGB24, 32, 32);
  ASSERT_EQ(cairo_surface_write_to_png(image, path.c_str()), CAIRO_STATUS_SUCCESS);
  cairo_surface_destroy(image);
  PlotHeaderCache cache;
  std::promise<void> start;
  const auto ready = start.get_future().share();
  std::vector<std::future<std::shared_ptr<const PlotHeaderCache::Storage::Pixels>>> workers;
  for (int i = 0; i < 8; ++i) {
    workers.push_back(std::async(std::launch::async, [&] {
      ready.wait();
      std::size_t bytes = 0;
      return PlotFramesLoadLayer(*cache.storage, path, bytes);
    }));
  }
  start.set_value();
  std::vector<std::shared_ptr<const PlotHeaderCache::Storage::Pixels>> pixels;
  for (auto& worker : workers) {
    pixels.push_back(worker.get());
  }
  for (const auto& value : pixels) {
    EXPECT_EQ(value.get(), pixels.front().get());
  }
  EXPECT_EQ(cache.storage->generation, 1U);
  EXPECT_TRUE(cache.storage->headers.empty());
  EXPECT_EQ(cache.storage->liveBytes->load(), 32U * 32U * 4U);
  const auto raw = cache.storage->scratch->directory / "1.pixels";
  EXPECT_TRUE(std::filesystem::exists(raw));
  pixels.clear();
  EXPECT_FALSE(std::filesystem::exists(raw));
  EXPECT_EQ(cache.storage->liveBytes->load(), 0U);
  std::size_t bytes = 0;
  auto reloaded = PlotFramesLoadLayer(*cache.storage, path, bytes);
  EXPECT_EQ(cache.storage->generation, 2U);
  EXPECT_EQ(bytes, 32U * 32U * 4U);
  reloaded.reset();
  EXPECT_TRUE(std::filesystem::is_empty(cache.storage->scratch->directory));
  EXPECT_THROW(PlotFramesLoadLayer(*cache.storage, path / "missing", bytes), std::runtime_error);
  EXPECT_TRUE(cache.storage->headers.empty());
}

////////////////////////////////////////////////////////////
/// @brief Compositing releases finished layers during playback and unwinds partial animations.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, AnimationLayersReleaseAtLastUse) {
  RenderScratch scratch;
  const auto first = scratch.directory / "first.png", second = scratch.directory / "second.png";
  const auto header = scratch.directory / "header.png";
  for (const auto& path : {first, second, header}) {
    auto image = cairo_image_surface_create(CAIRO_FORMAT_RGB24, 32, (path == header) ? 8 : 32);
    auto context = cairo_create(image);
    cairo_set_source_rgb(context, 1, 1, 1);
    cairo_paint(context);
    ASSERT_EQ(cairo_surface_write_to_png(image, path.c_str()), CAIRO_STATUS_SUCCESS);
    cairo_destroy(context);
    cairo_surface_destroy(image);
  }
  PlotHeaderCache cache;
  std::size_t frame = 0;
  ASSERT_NO_THROW(ComposePlotFrames(
      {{first, header}, {second, header}, {second, header}},
      {},
      {},
      &cache,
      [&](int, int, const PlotFrameProducer& produce) {
        if (frame > 0) {
          EXPECT_TRUE(cache.storage->loaded.at(first).expired());
        }
        produce([](const std::string&) {});
        ++frame;
      }));
  EXPECT_EQ(frame, 3U);
  EXPECT_EQ(cache.storage->generation, 3U);
  EXPECT_EQ(cache.storage->liveBytes->load(), 0U);
  EXPECT_TRUE(std::filesystem::is_empty(cache.storage->scratch->directory));
  EXPECT_THROW(
      ComposePlotFrames(
          {{first, header}, {first, header}},
          {},
          {},
          &cache,
          [](int, int, const PlotFrameProducer&) { throw std::runtime_error("closed encoder"); }),
      std::runtime_error);
  EXPECT_EQ(cache.storage->liveBytes->load(), 0U);
  EXPECT_TRUE(std::filesystem::is_empty(cache.storage->scratch->directory));
}

////////////////////////////////////////////////////////////
/// @brief Checks live-wire coverage independently of how adjacent drawing segments are merged.
///
/// @param tex Generated circuit source.
/// @param row Wire row to inspect.
/// @param first Start of the required horizontal interval.
/// @param last End of the required horizontal interval.
/// @return True when one generated wire segment covers the interval.
////////////////////////////////////////////////////////////
static bool WireCovers(const std::string& tex, std::size_t row, double first, double last) {
  static const std::regex interval(R"(\(([-0-9.]+),([0-9]+)\) -- \(([-0-9.]+),([0-9]+)\))");
  std::istringstream lines(tex);
  std::string line;
  while (std::getline(lines, line)) {
    if (!line.starts_with("\\draw[fsWire]")) {
      continue;
    }
    for (auto it = std::sregex_iterator(line.begin(), line.end(), interval); it != std::sregex_iterator(); ++it) {
      if (std::stoull((*it)[2]) == row && std::stoull((*it)[4]) == row &&
          std::stod((*it)[1]) <= first + WIRE_COORDINATE_TOLERANCE &&
          std::stod((*it)[3]) >= last - WIRE_COORDINATE_TOLERANCE) {
        return true;
      }
    }
  }
  return false;
}

////////////////////////////////////////////////////////////
/// @brief Compares every decoded animation frame and presentation timestamp.
///
/// @param first First MP4 to decode.
/// @param second Second MP4 to compare frame by frame.
////////////////////////////////////////////////////////////
static void ExpectAnimationPixelsEqual(const std::filesystem::path& first, const std::filesystem::path& second) {
  std::vector<std::string> hashes;
  for (const auto& path : {first, second}) {
    const auto checksum = path.parent_path() / "comparison.md5";
    ASSERT_EQ(
        RunShellCommand(
            "ffmpeg -v error -y -i " + ShellPath(path) + " -pix_fmt rgba -f framemd5 " + ShellPath(checksum)),
        0);
    std::ifstream file(checksum);
    std::string line;
    std::string data;
    while (std::getline(file, line)) {
      if (!line.starts_with('#')) {
        data += line + '\n';
      }
    }
    ASSERT_FALSE(data.empty());
    hashes.push_back(data);
  }
  EXPECT_EQ(hashes.front(), hashes.back());
}

////////////////////////////////////////////////////////////
/// @brief Recording preserves seeded measurements and the final two-qubit state on every backend.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, RecordingPreservesSeededExecutionAndResetState) {
  const CircuitLayout layout = {
      {{"H", {{0}}}},
      {{"CX", {{0}, {1}}}},
      {{"MZ", {{0}, {1}}}},
      {{"RX", {{0}}}},
      {{"RY", {{1}}}},
      {{"MX", {{0}}}},
      {{"MY", {{1}}}},
      {}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (std::uint64_t seed = 1; seed <= 12; ++seed) {
      SCOPED_TRACE(backend + "/" + std::to_string(seed));
      Simulator ordinary(backend, 2);
      Simulator recorded(backend, 2);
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
          EXPECT_NEAR(
              ordinary().PeekPauliExpectation(pauli), recorded().PeekPauliExpectation(pauli), EVALUATION_TOLERANCE);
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
TEST(CircuitTraceTest, ConditioningRetainsPrecollapseProbabilityAndSign) {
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
/// @brief Fixed-fault execution accepts noiseless direct, mitigation, and quantum error correction (QEC) protocols
///        without resampling faults.
///
/// The saved surface-code decoder data is removed first, so the first trace builds the decoder and must still match
/// a repeated trace, including the cycle each detector is drawn at.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, FixedFaultExecutionPreservesIdealAndExplicitInitialization) {
  ApplyTestPathRedirects();
  for (const std::string scheme : {"None", "CliNR(1|1)", "SteaneCode(1|1)", "RotatedSurfaceCode(3)"}) {
    const std::string decoderName = (scheme.starts_with("RotatedSurfaceCode") ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
    for (const bool explicitPreparation : {false, true}) {
      SCOPED_TRACE(scheme + (explicitPreparation ? "/explicit" : "/cached"));
      const std::string identifier =
          (explicitPreparation ? "CircuitTraceMemoryExplicit_n1" : "CircuitTraceMemoryCached_n1");
      CircuitLayout layout = {{{"I", {{0}}}}};
      if (explicitPreparation) {
        layout.insert(layout.begin(), {{"RZ", {{0}}}});
        layout.push_back({{"MZ", {{0}}}});
      }
      Noise noise("Unitary(Z)[GateLevel]", {0.0, 0.0, 1});
      Encoding encoding(scheme);
      const PauliEigenstate initial = {{{0}, {'Z', true}}};
      encoding().Initialize(
          {{identifier, layout}},
          {{initial, {{PauliOperator{false, {}}, identifier}}}},
          noise,
          explicitPreparation,
          explicitPreparation,
          "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(0.0, 0);
      if (decoderName == "MWPM") {
        for (const bool coalesce : {false, true}) {
          for (const auto& [initialization, observable, circuit] :
               ResolveFaultOutcomeCacheContexts(encoding(), identifier, coalesce)) {
            std::filesystem::remove(BuildFaultOutcomeCachePath(encoding(), noise, circuit, initialization, observable));
            std::filesystem::remove_all(
                BuildMWPMTopologyCacheRoot(encoding(), noise, circuit, initialization, observable));
          }
        }
      }
      Decoding decoding({decoderName});
      const auto description = encoding().DescribeCircuit(identifier, noise, "StabilizerState");
      EXPECT_FALSE(description.wires.empty());
      const auto trace = encoding().TraceFaultConfiguration(identifier, {}, noise, decoding, "StabilizerState", 42);
      ASSERT_TRUE(trace.accepted);
      ASSERT_TRUE(trace.expectations.contains(decoderName));
      EXPECT_NEAR(trace.expectations.at(decoderName), 1.0, ROUNDING_TOLERANCE);
      EXPECT_FALSE(trace.execution.operations.empty());
      const auto repeated = encoding().TraceFaultConfiguration(identifier, {}, noise, decoding, "StabilizerState", 42);
      EXPECT_EQ(CircuitTrajectoryKey(trace), CircuitTrajectoryKey(repeated));
      for (std::uint64_t seed = 1; seed <= 12; ++seed) {
        const auto memory =
            encoding().TraceFaultConfiguration(identifier, {}, noise, decoding, "StabilizerState", seed);
        ASSERT_TRUE(memory.accepted);
        EXPECT_NEAR(memory.expectations.at(decoderName), 1.0, ROUNDING_TOLERANCE) << seed;
      }
      const auto ordinary = encoding().Run(noise, decoding, "StabilizerState");
      EXPECT_NEAR(
          ordinary.acceptedTrials.at(decoderName).at(identifier).at(0).trialExpectation, 1.0, ROUNDING_TOLERANCE);
      if (!explicitPreparation && (scheme == "CliNR(1|1)" || scheme == "RotatedSurfaceCode(3)")) {
        const auto directory = GetTestResultsPath() / "CircuitTraceProtocols" / encoding().GetEncodingIdentifier(true);
        ASSERT_NO_THROW(RenderConceptualCircuit(description, directory / "Conceptual", TEST_PLOT_DARK_MODE));
        ASSERT_NO_THROW(RenderCircuitTrace(
            description, trace, directory / "Execution", 1, 1, "TestFixture", "png", TEST_PLOT_DARK_MODE));
      }
      for (const auto& control : trace.controls) {
        EXPECT_LT(control.measurement, trace.execution.measurements.size());
        bool found = false;
        for (const auto& operation : trace.execution.operations) {
          if (operation.cycle != control.cycle || !operation.ideal) {
            continue;
          }
          for (const auto& qubit : operation.qubits) {
            if (control.correction.second.contains(qubit) &&
                operation.label == std::string(1, control.correction.second.at(qubit))) {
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
TEST(CircuitTraceTest, ResetRecordsFollowNativeEntangledCollapse) {
  for (const char basis : {'X', 'Y', 'Z'}) {
    for (std::uint64_t seed = 1; seed <= 32; ++seed) {
      SCOPED_TRACE(std::string(1, basis) + "/" + std::to_string(seed));
      Simulator state("StabilizerState", 2);
      state().RegisterQubits({{0}, {1}});
      state.ReseedMeasurementRNG(seed);
      SimulatorBase::ExecutionRecord record;
      state().SetExecutionRecord(&record);
      state().Evolve(
          CircuitLayout{
              {{"H", {{0}}}},
              {{"CX", {{0}, {1}}}},
              {{std::string("R") + basis, {{0}}}},
              {{std::string("M") + basis, {{1}}}}});
      ASSERT_EQ(record.measurements.size(), 2U);
      EXPECT_TRUE(record.measurements[0].reset);
      EXPECT_EQ(record.measurements[0].basis, basis);
      EXPECT_DOUBLE_EQ(record.measurements[0].probability, 0.5);
      EXPECT_EQ(record.measurements[0].eigenvalue, ((basis == 'Y') ? -1 : 1) * record.measurements[1].eigenvalue);
      EXPECT_DOUBLE_EQ(record.measurements[1].probability, 1.0);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Visible trajectories distinguish branch probabilities and rejection but ignore the seed.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TrajectoryIdentityIncludesOutcomesAndIgnoresSeed) {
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
TEST(CircuitTraceTest, MatchingDiagnosticsPreserveOrdinaryDecoderDecision) {
  Noise noise("Depolarizing", {0.01, 0.01, 1});
  const Detector first{{{0}, {0}}}, second{{{1}, {1}}};
  FaultEvent boundary;
  FaultEvent connecting;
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
      EXPECT_TRUE(std::any_of(diagnostic.edges.begin(), diagnostic.edges.end(), [](const auto& edge) {
        return edge.selected;
      }));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A physical surface-code fault produces the same logical decision with and without graph diagnostics.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, SurfaceFaultProducesMeasuredSyndromeAndMatchingView) {
  Circuit circuit(
      "Memory(+Z)",
      "Depolarizing[GateLevel(0)]",
      {0.001, 0.001, 1},
      "ChannelInfidelity(WRST)",
      "RotatedSurfaceCode(3)",
      {"MWPM"},
      "StabilizerState",
      true);
  auto& noise = circuit().noise;
  noise.localization().UpdateNoiseParameter(0.001, 1);
  noise.localization().ConstructNoiseMap(circuit().encoding, noise);
  circuit().decoding.RefreshDecoderWeights(circuit().encoding, noise, circuit().GetCircuitIdentifier());
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto location = std::find_if(schedule.begin(), schedule.end(), [](const auto& item) {
    return item.first.qubits.size() == 1 && item.first.qubits.front().size() == 4 &&
        item.first.qubits.front().back() == 0;
  });
  ASSERT_NE(location, schedule.end());
  SampledFaultConfiguration faults;
  faults[location->first.cycleIndex].second.first.push_back(std::distance(schedule.begin(), location));
  faults[location->first.cycleIndex].second.second.push_back(GetSerializedFaultOperationLabelIndexMap().at("X"));
  const auto trace = circuit().encoding().TraceFaultConfiguration(
      "Memory(+Z)", faults, noise, circuit().decoding, "StabilizerState", 31);
  ASSERT_TRUE(trace.accepted);
  ASSERT_TRUE(trace.decoders.contains("MWPM"));
  Decoding contextOnly({"MWPM"});
  const auto contextTrace =
      circuit().encoding().TraceFaultConfiguration("Memory(+Z)", faults, noise, contextOnly, "StabilizerState", 31);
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
  EXPECT_EQ(
      (std::map<QubitCoordinates, std::vector<char>>(ordinary.begin(), ordinary.end())), diagnostic.predictedFlips);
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
  Noise noise("Depolarizing[GateLevel(0)]", {0.001, 0.001, 1});
  Encoding encoding("SteaneCode(1|3)");
  const std::string id = "NativeObservable_n1";
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  encoding().Initialize(
      {{id, CircuitLayout{{{"I", {{0}}}}}}},
      {{initial, {{PauliOperator{false, {{{0}, 'Z'}}}, id}}}},
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.001, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
  Decoding decoding({"Native", "MWPM"});
  const auto trace = encoding().TraceFaultConfiguration(id, {}, noise, decoding, "StabilizerState", 42);
  ASSERT_TRUE(trace.accepted);
  const auto ordinary = encoding().Run(noise, decoding, "StabilizerState");
  EXPECT_DOUBLE_EQ(ordinary.acceptedTrials.at("NATIVE").at(id).at(0).trialExpectation, trace.expectations.at("NATIVE"));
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
    EXPECT_LE(branch.probability, 1 + EVALUATION_TOLERANCE);
    sums[{branch.block, branch.family}] += branch.probability;
    for (const auto& [q, letter] : branch.correction.second) {
      EXPECT_EQ(letter, (branch.family == DetectorFamily::X_CHECK) ? 'Z' : 'X');
    }
  }
  ASSERT_EQ(sums.size(), 2U);
  for (const auto& [key, sum] : sums) {
    EXPECT_NEAR(sum, 1, EVALUATION_TOLERANCE);
  }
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
/// @brief Unmeasured artificial references are display-only and never hide real defects.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, SteaneOmitsOnlyInactiveArtificialReferenceNodes) {
  ////////////////////////////////////////////////////////////
  /// @struct TraceSteane
  /// @brief Exposes display completion for isolated diagnostic fixtures.
  ////////////////////////////////////////////////////////////
  struct TraceSteane : SteaneCode {
      using SteaneCode::CompleteCircuitTrace;
      using SteaneCode::SteaneCode;
  };
  TraceSteane encoding("1|3");
  for (const bool fired : {false, true}) {
    for (const bool selected : {false, true}) {
      for (const bool synthetic : {false, true}) {
        CircuitExecutionTrace trace;
        auto& diagnostic = trace.decoders["MWPM"];
        Detector detector;
        detector.family = DetectorFamily::X_CHECK;
        detector[{7, 0}] = {4};
        diagnostic.detectors = {detector};
        diagnostic.edges.push_back({0, std::nullopt, 20, selected, {}, synthetic});
        if (fired) {
          diagnostic.flips = {0};
        }
        diagnostic.predictedFlips[{0}] = {'X'};
        encoding.CompleteCircuitTrace(trace);
        EXPECT_EQ(diagnostic.detectors.empty(), synthetic && !fired && !selected);
        EXPECT_EQ(diagnostic.edges.empty(), synthetic && !fired && !selected);
        EXPECT_EQ(diagnostic.predictedFlips.at({0}), std::vector<char>{'X'});
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every Steane memory basis resolves measured minimum-weight perfect matching (MWPM) nodes after replay
///        setup reload.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, SteaneMatchingReplayResolvesAllMemoryBases) {
  for (const std::string basis : {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}) {
    SCOPED_TRACE(basis);
    const auto identifier = "Memory(" + basis + ")";
    Circuit circuit(
        identifier,
        "Depolarizing[GateLevel]",
        {0.001, 0.001, 1},
        "ChannelInfidelity(AVG)",
        "SteaneCode(1|3)",
        {},
        "StabilizerState",
        true);
    const auto setup = GetTestDataPath() / "SteaneMatchingReplay" / basis;
    std::filesystem::remove_all(setup);
    circuit().encoding().SaveReplaySetup(setup, identifier);
    circuit().encoding().LoadReplaySetup(setup, circuit().noise, "StabilizerState");
    circuit().noise.localization().Initialize(circuit().encoding, circuit().noise);
    circuit().decoding = Decoding({"MWPM"});
    ASSERT_TRUE(circuit().encoding().CheckDecoderSupport(circuit().decoding.GetDecoderIdentifiers()));
    circuit().decoding.Initialize(circuit().encoding, circuit().noise, circuit().GetCircuitIdentifier());
    circuit().noise.localization().UpdateNoiseParameter(0.001, 0);
    circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
    const auto trace = circuit().encoding().TraceFaultConfiguration(
        identifier, {}, circuit().noise, circuit().decoding, "StabilizerState", 42);
    ASSERT_TRUE(trace.decoders.contains("MWPM"));
    EXPECT_NEAR(trace.expectations.at("MWPM"), 1, ROUNDING_TOLERANCE);
    const auto& diagnostic = trace.decoders.at("MWPM");
    ASSERT_FALSE(diagnostic.detectors.empty());
    ASSERT_EQ(diagnostic.executionCycles.size(), diagnostic.detectors.size());
    for (const auto& cycle : diagnostic.executionCycles) {
      EXPECT_TRUE(cycle.has_value());
    }
    EXPECT_TRUE(diagnostic.flips.empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief Reload reproduces ideal Steane preparation states, measurement histories and detector metadata.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, SteanePreparationSurvivesIndependentReload) {
  RenderScratch scratch;
  Circuit original(
      "Memory(AVG)",
      "Depolarizing[GateLevel]",
      {0.001, 0.001, 1},
      "ChannelInfidelity(AVG)",
      "SteaneCode(1|3)",
      {},
      "StabilizerState",
      true);
  original().encoding().SaveReplaySetup(scratch.directory, original().GetCircuitIdentifier());
  const auto expected = nlohmann::json::parse(
      dynamic_cast<const ErrorCorrectionCodeBase&>(original().encoding()).GetDecoderCacheIdentity());
  for (int repetition = 0; repetition < 3; ++repetition) {
    Circuit restored(
        "Memory(+X)",
        "Depolarizing[GateLevel]",
        {0.001, 0.001, 1},
        "ChannelInfidelity(AVG)",
        "SteaneCode(1|3)",
        {},
        "StabilizerState",
        true);
    restored().encoding().LoadReplaySetup(scratch.directory, restored().noise, "StabilizerState");
    const auto actual = nlohmann::json::parse(
        dynamic_cast<const ErrorCorrectionCodeBase&>(restored().encoding()).GetDecoderCacheIdentity());
    EXPECT_TRUE(actual.at("preparations") == expected.at("preparations"));
    EXPECT_TRUE(actual.at("detectors") == expected.at("detectors"));
    EXPECT_TRUE(actual.at("circuit") == expected.at("circuit"));
    EXPECT_TRUE(actual == expected);
  }
}

////////////////////////////////////////////////////////////
/// @brief Fresh nonzero-fault Steane contributions survive independent model reconstruction.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, SteaneCalibrationSurvivesIndependentReload) {
  RenderScratch scratch;
  for (const std::string channel : {"Depolarizing", "AmplitudeDamping", "Unitary(Z)"}) {
    const auto noise = channel + "[GateLevel]";
    Circuit original(
        "Memory(AVG)",
        noise,
        {0.001, 0.001, 1},
        "ChannelInfidelity(AVG)",
        "SteaneCode(1|3)",
        {"MWPM"},
        "StabilizerState",
        true);
    const auto setup = scratch.directory / SanitizeFilenameToken(channel);
    original().encoding().SaveReplaySetup(setup, original().GetCircuitIdentifier());
    for (const std::size_t count : {1U, 3U}) {
      original().noise.localization().UpdateNoiseParameter(0.001, count);
      original().noise.localization().ConstructNoiseMap(original().encoding, original().noise);
      original().decoding.RefreshDecoderWeights(
          original().encoding, original().noise, original().GetCircuitIdentifier());
      std::vector<EncodingRunResult> results;
      for (int sample = 0; sample < 4; ++sample) {
        results.push_back(original().Run("StabilizerState"));
        ASSERT_EQ(results.back().acceptedTrials.at("MWPM").size(), 6U);
      }
      Circuit copied = original;
      for (const auto& [context, firstTrial] : results.front().acceptedTrials.at("MWPM")) {
        (void)firstTrial;
        SCOPED_TRACE(channel + " " + context + " k=" + std::to_string(count));
        Circuit restored(
            context,
            noise,
            {0.001, 0.001, 1},
            "ChannelInfidelity(AVG)",
            "SteaneCode(1|3)",
            {},
            "StabilizerState",
            true);
        restored().encoding().LoadReplaySetup(setup, restored().noise, "StabilizerState");
        restored().noise.localization().Initialize(restored().encoding, restored().noise);
        restored().noise.localization().UpdateNoiseParameter(0.001, count);
        restored().noise.localization().ConstructNoiseMap(restored().encoding, restored().noise);
        restored().decoding = Decoding({"MWPM"});
        restored().decoding.Initialize(restored().encoding, restored().noise, context);
        for (const auto& result : results) {
          const auto& trial = result.acceptedTrials.at("MWPM").at(context).at(0);
          SCOPED_TRACE("seed=" + std::to_string(trial.randomSeed));
          for (auto* replayCircuit : {&original, &copied, &restored}) {
            for (int repeat = 0; repeat < 2; ++repeat) {
              const auto replay = (*replayCircuit)().encoding().ReplayTrial(
                  context, trial, (*replayCircuit)().noise, (*replayCircuit)().decoding, "StabilizerState");
              ASSERT_TRUE(replay.accepted);
              EXPECT_NEAR(replay.expectations.at("MWPM"), trial.trialExpectation, EVALUATION_TOLERANCE);
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Metadata validation happens before expensive output generation.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, UnresolvedPhysicalDetectorFailsBeforeRendering) {
  CircuitDiagramDescription description;
  CircuitExecutionTrace trace;
  auto& diagnostic = trace.decoders["MWPM"];
  Detector detector;
  detector.family = DetectorFamily::X_CHECK;
  detector[{7, 0}] = {4};
  diagnostic.detectors = {detector};
  const auto root = GetTestResultsPath() / "UnresolvedPhysicalDetector";
  EXPECT_THROW(
      RenderCircuitTraces(description, {{trace, root / "record", "Test"}}, root / "cache", "png", true),
      std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(root / "record/circuit.pdf"));
  EXPECT_FALSE(std::filesystem::exists(root / "record/topology_frames"));
}

////////////////////////////////////////////////////////////
/// @brief Traces without a decoder do not acquire synthetic decoding artifacts.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, NoDecoderProducesNoAdditionalView) {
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
/// @brief Exploded layers preserve supplied detector-event bits independently of persistent negative syndromes.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, DetectorLayersPreserveEventBitsAndGroupNativeRounds) {
  CircuitDiagramDescription description;
  description.positions = {{{0}, {0, 3}}, {{1}, {-2, 0}}, {{2}, {2, 0}}, {{3}, {0, 1}}};
  const std::vector<std::vector<QubitCoordinates>> supports = {{{0}, {3}}, {{1}, {3}}, {{2}, {3}}};
  DecoderDiagnostic diagnostic;
  for (unsigned round = 0; round < 2; ++round) {
    for (unsigned check = 0; check < 3; ++check) {
      Detector detector;
      detector.family = DetectorFamily::X_CHECK;
      detector[{static_cast<std::uint16_t>(check)}] = {round};
      diagnostic.detectors.push_back(detector);
      diagnostic.spatialSupports.push_back(supports[check]);
      diagnostic.executionCycles.push_back(10 + 10 * round + check);
    }
  }
  // Check zero stays negative in round two, so its second event is zero.
  // Check one changes in round two, so its second event is one.
  diagnostic.flips = {0, 4};
  const auto directory = GetTestResultsPath() / "DetectorLayerEvents";
  std::filesystem::create_directories(directory);
  const auto prefix = directory / "native";
  ASSERT_NO_THROW(RenderDetectorLayers(description, diagnostic, prefix, "Native event fixture", "png", true));
  std::ifstream rows(prefix.string() + "_layers.tsv");
  std::string row;
  std::getline(rows, row);
  std::size_t count = 0;
  while (std::getline(rows, row)) {
    std::istringstream input(row);
    std::size_t detector;
    std::size_t layer;
    double cycle;
    double x;
    double y;
    bool fired;
    input >> detector >> layer >> cycle >> x >> y >> fired;
    ASSERT_TRUE(input);
    EXPECT_EQ(detector, count);
    EXPECT_EQ(layer, count / 3 + 1);
    EXPECT_EQ(fired, count == 0 || count == 4);
    ++count;
  }
  EXPECT_EQ(count, 6U);
  std::ifstream script(prefix.string() + ".gnuplot");
  const std::string source(std::istreambuf_iterator<char>(script), {});
  EXPECT_EQ(source.find("Not a matching graph"), std::string::npos);
  EXPECT_EQ(source.find("Time increases upward"), std::string::npos);
  EXPECT_NE(source.find("Round 1"), std::string::npos);
  EXPECT_NE(source.find("with points pt 7 ps 1.75"), std::string::npos);
  EXPECT_NE(source.find("lw 1.3 dt 2"), std::string::npos);
  EXPECT_NE(source.find(",530 background"), std::string::npos);
  EXPECT_EQ(source.find("size 1250,"), std::string::npos);
  EXPECT_EQ(source.find("lc rgb '#e8c547'"), std::string::npos);
  EXPECT_EQ(diagnostic.flips, (std::vector<std::uint64_t>{0, 4}));
}

////////////////////////////////////////////////////////////
/// @brief A deterministic failed verification ends the fixed-fault attempt without drawing a replacement.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, RejectedFixedFaultAttemptStopsBeforeTeleportation) {
  Noise noise("Unitary(X)[GateLevel(1|1|SPAM)]", {0.01, 0.01, 1});
  Encoding encoding("CliNR(1|1)");
  const std::string identifier = "CircuitTraceRejection_n1";
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  encoding().Initialize(
      {{identifier, CircuitLayout{{{"H", {{0}}}}, {{"H", {{0}}}}}}},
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
TEST(CircuitTraceTest, DeferredRenderingProducesAllSupportedViews) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceRendering");
  CircuitDiagramDescription description;
  description.circuitConfig = "Diagnostic(+Z)";
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 1}}};
  description.preparation = {{{"RZ", {{0}, {1}}}}};
  CircuitExecutionTrace trace;
  trace.circuitConfig = description.circuitConfig;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "H", {{0}}, false, 0},
      {1, "CX", {{0}, {1}}, false, 0},
      {2, "X", {{1}}, false, 1},
      {3, "MZ", {{0}, {1}}, false, 0},
      {4, "X", {{1}}, true, 0}};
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
      const std::string background = (dark ? "background rgb 'black'" : "background rgb 'white'");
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
  ASSERT_NO_THROW(
      RenderCircuitTrace(description, trace, directory, 2, 10, "RejectedSource", "png", TEST_PLOT_DARK_MODE));
  for (const std::string file :
       {"circuit.tex", "circuit.pdf", "topology.mp4", "topology.png", "decoding_MWPM.mp4", "decoding_MWPM.png"}) {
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
/// @brief A short continuation page preserves top-entry control spacing and the shared Portable Document Format
///        (PDF) width.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, ContinuationPageReservesClassicalControlApproach) {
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
  EXPECT_TRUE(WireCovers(continuation, 1, 1.3, 2.1));
  EXPECT_NE(text.find("\\documentclass[multi=circuitpage,border=4mm]{standalone}"), std::string::npos);
  EXPECT_NE(text.find("\\pdfrefxform\\csname circuitform0\\endcsname\\hfil"), std::string::npos);
  EXPECT_NE(text.find("\\immediate\\pdfxform\\circuitbox"), std::string::npos);
  EXPECT_EQ(text.find("circuit-width.tex"), std::string::npos);
  EXPECT_EQ(text.find("\\newbox\\csname"), std::string::npos);
  EXPECT_LT(text.rfind("\\end{tikzpicture}"), text.find("\\begin{circuitpage}"));
  EXPECT_EQ(text.find("\\newpage"), std::string::npos);
  std::vector<CircuitRenderRecord> records;
  for (std::size_t i = 0; i < 4; ++i) {
    records.emplace_back(trace, directory / "Batch" / std::to_string(i), "Fixture");
  }
  ASSERT_NO_THROW(RenderCircuitTraces(description, records, directory / "Batch/PageCache", "png", TEST_PLOT_DARK_MODE));
  EXPECT_GT(std::filesystem::file_size(directory / "Batch/0/circuit.pdf"), 100U);
  EXPECT_TRUE(
      std::filesystem::exists(directory / "Batch/PageCache/0/resolved.metrics") ||
      std::filesystem::exists(directory / "Batch/0/circuit-assembly.tex"));
}

////////////////////////////////////////////////////////////
/// @brief Compact columns fill available page width while preserving every gate in execution order.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, PaginationPacksCompactColumnsByWidth) {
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
/// @brief Wide multipage circuits retain vector forms and bounded live TeX box storage.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, WideCircuitUsesOneVectorFormPerPage) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceWideForms");
  CircuitDiagramDescription description;
  description.circuitConfig = "WideCircuit";
  for (std::size_t q = 0; q < 105; ++q) {
    description.wires.push_back({static_cast<std::uint16_t>(q)});
  }
  description.conceptualOperations.push_back({0, "RZ", description.wires, true, 0});
  for (std::size_t cycle = 1; cycle <= 6; ++cycle) {
    std::vector<QubitCoordinates> pairs;
    for (std::size_t q = 0; q < 35; ++q) {
      pairs.push_back(description.wires[q]);
      pairs.push_back(description.wires[q + 70]);
    }
    description.conceptualOperations.push_back({cycle, "CX", pairs, false, 0});
  }
  description.conceptualOperations.push_back({7, "MZ", description.wires, false, 0});
  ASSERT_NO_THROW(RenderConceptualCircuit(description, directory, TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  const auto Count = [&](const std::string& needle) {
    std::size_t total = 0;
    std::size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
      ++total;
      pos += needle.size();
    }
    return total;
  };
  const auto pages = Count("\\begin{tikzpicture}");
  EXPECT_GT(pages, 5U);
  EXPECT_EQ(Count("\\immediate\\pdfxform\\circuitbox"), pages);
  EXPECT_EQ(Count("\\begin{circuitpage}"), pages);
  EXPECT_EQ(Count("\\pdfrefxform"), pages);
  EXPECT_EQ(Count("\\newbox"), 1U);
  EXPECT_EQ(text.find("includegraphics"), std::string::npos);
  EXPECT_NE(text.find("\\begin{pgfonlayer}{wires}"), std::string::npos);
  EXPECT_EQ(Count("\\draw[fsWire]"), pages * description.wires.size());
}

////////////////////////////////////////////////////////////
/// @brief Shared pages retain outcome differences, and a long trace's unique pages compile as one page-cache batch.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, BatchedVectorPagesPreserveTraceSpecificOutcomes) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceSharedPages");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  std::uint32_t state = 17;
  const std::array<std::string, 3> labels{"H", "X", "Z"};
  for (std::size_t cycle = 0; cycle < 460; ++cycle) {
    state = state * 1664525U + 1013904223U;
    trace.execution.operations.push_back({cycle, labels[(state >> 16) % 3], {{0}}, false, 0});
  }
  trace.execution.operations.push_back({460, "MZ", {{0}}, false, 0});
  trace.execution.measurements = {{460, {0}, 'Z', 1, 0.5, false, false}};
  trace.execution.endCycle = 461;
  for (const bool dark : {false, true}) {
    const auto directory = root / (dark ? "dark" : "light");
    std::vector<CircuitRenderRecord> records;
    records.emplace_back(trace, directory / "positive", "AcceptedSource");
    auto negative = trace;
    negative.execution.measurements.front().eigenvalue = -1;
    records.emplace_back(std::move(negative), directory / "negative", "AcceptedSource");
    std::atomic<std::size_t> completed{0};
    ASSERT_NO_THROW(
        RenderCircuitTraces(description, records, directory / "PageCache", "png", dark, [&] { ++completed; }));
    EXPECT_EQ(completed, 2U);
    std::ifstream summary(directory / "PageCache/summary.tsv");
    std::string heading;
    std::getline(summary, heading);
    std::size_t total = 0;
    std::size_t unique = 0;
    summary >> total >> unique;
    EXPECT_GT(unique, 16U);
    EXPECT_LT(unique, total);
    EXPECT_TRUE(
        std::filesystem::exists(directory / "PageCache/0/pages.pdf") ||
        std::filesystem::exists(directory / "PageCache/0/resolved.metrics"));
    for (const auto& [record, output, source] : records) {
      EXPECT_GT(std::filesystem::file_size(output / "circuit.pdf"), 100U);
      std::ifstream input(output / "circuit.tex");
      const std::string tex(std::istreambuf_iterator<char>(input), {});
      EXPECT_NE(
          tex.find((record.execution.measurements.front().eigenvalue == 1) ? "{+1 : 0.5}" : "{-1 : 0.5}"),
          std::string::npos);
      if (!std::filesystem::exists(directory / "PageCache/0/resolved.metrics")) {
        std::ifstream assembly(output / "circuit-assembly.tex");
        const std::string text(std::istreambuf_iterator<char>(assembly), {});
        EXPECT_NE(text.find("\\pdfximage page"), std::string::npos);
        EXPECT_EQ(text.find("\\begin{tikzpicture}"), std::string::npos);
      }
    }
    const auto positive = directory / "positive";
    const auto command = "cd " + ShellPath(positive) + " && pdflatex -interaction=nonstopmode -halt-on-error ";
    ASSERT_EQ(RunShellCommand(command + "-jobname=direct circuit.tex >direct-renderer.log 2>&1"), 0);
    std::ofstream dimensions(positive / "dimensions.tex");
    dimensions << "\\documentclass{article}\n\\begin{document}\n";
    for (std::size_t page = 1; page <= total / records.size(); ++page) {
      dimensions << "\\pdfximage page " << page << " {circuit.pdf}\\setbox0=\\hbox{\\pdfrefximage\\pdflastximage}\n"
                 << "\\pdfximage page " << page << " {direct.pdf}\\setbox2=\\hbox{\\pdfrefximage\\pdflastximage}\n";
      for (const std::string dimension : {"wd", "ht"}) {
        dimensions << "\\dimen0=\\" << dimension << "0\\advance\\dimen0 by-\\" << dimension << "2\n"
                   << "\\ifdim\\dimen0<0pt\\dimen0=-\\dimen0\\fi\n"
                   << "\\ifdim\\dimen0>0.02pt\\errmessage{Cached page dimensions differ}\\fi\n";
      }
    }
    dimensions << "\\end{document}\n";
    dimensions.close();
    ASSERT_EQ(RunShellCommand(command + "dimensions.tex >dimensions-renderer.log 2>&1"), 0);
    records.push_back(records.front());
    EXPECT_THROW(
        RenderCircuitTraces(description, records, directory / "PageCache", "png", dark), std::invalid_argument);
  }
  EXPECT_NO_THROW(RenderCircuitTraces(description, {}, root / "empty", "png", false));
  EXPECT_FALSE(std::filesystem::exists(root / "empty"));
}

////////////////////////////////////////////////////////////
/// @brief Shared topology layers preserve independent rendering pixels and timeline order.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, SharedTopologyFramesPreservePixelsAndSequence) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "SharedTopologyManifests' quoting");
  std::filesystem::remove_all(root);
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 0}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "H", {{0}}, true, 0}, {1, "CNOT", {{0}, {1}}, true, 0}, {2, "CNOT", {{0}, {1}}, true, 0}};
  trace.execution.endCycle = 3;
  const auto ReadContents = [](const auto& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  const auto Timeline = [](const auto& path) { return TestCircuitTraceFrames(path); };
  for (const bool dark : {false, true}) {
    const auto directory = root / (dark ? "dark" : "light");
    auto faulted = trace;
    faulted.execution.operations.push_back({1, "X", {{1}}, false, 1});
    std::vector<CircuitRenderRecord> records = {
        {trace, directory / "first", "First"},
        {trace, directory / "second", "Second"},
        {faulted, directory / "faulted", "Faulted"}};
    ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory / "baseline", 1, 1, "Baseline", "png", dark));
    std::atomic<unsigned> completed{0};
    ASSERT_NO_THROW(
        RenderCircuitTraces(description, records, directory / "PageCache", "png", dark, [&] { ++completed; }));
    EXPECT_EQ(completed, records.size());
    const auto baseline = directory / "baseline";
    std::size_t unique = 0;
    for (const auto& [record, destination, source] : records) {
      const auto script = ReadContents(destination / "topology_shared.gnuplot");
      std::size_t position = 0;
      const auto needle = "/TopologyFrames/body-";
      while ((position = script.find(needle, position)) != std::string::npos) {
        ++unique;
        ++position;
      }
    }
    EXPECT_LT(unique, 7U);
    EXPECT_GT(unique, 0U);
    const auto reference = Timeline(baseline / "topology_frames.tsv");
    for (const std::string name : {"first", "second"}) {
      const auto actual = Timeline(directory / name / "topology_frames.tsv");
      ASSERT_EQ(reference.size(), actual.size());
      for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_EQ(reference[i].first, actual[i].first);
        std::vector<std::string> pixels;
        for (const auto& path : {reference[i].second, actual[i].second}) {
          const auto hash = directory / "pixel.md5";
          ASSERT_EQ(
              RunShellCommand("ffmpeg -v error -y -i " + ShellPath(path) + " -pix_fmt rgba -f md5 " + ShellPath(hash)),
              0);
          pixels.push_back(ReadContents(hash));
        }
        EXPECT_EQ(pixels.front(), pixels.back());
        EXPECT_EQ(actual[i].second.parent_path(), directory / "TopologyFrames");
      }
      EXPECT_FALSE(std::filesystem::exists(directory / name / "topology_frames"));
      EXPECT_FALSE(std::filesystem::exists(directory / name / "topology.ffconcat"));
    }
    EXPECT_EQ(
        Timeline(directory / "faulted/topology_frames.tsv").front().second,
        Timeline(directory / "first/topology_frames.tsv").front().second);
    EXPECT_NE(ReadContents(directory / "faulted/topology_frames.tsv"), ReadContents(baseline / "topology_frames.tsv"));
    // Compare MP4 encoding against the standalone reference pipeline,
    // including decoded presentation times and frame count (framemd5 headers excluded).
    const auto input =
        "ffmpeg -v error -y -framerate 1 -i " + ShellPath(baseline / "topology_frames/frame-%06d.png") + " -frames:v 3";
    ASSERT_EQ(
        RunShellCommand(
            input + " -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart " +
            ShellPath(baseline / "reference.mp4")),
        0);
    for (const std::string extension : {"mp4"}) {
      std::vector<std::string> hashes;
      for (const auto& movie :
           {baseline / ("reference." + extension), directory / "first" / ("topology." + extension)}) {
        const auto checksum = baseline / "frames.md5";
        ASSERT_EQ(
            RunShellCommand(
                "ffmpeg -v error -y -i " + ShellPath(movie) + " -pix_fmt rgba -f framemd5 " + ShellPath(checksum)),
            0);
        std::istringstream lines(ReadContents(checksum));
        std::string line;
        std::string data;
        while (std::getline(lines, line)) {
          if (!line.starts_with('#')) {
            data += line + '\n';
          }
        }
        hashes.push_back(data);
      }
      EXPECT_EQ(hashes.front(), hashes.back()) << extension;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Single-frame and longer timelines retain every pixel and timestamp in both producer paths.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, AnimationPreservesShortAndLongSequences) {
  RenderScratch scratch;
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 0}}};
  for (const unsigned count : {1U, 32U}) {
    const auto directory = scratch.directory / std::to_string(count);
    CircuitExecutionTrace trace;
    trace.accepted = true;
    for (unsigned cycle = 0; cycle < count; ++cycle) {
      trace.execution.operations.push_back({cycle, (cycle % 2 ? "H" : "X"), {{0}}, true, 0});
    }
    trace.execution.endCycle = count;
    ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory / "standalone", 1, 1, "Fixture", "png", false));
    ASSERT_NO_THROW(RenderCircuitTraces(
        description, {{trace, directory / "shared", "Fixture"}}, directory / "PageCache", "png", false));
    const auto input = "ffmpeg -v error -y -framerate 1 -i " +
        ShellPath(directory / "standalone/topology_frames/frame-%06d.png") + " -frames:v " + std::to_string(count);
    ASSERT_EQ(
        RunShellCommand(
            input + " -filter_threads 1 -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart " +
            ShellPath(directory / "reference.mp4")),
        0);
    for (const std::string producer : {"standalone", "shared"}) {
      ExpectAnimationPixelsEqual(directory / "reference.mp4", directory / producer / "topology.mp4");
    }
    ExpectAnimationPixelsEqual(directory / "standalone/topology.mp4", directory / "shared/topology.mp4");
    for (const auto& file : std::filesystem::recursive_directory_iterator(directory)) {
      EXPECT_NE(file.path().extension(), ".gif");
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Encoder output failures propagate and prevent incomplete bundles from being reported as successful.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, AnimationOutputFailuresPropagate) {
  RenderScratch scratch;
  CircuitDiagramDescription description;
  description.wires = {{0}};
  description.positions = {{{0}, {0, 0}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "H", {{0}}, true, 0}};
  trace.execution.endCycle = 1;
  for (const std::string extension : {"mp4"}) {
    const auto directory = scratch.directory / extension;
    // An output directory is not a writable movie file.
    std::filesystem::create_directories(directory / ("topology." + extension));
    EXPECT_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", false), std::runtime_error);
  }
}

////////////////////////////////////////////////////////////
/// @brief Deferred strip producers retain ownership and match PNG alpha interpretation.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, LayerPixelsOutliveCacheAndMatchMixedAlphaPng) {
  RenderScratch scratch;
  const auto body = scratch.directory / "body.png", header = scratch.directory / "header.png";
  const auto output = scratch.directory / "composed.png", raw = scratch.directory / "reference.rgba";
  ASSERT_EQ(
      RunShellCommand(
          "ffmpeg -v error -y -f lavfi -i 'color=white:s=32x32,format=rgba' -frames:v 1 " + ShellPath(body)),
      0);
  ASSERT_EQ(
      RunShellCommand(
          "ffmpeg -v error -y -f lavfi -i 'color=red@0.5:s=32x16,format=rgba' -frames:v 1 " + ShellPath(header)),
      0);
  PlotFrameProducer produce;
  std::filesystem::path backing;
  {
    PlotHeaderCache cache;
    backing = cache.storage->scratch->directory;
    ASSERT_NO_THROW(ComposePlotFrames(
        {{body, header}}, {output}, {}, &cache, [&](int width, int height, const PlotFrameProducer& pixels) {
          EXPECT_EQ(width, 32);
          EXPECT_EQ(height, 32);
          produce = pixels;
        }));
    std::filesystem::remove(body);
    std::filesystem::remove(header);
  }
  EXPECT_TRUE(std::filesystem::exists(backing));
  ASSERT_TRUE(bool(produce));
  std::string actual;
  produce([&](std::string_view pixels) { actual.append(pixels); });
  ASSERT_EQ(
      RunShellCommand("ffmpeg -v error -y -i " + ShellPath(output) + " -pix_fmt rgba -f rawvideo " + ShellPath(raw)),
      0);
  std::ifstream input(raw, std::ios::binary);
  const std::string expected(std::istreambuf_iterator<char>(input), {});
  EXPECT_EQ(actual, expected);
  produce = {};
  EXPECT_FALSE(std::filesystem::exists(backing));
}

////////////////////////////////////////////////////////////
/// @brief Successive renders through one context share topology frames and report each bundle only after its PDF and
///        video are written; a repeated output directory is rejected.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, IncrementalContextSharesFramesAndWaitsForAnimations) {
  RenderScratch scratch;
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 1}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "H", {{0}}, false, 0}, {1, "X", {{1}}, true, 0}};
  trace.execution.endCycle = 3;
  std::atomic<unsigned> completed{0};
  CircuitRenderContext context(description, scratch.directory / "PageCache", "png", false, [&] {
    // The callback must not precede complete video and PDF publication.
    unsigned ready = 0;
    for (const auto* name : {"first", "second"}) {
      const auto output = scratch.directory / name;
      if (std::filesystem::exists(output / "circuit.pdf") && std::filesystem::exists(output / "topology.mp4") &&
          std::filesystem::file_size(output / "topology.mp4") > 0) {
        ++ready;
      }
    }
    EXPECT_GE(ready, completed.load() + 1);
    ++completed;
  });
  ASSERT_NO_THROW(context.Render({{trace, scratch.directory / "first", "AcceptedSource"}}));
  EXPECT_EQ(completed, 1u);
  const auto frameCount = std::distance(
      std::filesystem::directory_iterator(scratch.directory / "TopologyFrames"), std::filesystem::directory_iterator{});
  ASSERT_NO_THROW(context.Render({{trace, scratch.directory / "second", "AcceptedSource"}}));
  EXPECT_EQ(
      std::distance(
          std::filesystem::directory_iterator(scratch.directory / "TopologyFrames"),
          std::filesystem::directory_iterator{}),
      frameCount);
  EXPECT_EQ(completed, 2u);
  EXPECT_THROW(context.Render({{trace, scratch.directory / "first", "AcceptedSource"}}), std::invalid_argument);
  EXPECT_EQ(completed, 2u);
}

////////////////////////////////////////////////////////////
/// @brief Concurrent contexts reuse exact artwork and retain it after a context ends.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, InvocationSharesFramesAcrossContexts) {
  RenderScratch scratch;
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 1}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "H", {{0}}, false, 0}, {1, "X", {{1}}, true, 0}};
  trace.execution.endCycle = 3;
  auto& diagnostic = trace.decoders["MWPM"];
  Detector first;
  Detector second;
  first[{0}] = {1};
  second[{1}] = {2};
  diagnostic.detectors = {first, second};
  diagnostic.executionCycles = {1, 2};
  diagnostic.flips = {0};
  diagnostic.edges = {{0, 1, 1.0, true, {"X"}, false}};
  auto cache = std::make_shared<CircuitFrameCache>(scratch.directory / "Shared");
  const auto RenderToFolder = [&](const std::string& name) {
    CircuitRenderContext context(description, scratch.directory / name / "PageCache", "png", false, {}, cache);
    context.Render({{trace, scratch.directory / name, "same artwork"}});
  };
  auto a = std::async(std::launch::async, [&] { RenderToFolder("first"); });
  auto b = std::async(std::launch::async, [&] { RenderToFolder("second"); });
  ASSERT_NO_THROW(a.get());
  ASSERT_NO_THROW(b.get());
  const auto Count = [&] {
    return std::distance(
        std::filesystem::recursive_directory_iterator(scratch.directory / "Shared"),
        std::filesystem::recursive_directory_iterator{});
  };
  const auto initial = Count();
  ASSERT_NO_THROW(RenderToFolder("third"));
  EXPECT_EQ(Count(), initial);
  const auto ReadContents = [](const auto& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  const auto manifest = ReadContents(scratch.directory / "first/topology_frames.tsv");
  EXPECT_EQ(manifest, ReadContents(scratch.directory / "second/topology_frames.tsv"));
  EXPECT_EQ(manifest, ReadContents(scratch.directory / "third/topology_frames.tsv"));
  EXPECT_NE(manifest.find("Shared/TopologyFrames"), std::string::npos);

  const auto firstFrames = TestCircuitTraceDecoderFrames(scratch.directory / "first");
  EXPECT_EQ(firstFrames, TestCircuitTraceDecoderFrames(scratch.directory / "second"));
  EXPECT_EQ(firstFrames, TestCircuitTraceDecoderFrames(scratch.directory / "third"));
  EXPECT_FALSE(std::filesystem::exists(scratch.directory / "first/decoding_MWPM_frames"));
  for (const auto& path : firstFrames) {
    EXPECT_GT(std::filesystem::file_size(path), 0U);
  }

  diagnostic.flips = {1};
  diagnostic.edges.front().selected = false;
  ASSERT_NO_THROW(RenderToFolder("changed"));
  const auto baseline = scratch.directory / "changed-baseline";
  ASSERT_NO_THROW(
      RenderCircuitTraces(description, {{trace, baseline, "same artwork"}}, baseline / "PageCache", "png", false));
  bool different = false;
  const auto changedFrames = TestCircuitTraceDecoderFrames(scratch.directory / "changed");
  const auto baselineFrames = TestCircuitTraceDecoderFrames(baseline);
  ASSERT_EQ(changedFrames.size(), baselineFrames.size());
  ASSERT_EQ(changedFrames.size(), firstFrames.size());
  for (std::size_t i = 0; i < changedFrames.size(); ++i) {
    const auto actual = ReadContents(changedFrames[i]);
    EXPECT_EQ(actual, ReadContents(baselineFrames[i]));
    different |= (actual != ReadContents(firstFrames[i]));
  }
  EXPECT_TRUE(different);
  const auto retained = Count();
  cache.reset();
  EXPECT_TRUE(std::filesystem::exists(scratch.directory / "third/topology.mp4"));
  EXPECT_EQ(Count(), retained);  // Only temporary pixels disappear with the last owner.
}

////////////////////////////////////////////////////////////
/// @brief Different render settings and visible faults cannot reuse another context's pixels.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, InvocationSeparatesGeometryThemeAndFaults) {
  RenderScratch scratch;
  auto cache = std::make_shared<CircuitFrameCache>(scratch.directory / "Shared");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 1}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "H", {{0}}, false, 0}, {1, "X", {{1}}, true, 0}};
  trace.execution.endCycle = 2;
  const auto ReadContents = [](const auto& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  const auto Images = [](const auto& path) {
    std::vector<std::string> result;
    for (const auto& [metadata, image] : TestCircuitTraceFrames(path)) {
      result.push_back(image.string());
    }
    return result;
  };
  for (unsigned variant = 0; variant < 5; ++variant) {
    auto changed = description;
    auto record = trace;
    if (variant == 1) {
      changed.positions.at({1}) = {8, 3};
    }
    if (variant == 2) {
      record.execution.operations.back().faultSlot = 1;
    }
    // An unused coordinate changes the axis range without changing drawn qubits.
    if (variant == 4) {
      changed.positions.emplace(QubitCoordinates{9}, std::make_pair(12., 4.));
    }
    const bool dark = (variant == 3);
    const auto name = std::to_string(variant);
    CircuitRenderContext context(changed, scratch.directory / name / "PageCache", "png", dark, {}, cache);
    ASSERT_NO_THROW(context.Render({{record, scratch.directory / name, "fixture"}}));
    const auto baseline = scratch.directory / (name + "-baseline");
    ASSERT_NO_THROW(RenderCircuitTraces(changed, {{record, baseline, "fixture"}}, baseline / "PageCache", "png", dark));
    const auto actual = Images(scratch.directory / name / "topology_frames.tsv");
    const auto expected = Images(baseline / "topology_frames.tsv");
    ASSERT_FALSE(actual.empty());
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      EXPECT_EQ(ReadContents(actual[i]), ReadContents(expected[i]));
    }
    if (variant) {
      EXPECT_NE(actual, Images(scratch.directory / "0/topology_frames.tsv"));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A failed shared producer resolves later consumers' futures with the failure.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, InvocationPropagatesFrameFailure) {
  RenderScratch scratch;
  CircuitDiagramDescription description;
  description.wires = {{0}};
  description.positions = {{{0}, {0, 0}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "H", {{0}}, false, 0}};
  trace.execution.endCycle = 1;
  auto cache = std::make_shared<CircuitFrameCache>(scratch.directory / "Shared");
  std::filesystem::create_directories(scratch.directory / "first/topology.png");
  for (const auto* name : {"first", "second"}) {
    CircuitRenderContext context(description, scratch.directory / name / "PageCache", "png", false, {}, cache);
    EXPECT_THROW(context.Render({{trace, scratch.directory / name, "fixture"}}), std::runtime_error);
  }
}

////////////////////////////////////////////////////////////
/// @brief Cached graph bodies preserve every cycle label and changed defect pixel in both themes.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, SharedDecoderBodiesPreserveEveryFrame) {
  RenderScratch scratch;
  const auto root = scratch.directory / "SharedDecoderCanonical";
  CircuitDiagramDescription description;
  description.encodingIdentifier = "Fixture";
  description.wires = {{0}, {1}};
  // Physical data qubits can lie well outside the detector/check centers.
  description.positions = {{{0}, {-4, 0}}, {{1}, {4, 7}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {{0, "H", {{0}}, true, 0}, {5, "X", {{1}}, false, 1}};
  trace.execution.endCycle = 7;
  auto& diagnostic = trace.decoders["MWPM"];
  Detector first;
  Detector second;
  first[{0}] = {2};
  second[{1}] = {5};
  diagnostic.detectors = {first, second};
  diagnostic.executionCycles = {2, 5};
  diagnostic.flips = {0};
  diagnostic.edges = {{0, 1, 1.0, true, {"X"}, false}};
  const auto ReadContents = [](const auto& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  for (const bool dark : {false, true}) {
    const auto directory = root / (dark ? "dark" : "light");
    auto changed = trace;
    changed.decoders.at("MWPM").flips = {1};
    changed.decoders.at("MWPM").edges.front().selected = false;
    ASSERT_NO_THROW(RenderDecoderDiagnostics(description, trace, directory / "baseline", "Baseline", "png", dark));
    ASSERT_NO_THROW(
        RenderDecoderDiagnostics(description, changed, directory / "changed-baseline", "Changed", "png", dark));
    ASSERT_NO_THROW(RenderCircuitTraces(
        description,
        {{trace, directory / "first", "First"},
         {trace, directory / "second", "Second"},
         {changed, directory / "changed", "Changed"}},
        directory / "PageCache",
        "png",
        dark));
    std::size_t bodies = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory / "DecoderFrames")) {
      if (entry.path().filename().string().starts_with("body-")) {
        ++bodies;
      }
    }
    EXPECT_GT(bodies, 0U);
    EXPECT_LT(bodies, 3U * 8U);
    std::size_t composedFrames = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory / "DecoderFrames")) {
      if (entry.path().filename().string().starts_with("composed-")) {
        ++composedFrames;
      }
    }
    EXPECT_EQ(composedFrames, 0U);  // Only reusable layers are retained.
    const auto firstFrames = TestCircuitTraceDecoderFrames(directory / "first");
    ASSERT_EQ(firstFrames.size(), 8U);
    EXPECT_EQ(firstFrames, TestCircuitTraceDecoderFrames(directory / "second"));
    EXPECT_FALSE(std::filesystem::exists(directory / "first/decoding_MWPM_frames"));
    std::filesystem::path body;
    std::filesystem::path header;
    for (const auto& entry : std::filesystem::directory_iterator(directory / "DecoderFrames")) {
      if (entry.path().filename().string().starts_with("body-")) {
        body = entry.path();
      }
      if (entry.path().filename().string().starts_with("header-")) {
        header = entry.path();
      }
    }
    std::string streamed;
    PlotHeaderCache headerCache;
    const auto composed = directory / "streamed.png";
    ASSERT_NO_THROW(ComposePlotFrames(
        {{body, header}}, {composed}, [&](const std::string& bytes) { streamed.append(bytes); }, &headerCache));
    EXPECT_EQ(streamed, ReadContents(composed));
    const auto rawOutput = directory / "raw-composed.png";
    std::string rgba;
    PlotFrameProducer retainedPixels;
    ASSERT_NO_THROW(ComposePlotFrames(
        {{body, header}}, {rawOutput}, {}, &headerCache, [&](int width, int height, const PlotFrameProducer& produce) {
          retainedPixels = produce;
          rgba.clear();
          produce([&](std::string_view pixels) { rgba.append(pixels); });
          EXPECT_EQ(rgba.size(), static_cast<std::size_t>(width) * height * 4);
        }));
    EXPECT_EQ(ReadContents(rawOutput), ReadContents(composed));
    EXPECT_FALSE(rgba.empty());
    std::string retained;
    retainedPixels([&](const std::string& bytes) { retained.append(bytes); });
    EXPECT_EQ(retained, rgba);
    EXPECT_THROW(
        ComposePlotFrames(
            {{body, header}}, {rawOutput / "blocked.png"}, {}, &headerCache, [](int, int, const PlotFrameProducer&) {}),
        std::runtime_error);
    EXPECT_THROW(
        ComposePlotFrames(
            {{body, header}},
            {rawOutput},
            {},
            &headerCache,
            [](int, int, const PlotFrameProducer&) { throw std::runtime_error("closed raw encoder"); }),
        std::runtime_error);
    const auto shortHeader = directory / "short-header.png";
    std::filesystem::copy_file(header, shortHeader, std::filesystem::copy_options::overwrite_existing);
    CropPlotHeader(shortHeader, 1);
    const auto shorter = directory / "shorter.png", restored = directory / "restored.png";
    ASSERT_NO_THROW(ComposePlotFrames(
        {{body, header}, {body, shortHeader}, {body, header}}, {composed, shorter, restored}, {}, &headerCache));
    EXPECT_EQ(ReadContents(composed), ReadContents(restored));
    ASSERT_NO_THROW(ComposePlotFrames({{body, shortHeader}}, {directory / "short-reference.png"}));
    EXPECT_EQ(ReadContents(shorter), ReadContents(directory / "short-reference.png"));
    EXPECT_THROW(
        ComposePlotFrames(
            {{body, header}},
            {composed},
            [](std::string_view) { throw std::runtime_error("closed encoder"); },
            &headerCache),
        std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(composed.string() + ".part"));
    EXPECT_THROW(ComposePlotFrames({{body, header}}, {composed / "blocked.png"}), std::runtime_error);
    for (const std::string name : {"first", "second", "changed"}) {
      std::vector<std::string> hashes;
      for (const auto& path : {directory / ((name == "changed") ? "changed-baseline" : "baseline"), directory / name}) {
        TestCircuitTraceDecoderFrames(path);
        const auto checksum = directory / "frames.md5";
        ASSERT_EQ(
            RunShellCommand(
                "ffmpeg -v error -y -f concat -safe 0 -i " + ShellPath(path / "test-decoder.ffconcat") +
                " -pix_fmt rgba -f framemd5 " + ShellPath(checksum)),
            0);
        std::istringstream lines(ReadContents(checksum));
        std::string line;
        std::string data;
        while (std::getline(lines, line)) {
          if (!line.starts_with('#')) {
            data += line + '\n';
          }
        }
        EXPECT_EQ(std::count(data.begin(), data.end(), '\n'), 8);
        hashes.push_back(data);
      }
      EXPECT_EQ(hashes.front(), hashes.back()) << name << " dark=" << dark;
    }
    const auto bad = directory / "bad.png";
    EXPECT_THROW(CropPlotHeader(directory / "baseline/decoding_MWPM.png", 0), std::runtime_error);
    EXPECT_THROW(
        ComposePlotFrames(
            {{directory / "baseline/decoding_MWPM.png", directory / "baseline/decoding_MWPM.png"}}, {bad}),
        std::runtime_error);
    EXPECT_THROW(ComposePlotFrames({}, {bad}), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Clock packing separates crossing gate spans, aligns resets, and hides inactive wires and reset outcomes.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, PackedClockColumnsPreserveWireLifetimeAndMeasurementLabels) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTracePackedLayout");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}, {2}, {3}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 0}}, {{2}, {0, 1}}, {{3}, {1, 1}}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "RX", {{0}, {2}}, false, 0},
      {0, "RZ", {{1}, {3}}, false, 0},
      {1, "CX", {{0}, {2}, {1}, {3}}, false, 0},
      {2, "SWAP", {{0}, {2}, {1}, {3}}, true, 0},
      {3, "MZ", {{0}, {1}, {2}, {3}}, false, 0},
      {4, "I", {{1}}, false, 0},
      {5, "RZ", {{0}}, false, 0},
      {6, "X", {{0}}, false, 1}};
  trace.execution.measurements = {
      {0, {0}, 'X', -1, 0.5, false, true},
      {0, {1}, 'Z', 1, 1.0, false, true},
      {3, {0}, 'Z', -1, 0.5, false, false},
      {3, {1}, 'Z', 1, 1.0, false, false},
      {3, {2}, 'Z', 1, 0.52, false, false},
      {3, {3}, 'Z', -1, 0.00123, false, false}};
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
  EXPECT_FALSE(WireCovers(text, 0, 5.395, 6.23));
  EXPECT_FALSE(WireCovers(text, 0, 7.23, 7.73));
  EXPECT_TRUE(WireCovers(text, 0, 7.73, 8.23));
  EXPECT_TRUE(WireCovers(text, 0, 1, 1.5));
  EXPECT_TRUE(WireCovers(text, 1, 1, 1.5));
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
TEST(CircuitTraceTest, VirtualSwapTransfersLiveWireAfterMeasurement) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceSwapLifetime");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "RZ", {{0}, {1}}, false, 0},
      {1, "MZ", {{0}}, false, 0},
      {2, "SWAP", {{0}, {1}}, true, 0},
      {3, "RZ", {{1}}, false, 0}};
  trace.execution.measurements = {{1, {0}, 'Z', 1, 1.0, false, false}};
  trace.execution.endCycle = 4;
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  std::ifstream input(directory / "circuit.tex");
  const std::string text(std::istreambuf_iterator<char>(input), {});
  EXPECT_FALSE(WireCovers(text, 0, 2.14, 2.78));
  EXPECT_TRUE(WireCovers(text, 0, 3.28, 3.78));
  EXPECT_FALSE(WireCovers(text, 1, 3.28, 3.78));
  EXPECT_TRUE(WireCovers(text, 1, 4.28, 4.78));
}

////////////////////////////////////////////////////////////
/// @brief Distinct correction occurrences keep their own control sources and columns with room for decimal labels.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, ClassicalControlsEnterSeparateGateTopsWithoutDuplicateDependencies) {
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
/// @brief Fault insets enclose single gates, tensor factors, and execution-ordered Clifford primitives on the original
/// targets.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, FaultInsetsPreserveTensorTargetsAndCliffordExecutionOrder) {
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceFaultInsets");
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "I|X", {{1}, {0}}, false, 1},
      {1, "HX|I", {{1}, {0}}, false, 1},
      {2, "I|ICNOTI|I", {{1}, {0}}, false, 1},
      {3, "X", {{0}}, false, 1},
      {4, "Y", {{1}}, false, 1},
      {5, "Z", {{0}}, false, 1}};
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
TEST(CircuitTraceTest, SavedRecordSweepHonorsLimitsAndPreservesSources) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceSweep");
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const auto config = root / "diagnostic.ini";
  {
    std::ofstream out(config);
    out << "[CodeInit]\nCircuitLayouts = Memory(+Z)\nEncodings = None\nNoises = Unitary(X)[GateLevel], "
           "Unitary(X)[GateLevel(0)]\n"
        << "Decoders = Native\nSimulators = StabilizerState\nLogicalMetric = Infidelity\nPhysicalMetric = "
           "ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\nMinPhysicalMetric = 0.001\nMaxPhysicalMetric = "
           "0.001\nResolution = 1\nUseRejectionSampling = False\n"
        << "[DataProcessing]\nDarkMode = True\nSweepFactors = CircuitDiagrams(2)\nConfidenceLevel = 95\nSimulate = "
           "False\nCollate = False\nVisualize = True\n"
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
  const auto experiment = Experiment::GetExperimentPath(
      "Memory(+Z)",
      "None",
      "Unitary(X)[GateLevel]",
      "ChannelInfidelity(WRST)",
      "StabilizerState",
      "Native",
      cfg.noisePlacement,
      cfg.decompositionApproximationTolerance);
  Circuit setup(
      "Memory(+Z)",
      "Unitary(X)[GateLevel]",
      {0.001, 0.001, 1},
      cfg.physicalMetric,
      "None",
      {"Native"},
      "StabilizerState",
      cfg.quickSimulation);
  setup().encoding().SaveReplaySetup(DATA_PATH / experiment / "ReplaySetup", setup().GetCircuitIdentifier());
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
  const auto CountPDFs = [&]() {
    std::size_t count = 0;
    if (std::filesystem::exists(RESULTS_PATH)) {
      for (const auto& entry : std::filesystem::recursive_directory_iterator(RESULTS_PATH)) {
        if (entry.path().filename() == "circuit.pdf") {
          ++count;
        }
      }
    }
    return count;
  };
  const auto before = CountPDFs();
  ASSERT_NO_THROW(Visualization(cfg));
  EXPECT_EQ(CountPDFs() - before, 3U);
  EXPECT_EQ(std::filesystem::last_write_time(acceptedFile), acceptedTime);
  EXPECT_EQ(std::filesystem::last_write_time(rejectedFile), rejectedTime);
  cfg.sweepFactors = {"CircuitDiagrams(0)"};
  const auto after = CountPDFs();
  ASSERT_NO_THROW(Visualization(cfg));
  EXPECT_EQ(CountPDFs(), after);
  cfg.sweepFactors = {"CircuitDiagrams"};
  ASSERT_NO_THROW(Visualization(cfg));
  // Ten saved trials plus the conceptual overview, even though twelve records exist.
  EXPECT_EQ(CountPDFs() - after, 11U);
  EXPECT_EQ(std::filesystem::last_write_time(acceptedFile), acceptedTime);
  EXPECT_EQ(std::filesystem::last_write_time(rejectedFile), rejectedTime);
  ApplyTestPathRedirects();
}

////////////////////////////////////////////////////////////
/// @brief Overlapping Clifford Noise Reduction (CliNR) overhead requests share one overview across strengths and
///        strata.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, CliNROverlapSharesConceptualDiagramAcrossStrata) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceCliNROverlap");
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const auto config = root / "diagnostic.ini";
  {
    std::ofstream out(config);
    out << "[CodeInit]\nCircuitLayouts = Random(Unitary|2|1)\nEncodings = CliNR(2|1:2), CliNR(4|1:2)\n"
        << "Noises = Depolarizing[GateLevel]\nDecoders = Native\nSimulators = StabilizerState\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 8\nConvergenceThreshold = 0.5\nMinPhysicalMetric = 0.001\nMaxPhysicalMetric = "
           "0.002\nResolution = 2\nUseRejectionSampling = False\n"
        << "[DataProcessing]\nSweepFactors = CircuitDiagrams(1)\nConfidenceLevel = 95\nSimulate = False\nCollate = "
           "False\nVisualize = True\n"
        << "ResultsDirectory = " << (root / "Results").string() << '\n'
        << "DataDirectory = " << (root / "Data").string() << '\n'
        << "LogsDirectory = " << (root / "Logs").string() << '\n'
        << "[General]\nQuiet = False\nVerbose = False\nParallel = False\n";
  }
  const auto filename = config.string();
  const char* argv[] = {"FaultSim", filename.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  RESOURCES_PATH = GetTestResourcesPath();
  const auto first = Encoding::GetComponentEncodingSchemes("CliNR(2|1:2)", "Random(Unitary|2|1)", {0.001, 0.002, 2});
  const auto second = Encoding::GetComponentEncodingSchemes("CliNR(4|1:2)", "Random(Unitary|2|1)", {0.001, 0.002, 2});
  ASSERT_EQ(first, second);
  ASSERT_EQ(first.size(), 2U);
  for (const auto& encoding : first) {
    Experiment experiment(
        "Random(Unitary|2|1)",
        "Depolarizing[GateLevel]",
        {0.001, 0.002, 2},
        cfg.physicalMetric,
        encoding,
        {"Native"},
        "StabilizerState",
        false,
        false);
    for (const double reference : {0.001, 0.002}) {
      for (const std::size_t count : {0U, 1U}) {
        experiment.UpdateNoiseParameter(reference, count);
        experiment.Run(8, false);
        experiment.Export();
      }
    }
  }
  ASSERT_NO_THROW(Visualization(cfg));
  std::set<std::filesystem::path> conceptualPDFs;
  std::size_t conceptualCount = 0;
  std::size_t acceptedCount = 0;
  std::size_t rejectedCount = 0;
  std::size_t links = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(RESULTS_PATH)) {
    if (entry.path().filename() == "conceptual.txt") {
      std::ifstream input(entry.path());
      std::string relative;
      std::getline(input, relative);
      const auto pdf = entry.path().parent_path() / relative;
      ASSERT_TRUE(std::filesystem::is_regular_file(pdf));
      conceptualPDFs.insert(std::filesystem::canonical(pdf));
      ++links;
    }
    if (entry.path().filename() != "circuit.pdf") {
      continue;
    }
    if (entry.path().parent_path().filename() == "Conceptual") {
      ++conceptualCount;
    }
    if (entry.path().string().find("AcceptedSource") != std::string::npos) {
      ++acceptedCount;
    }
    if (entry.path().string().find("RejectedSource") != std::string::npos) {
      ++rejectedCount;
    }
  }
  EXPECT_EQ(conceptualCount, 2U);
  EXPECT_EQ(conceptualPDFs.size(), 2U);
  EXPECT_GE(links, 2U);
  EXPECT_LE(links, 4U);
  EXPECT_EQ(acceptedCount, 2U);  // One accepted trial per deduplicated context.
  EXPECT_LE(rejectedCount, 2U);  // An independent rejected budget, when rejection records exist.
  ApplyTestPathRedirects();
}

////////////////////////////////////////////////////////////
/// @brief Gate boxes fit their labels and overlapping swaps remain distinct in compact subcolumns.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TextSizedGatesAndCompactSwapColumns) {
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}, {2}, {3}, {4}, {5}};
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "H", {{0}}, false, 0},
      {0, "St", {{1}}, true, 0},
      {0, "Z", {{2}}, false, 0},
      {1, "SWAP", {{0}, {3}, {1}, {4}, {2}, {5}}, true, 0},
      {2, "H", {{0}}, false, 0}};
  trace.execution.endCycle = 3;
  const auto key = CircuitTrajectoryKey(trace);
  for (const bool dark : {false, true}) {
    const auto directory =
        std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceCompactGates" / (dark ? "dark" : "light"));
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
/// @brief Atomic Greenberger-Horne-Zeilinger (GHZ) resets render once per target group with full-height blocks in
///        either theme.
///
/// Batched and unordered targets retain their grouping without exposing internal reset measurements.
/// Block columns reserve label clearance at clock boundaries and between overlapping groups.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, GHZResetsRenderAsAtomicBlocks) {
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
    const auto directory =
        std::filesystem::absolute(GetTestResultsPath() / "CircuitTraceGHZBlocks" / (dark ? "dark" : "light"));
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
  for (const std::string scheme :
       {"SteaneCode(1|3)", "RotatedSurfaceCode(3)", "RotatedSurfaceCode(5)", "RotatedSurfaceCode(7)"}) {
    Noise noise("Unitary(Z)[GateLevel]", {0, 0, 1});
    Encoding encoding(scheme);
    const std::string id = "TopologyGeometryMemory_n1";
    const PauliEigenstate initial = {{{0}, {'Z', true}}};
    encoding().Initialize(
        {{id, {{{"I", {{0}}}}}}},
        {{initial, {{PauliOperator{false, {}}, id}}}},
        noise,
        false,
        false,
        "StabilizerState");
    const auto description = encoding().DescribeCircuit(id, noise, "StabilizerState");
    if (scheme.starts_with("Steane")) {
      ASSERT_EQ(description.topologyRegions.size(), 3U);
      const std::vector<std::set<std::uint16_t>> checks = {{0, 3, 5, 6}, {1, 3, 4, 6}, {2, 3, 4, 5}};
      for (std::size_t i = 0; i < 3; ++i) {
        std::set<std::uint16_t> support;
        for (const auto& q : description.topologyRegions[i].boundary) {
          support.insert(q[0]);
        }
        EXPECT_EQ(support, checks[i]);
        EXPECT_EQ(description.topologyRegions[i].ancillas.size(), 4U);
      }
    } else {
      double maximum = 0;
      for (const auto& [q, xy] : description.positions) {
        if (q[3] == 0) {
          maximum = std::max(maximum, xy.first);
        }
      }
      EXPECT_EQ(description.positions.at(QubitCoordinates{0, 1, 0, 1}), (std::pair<double, double>{-.5, .5}));
      EXPECT_EQ(description.topologyRegions.size(), static_cast<std::size_t>((maximum + 1) * (maximum + 1) - 1));
      std::size_t xChecks = 0;
      std::size_t zChecks = 0;
      std::size_t boundaryChecks = 0;
      for (const auto& region : description.topologyRegions) {
        ASSERT_EQ(region.ancillas.size(), 1U);
        EXPECT_TRUE(region.pauliType == 'X' || region.pauliType == 'Z');
        xChecks += (region.pauliType == 'X');
        zChecks += (region.pauliType == 'Z');
        boundaryChecks += (region.boundary.size() == 2);
        EXPECT_TRUE(region.boundary.size() == 2 || region.boundary.size() == 4);
        if (region.boundary.size() == 2) {
          const auto check = description.positions.at(region.ancillas.front());
          EXPECT_EQ(region.pauliType, (check.first < 0 || check.first > maximum) ? 'X' : 'Z');
        }
      }
      EXPECT_EQ(xChecks, zChecks);
      EXPECT_EQ(boundaryChecks, static_cast<std::size_t>(2 * maximum));
      for (const auto& [q, xy] : description.positions) {
        if (q[3] == 0) {
          continue;
        }
        if (q[0] == 0) {
          EXPECT_EQ(xy.first, -.5);
        }
        if (q[1] == 0) {
          EXPECT_EQ(xy.second, -.5);
        }
        if (q[0] == 2 * maximum) {
          EXPECT_EQ(xy.first, maximum + .5);
        }
        if (q[1] == 2 * maximum) {
          EXPECT_EQ(xy.second, maximum + .5);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Fixed X/Z plaquettes shade real supports and exterior boundary halves in both themes.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TopologyStabilizerPlaquettes) {
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}, {2}, {3}, {4}, {5}};
  description.positions = {
      {{0}, {0, 0}}, {{1}, {1, 0}}, {{2}, {1, 1}}, {{3}, {0, 1}}, {{4}, {.5, .5}}, {{5}, {-.5, .5}}};
  description.topologyRegions = {{{{0}, {1}, {2}, {3}}, {{4}}, 'Z'}, {{{0}, {3}}, {{5}}, 'X'}};
  CircuitExecutionTrace trace;
  trace.execution.endCycle = 1;
  const auto key = CircuitTrajectoryKey(trace);
  for (const bool dark : {false, true}) {
    const auto directory =
        std::filesystem::absolute(GetTestResultsPath() / "TopologyPlaquettes" / (dark ? "dark" : "light"));
    ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", dark));
    std::ifstream input(directory / "topology.gnuplot");
    const std::string script(std::istreambuf_iterator<char>(input), {});
    EXPECT_NE(script.find("# Z stabilizer plaquette"), std::string::npos);
    EXPECT_NE(script.find("# X stabilizer plaquette"), std::string::npos);
    EXPECT_EQ(script.find("polygon from 0,0 to 0,1 to -0.5,1 to -0.5,0 to 0,0"), std::string::npos);
    EXPECT_NE(script.find("to -0.5,0.5"), std::string::npos);
    const auto boundaryStart = script.find("# X stabilizer plaquette");
    const auto boundaryEnd = script.find(" behind", boundaryStart);
    const auto boundary = script.substr(boundaryStart, boundaryEnd - boundaryStart);
    EXPECT_NE(boundary.find("to 0,1 to 0,0"), std::string::npos);
    EXPECT_GT(std::count(boundary.begin(), boundary.end(), ','), 30);
    EXPECT_NE(script.find(dark ? "#102b47" : "#d4e7fa"), std::string::npos);
    EXPECT_NE(script.find(dark ? "#463d0d" : "#faf1c4"), std::string::npos);
    EXPECT_NE(script.find("fs solid 1.0 noborder"), std::string::npos);
    EXPECT_EQ(script.find("Ancilla relocation"), std::string::npos);
    EXPECT_EQ(CircuitTrajectoryKey(trace), key);
  }
}

////////////////////////////////////////////////////////////
/// @brief Actual couplings determine reused-ancilla moves at reset boundaries.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TopologyAncillasFollowActiveFace) {
  CircuitDiagramDescription description;
  description.positions = {
      {{0}, {0, 0}},
      {{1}, {2, 0}},
      {{2}, {2, 2}},
      {{3}, {0, 2}},
      {{4}, {4, 0}},
      {{5}, {6, 0}},
      {{6}, {6, 2}},
      {{7}, {4, 2}},
      {{8}, {.5, .5}},
      {{9}, {1.5, .5}},
      {{10}, {1.5, 1.5}},
      {{11}, {.5, 1.5}}};
  description.topologyRegions = {
      {{{0}, {1}, {2}, {3}}, {{8}, {9}, {10}, {11}}}, {{{4}, {5}, {6}, {7}}, {{8}, {9}, {10}, {11}}}};
  for (const auto& [q, xy] : description.positions) {
    (void)xy;
    description.wires.push_back(q);
  }
  CircuitExecutionTrace trace;
  trace.execution.operations = {
      {1, "RGHZ4", {{8}, {9}, {10}, {11}}, true, 0},
      {2, "CNOT", {{8}, {0}, {9}, {1}, {10}, {2}, {11}, {3}}, true, 0},
      {3, "RGHZ4", {{8}, {9}, {10}, {11}}, false, 0},
      {4, "CNOT", {{4}, {8}, {5}, {9}, {6}, {10}, {7}, {11}}, false, 0}};
  trace.execution.endCycle = 5;
  for (const bool dark : {false, true}) {
    const auto directory =
        std::filesystem::absolute(GetTestResultsPath() / "TopologyMovingAncillas" / (dark ? "dark" : "light"));
    ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", dark));
    std::ifstream input(directory / "topology.gnuplot");
    const std::string script(std::istreambuf_iterator<char>(input), {});
    EXPECT_NE(script.find("\"(8)\" at 0.58,0.58"), std::string::npos);
    EXPECT_NE(script.find("\"(8)\" at 4.58,0.58"), std::string::npos);
    const auto execution = script.find("Execution - cycle 1");
    EXPECT_LT(script.find("\"(8)\" at 0.58,0.58"), execution);
    EXPECT_NE(script.find("polygon from 0,0 to 2,0 to 2,2 to 0,2 to 0,0"), std::string::npos);
    EXPECT_NE(script.find("not a physical SWAP"), std::string::npos);
    const auto hubStart = script.find("# GHZ hub: RGHZ4");
    ASSERT_NE(hubStart, std::string::npos);
    const auto hub = script.substr(hubStart, script.find("plot '-'", hubStart) - hubStart);
    EXPECT_NE(hub.find("rect from 0.65,0.84 to 1.35,1.16"), std::string::npos);
    EXPECT_NE(hub.find("# dashed ideal/virtual outline"), std::string::npos);
    for (const auto* corner : {"0.58,0.58", "1.42,0.58", "1.42,1.42", "0.58,1.42"}) {
      EXPECT_NE(hub.find(std::string(" to ") + corner + '\n'), std::string::npos);
    }
    EXPECT_NE(hub.find("# topology connector: ideal"), std::string::npos);
    EXPECT_NE(script.find("# dashed ideal/virtual target"), std::string::npos);
    EXPECT_NE(script.find("# topology connector: physical"), std::string::npos);
    EXPECT_GT(std::filesystem::file_size(directory / "topology.mp4"), 0U);
    ASSERT_NO_THROW(RenderCircuitTraces(
        description, {{trace, directory / "shared", "Fixture"}}, directory / "PageCache", "png", dark));
    ExpectAnimationPixelsEqual(directory / "topology.mp4", directory / "shared/topology.mp4");
  }
}

////////////////////////////////////////////////////////////
/// @brief Noise frames preserve tensor targets, primitive order, cycle numbers, and the immutable trajectory.
////////////////////////////////////////////////////////////
TEST(CircuitTraceTest, TopologySeparatesNoiseSubsteps) {
  CircuitDiagramDescription description;
  description.wires = {{0}, {1}};
  description.positions = {{{0}, {0, 0}}, {{1}, {1, 1}}};
  description.preparation = {{{"RZ", {{0}, {1}}}}};
  description.recoveryWires = description.wires;
  CircuitExecutionTrace trace;
  trace.accepted = true;
  trace.execution.operations = {
      {0, "HX|I", {{1}, {0}}, false, -1},
      {0, "CNOT", {{0}, {1}}, false, 0},
      {0, "I|X", {{1}, {0}}, false, 1},
      {1, "MZ", {{0}}, false, 0},
      {1, "Z", {{0}}, false, 1}};
  trace.execution.measurements = {{1, {0}, 'Z', -1, .5, false, false}};
  trace.execution.endCycle = 2;
  const auto key = CircuitTrajectoryKey(trace);
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "TopologyNoiseSubsteps");
  ASSERT_NO_THROW(RenderCircuitTrace(description, trace, directory, 1, 1, "Fixture", "png", TEST_PLOT_DARK_MODE));
  ASSERT_NO_THROW(RenderCircuitTraces(
      description, {{trace, directory / "shared", "Fixture"}}, directory / "PageCache", "png", TEST_PLOT_DARK_MODE));
  ExpectAnimationPixelsEqual(directory / "topology.mp4", directory / "shared/topology.mp4");
  std::ifstream input(directory / "topology.gnuplot");
  const std::string script(std::istreambuf_iterator<char>(input), {});
  std::ifstream tableInput(directory / "topology_frames.tsv");
  const std::string table(std::istreambuf_iterator<char>(tableInput), {});
  EXPECT_NE(script.find("set term pngcairo"), std::string::npos);
  EXPECT_GT(std::filesystem::file_size(directory / "topology_frames/frame-000000.png"), 0U);
  EXPECT_NE(table.find("1\t1\texecution"), std::string::npos);
  EXPECT_NE(script.find("from 0.93,1 to 1.07,1 nohead front"), std::string::npos);
  EXPECT_NE(script.find("from 1,0.93 to 1,1.07 nohead front"), std::string::npos);
  EXPECT_EQ(script.find("'+' at"), std::string::npos);
  EXPECT_NE(table.find("execution\t0\tNoise: HX|I step 1/2"), std::string::npos);
  EXPECT_NE(table.find("execution\t0\tNoise: HX|I step 2/2"), std::string::npos);
  EXPECT_LT(table.find("Noise: HX|I step 2/2"), table.find("execution\t0\tOperations"));
  EXPECT_LT(table.find("execution\t0\tOperations"), table.find("Noise: I|X step 1/1"));
  const auto firstNoise = script.find("Execution - cycle 0 | Noise: HX|I step 1/2");
  const auto secondNoise = script.find("Execution - cycle 0 | Noise: HX|I step 2/2");
  ASSERT_NE(firstNoise, std::string::npos);
  ASSERT_NE(secondNoise, std::string::npos);
  const auto first = script.substr(firstNoise, secondNoise - firstNoise);
  EXPECT_NE(first.find("\"X\" at 1,1"), std::string::npos);
  EXPECT_NE(first.find("\"I\" at 0,0"), std::string::npos);
  EXPECT_EQ(first.find("circle at"), std::string::npos);
  EXPECT_NE(script.substr(secondNoise).find("\"H\" at 1,1"), std::string::npos);
  EXPECT_NE(script.find("# dashed ideal/virtual outline"), std::string::npos);
  EXPECT_NE(script.find("\"RZ\" at 0,0"), std::string::npos);
  EXPECT_NE(script.find("center offset char 0,-0.05 front font ',8'"), std::string::npos);
  const auto recoveryStart = script.find("set title \"Virtual recovery / readout interpretation\"");
  ASSERT_NE(recoveryStart, std::string::npos);
  const auto recoveryFrame = script.substr(recoveryStart, script.find("unset output", recoveryStart) - recoveryStart);
  EXPECT_NE(recoveryFrame.find("rect from -0.15,-0.12 to 0.15,0.12"), std::string::npos);
  EXPECT_NE(recoveryFrame.find("'R' at 0,0 center"), std::string::npos);
  EXPECT_NE(recoveryFrame.find("'R' at 1,1 center"), std::string::npos);
  const auto lastNoise = script.find("Execution - cycle 1 | Noise: Z step 1/1");
  ASSERT_NE(lastNoise, std::string::npos);
  EXPECT_EQ(
      script.substr(lastNoise, script.find("unset output", lastNoise) - lastNoise).find("-1 : 0.5"), std::string::npos);
  EXPECT_EQ(script.substr(0, script.find("Injected fault locations - all cycles")).find("\"F2\""), std::string::npos);
  EXPECT_EQ(CircuitTrajectoryKey(trace), key);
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
  const CircuitLayout layout = {{{"RZ", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}};
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Noise noise("Unitary(X)[GateLevel]", {0.05, 0.05, 1});
    Encoding encoding("None");
    encoding().Initialize(
        {{"First", layout}},
        {{initial, {{observable, "First"}, {observable, "Second"}, {observable, "Third"}}}},
        noise,
        true,
        true,
        backend);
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
      seeds.insert(trials.at("First").at(0).randomSeed);

      for (const std::string identifier : {"First", "Second", "Third"}) {
        const auto& trial = trials.at(identifier).at(0);
        const auto replay = encoding().ReplayTrial(identifier, trial, noise, decoder, backend);
        ASSERT_TRUE(replay.accepted);
        EXPECT_DOUBLE_EQ(replay.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
        const auto again = encoding().ReplayTrial(identifier, trial, noise, decoder, backend);
        EXPECT_EQ(CircuitTrajectoryKey(replay), CircuitTrajectoryKey(again));
        EXPECT_FALSE(replay.execution.measurements.empty());
        for (const auto& measurement : replay.execution.measurements) {
          stochastic |= (!measurement.reset && measurement.probability < 0.999);
        }
        if (backend != "StabilizerState") {
          EXPECT_TRUE(
              std::any_of(
                  replay.execution.operations.begin(), replay.execution.operations.end(), [](const auto& operation) {
                    return operation.faultSlot != 0;
                  }));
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
    const std::string decoderName = (scheme.starts_with("RotatedSurfaceCode") ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
    SCOPED_TRACE(scheme);
    const std::string identifier = "ReplayChecks_n1";
    const CircuitLayout layout = {{{"H", {{0}}}}, {{"I", {{0}}}}};
    const PauliEigenstate initial = {{{0}, {'Z', true}}};
    Noise noise("Unitary(X)[GateLevel]", {0.02, 0.02, 1});
    Encoding encoding(scheme);
    encoding().Initialize(
        {{identifier, layout}},
        {{initial, {{PauliOperator{false, {}}, identifier}}}},
        noise,
        false,
        false,
        "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.02, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);
    Decoding decoder({decoderName});
    decoder.Initialize(encoding, noise, identifier);
    const auto setup = GetTestResultsPath() / "TrialReplaySetup" / SanitizeFilenameToken(scheme);
    std::filesystem::remove_all(setup);
    encoding().SaveReplaySetup(setup, identifier);
    // Restore without inheriting any prepared state or randomized checks from a clone.
    Encoding restored(scheme);
    Noise restoredNoise("Unitary(X)[GateLevel]", {0.02, 0.02, 1});
    restored().LoadReplaySetup(setup, restoredNoise, "StabilizerState");
    restoredNoise.localization().Initialize(restored, restoredNoise);
    restoredNoise.localization().UpdateNoiseParameter(0.02, 1);
    restoredNoise.localization().ConstructNoiseMap(restored, restoredNoise);
    Decoding restoredDecoder({decoderName});
    restoredDecoder.Initialize(restored, restoredNoise, identifier);
    EXPECT_EQ(
        noise.localization().GetEncodedLocalizedSchedule(), restoredNoise.localization().GetEncodedLocalizedSchedule());
    EXPECT_EQ(restored().GetEncodedCircuit(), encoding().GetEncodedCircuit());
    std::size_t rejected = 0;
    for (int shot = 0; shot < 8 || (scheme == "CliNR(1|1)" && rejected == 0 && shot < 100); ++shot) {
      const auto ordinary = encoding().Run(noise, decoder, "StabilizerState");
      const auto& trial = ordinary.acceptedTrials.at(decoderName).at(identifier).at(0);
      const auto replay = restored().ReplayTrial(identifier, trial, restoredNoise, restoredDecoder, "StabilizerState");
      ASSERT_TRUE(replay.accepted);
      EXPECT_DOUBLE_EQ(replay.expectations.at(decoderName), trial.trialExpectation);
      for (const auto& [resultKey, contexts] : ordinary.rejectedConfigurations) {
        (void)resultKey;
        std::stringstream rejectedStorage(std::ios::in | std::ios::out | std::ios::binary);
        WriteCompressedRejectedConfigurationBatch(rejectedStorage, contexts.at(identifier));
        std::vector<RejectedTrialData> persistedFailures;
        ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(rejectedStorage, persistedFailures));
        EXPECT_EQ(persistedFailures, contexts.at(identifier));
        for (const auto& failed : persistedFailures) {
          const auto failure = restored().TraceFaultConfiguration(
              identifier,
              failed.faultConfiguration,
              restoredNoise,
              restoredDecoder,
              "StabilizerState",
              failed.randomSeed);
          EXPECT_FALSE(failure.accepted);
          ++rejected;
        }
      }
    }
    if (scheme == "CliNR(1|1)") {
      EXPECT_GT(rejected, 0U);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Mixed-gate schedules and seeded trajectories survive independent setup restoration.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, MixedGateLocationsAndTrajectoriesSurviveReload) {
  const std::string identifier = "MixedGateReplay";
  CircuitLayout layout(3);
  layout[0]["H"] = {{0}};
  layout[0]["CX"] = {{1}, {2}};
  layout[1]["X"] = {{2}};
  layout[1]["S"] = {{0}};
  layout[2]["H"] = {{1}};
  layout[2]["CX"] = {{0}, {2}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const auto placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
      SCOPED_TRACE(backend + NoisePlacementToString(placement));
      const std::string scheme =
          ((backend == "StateVector") ? "Unitary(X)[GateLevel(1|10|SPAM)]" : "Depolarizing[GateLevel(1|10|SPAM)]");
      Noise noise(scheme, {0.001, 0.001, 1}, "ChannelInfidelity(WRST)", placement);
      Noise restoredNoise(scheme, {0.001, 0.001, 1}, "ChannelInfidelity(WRST)", placement);
      Encoding encoding("None"), restored("None");
      encoding().Initialize(
          {{identifier, layout}},
          {{PauliEigenstate{}, {{PauliOperator{false, {}}, identifier}}}},
          noise,
          false,
          false,
          backend,
          5);
      noise.localization().Initialize(encoding, noise);
      const auto setup = GetTestResultsPath() / "MixedGateReplay" / backend / NoisePlacementToString(placement);
      std::filesystem::remove_all(setup);
      encoding().SaveReplaySetup(setup, identifier);
      restored().LoadReplaySetup(setup, restoredNoise, backend);
      restoredNoise.localization().Initialize(restored, restoredNoise);
      ASSERT_EQ(
          noise.localization().GetEncodedLocalizedSchedule(),
          restoredNoise.localization().GetEncodedLocalizedSchedule());
      EXPECT_EQ(
          noise.localization().GetEncodedLocalizedMultipliers(),
          restoredNoise.localization().GetEncodedLocalizedMultipliers());
      Decoding decoder({"Native"}), restoredDecoder({"Native"});
      decoder.Initialize(encoding, noise, identifier);
      restoredDecoder.Initialize(restored, restoredNoise, identifier);
      for (const auto faultCount : {1, 2}) {
        noise.localization().UpdateNoiseParameter(0.001, faultCount);
        noise.localization().ConstructNoiseMap(encoding, noise);
        restoredNoise.localization().UpdateNoiseParameter(0.001, faultCount);
        restoredNoise.localization().ConstructNoiseMap(restored, restoredNoise);
        for (int shot = 0; shot < 40; ++shot) {
          const auto run = encoding().Run(noise, decoder, backend);
          const auto& trial = run.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(identifier).at(0);
          const auto original = encoding().ReplayTrial(identifier, trial, noise, decoder, backend);
          const auto replay = restored().ReplayTrial(identifier, trial, restoredNoise, restoredDecoder, backend);
          EXPECT_DOUBLE_EQ(replay.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
          EXPECT_EQ(CircuitTrajectoryKey(original), CircuitTrajectoryKey(replay));
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Ordered gate traversal also stabilizes seeded measurement/reset execution on every backend.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, MixedMeasurementInsertionOrderIsStable) {
  const CircuitLayout layout = {
      {{"RX", {{0}}}, {"RY", {{1}}}, {"RZ", {{2}}}}, {{"MZ", {{0}}}, {"MX", {{1}}}, {"MY", {{2}}}}};
  CircuitLayout reversed(layout.size());
  for (std::size_t i = 0; i < layout.size(); ++i) {
    for (auto it = layout[i].rbegin(); it != layout[i].rend(); ++it) {
      reversed[i].insert(*it);
    }
  }
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
      Simulator first(backend, 3);
      Simulator second(backend, 3);
      first().RegisterQubits({{0}, {1}, {2}});
      second().RegisterQubits({{0}, {1}, {2}});
      first.ReseedMeasurementRNG(seed);
      second.ReseedMeasurementRNG(seed);
      first().Evolve(layout);
      second().Evolve(reversed);
      EXPECT_EQ(first().GetMeasurementRegister(), second().GetMeasurementRegister());
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct exports use their own directory, retain trial seeds, and resume statistics.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, DirectExportsImportAndResumeWithoutFaultStrata) {
  DATA_PATH = GetTestDataPath() / "TrialReplayDirect";
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  for (const std::string backend : {"StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    const std::string circuitName = "Memory(+X)";
    const std::string noiseName = "Unitary(Z)[GateLevel]";
    Experiment experiment(
        circuitName, noiseName, {0.01, 0.01, 1}, "ChannelInfidelity(WRST)", "None", {"Native"}, backend, false, false);
    experiment.UpdateNoiseParameter(0.01, 0);
    experiment.Run(4, false);
    experiment.Export();
    const auto path = DATA_PATH /
        Experiment::GetExperimentPath(circuitName, "None", noiseName, "ChannelInfidelity(WRST)", backend, "Native") /
        ToScientificString(0.01);
    EXPECT_FALSE(std::filesystem::exists(path / "0_data.bin.zst"));
    const auto file = path / TrialStorageFile(backend, 0, "data.bin.zst");
    std::ifstream input(file, std::ios::binary);
    std::vector<TrialData> records;
    ASSERT_TRUE(ReadCompressedTrialDataBatch(input, records));
    ASSERT_EQ(records.size(), 4U);
    std::set<std::uint64_t> seeds;
    for (const auto& trial : records) {
      seeds.insert(trial.randomSeed);
    }
    EXPECT_EQ(seeds.size(), records.size());
    EXPECT_EQ(experiment.GetFaultCountsWithDataOnDisk(0.01, "Native"), std::set<std::size_t>{0});
    const auto stats = ReadExperimentStatsFromFile(path / TrialStorageFile(backend, 0, "cumulative_stats.bin"));
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 4.0);
    std::filesystem::create_directories(
        RESULTS_PATH / "CollatedData" /
        Experiment::GetExperimentPath(circuitName, "None", noiseName, "ChannelInfidelity(WRST)", backend, "Native"));
    const auto imported = experiment.Import(0.01, {0.01}, {0}, "Native", 10, false);
    ASSERT_FALSE(imported.empty());
    EXPECT_DOUBLE_EQ(imported.begin()->second.at(0).totalNumTrials, 4.0);
    Experiment resumed(
        circuitName, noiseName, {0.01, 0.01, 1}, "ChannelInfidelity(WRST)", "None", {"Native"}, backend, false, false);
    resumed.UpdateNoiseParameter(0.01, 0);
    EXPECT_EQ(resumed.GetCumulativeTrialCount(), 4U);
    resumed.Run(2, false);
    resumed.Export();
    EXPECT_DOUBLE_EQ(
        ReadExperimentStatsFromFile(path / TrialStorageFile(backend, 0, "cumulative_stats.bin")).totalNumTrials, 6.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Density-matrix replay retains the full Kraus channel.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, DensityMatrixKrausChannelReplay) {
  Noise noise("AmplitudeDamping[GateLevel]", {0.1, 0.1, 1});
  Encoding encoding("None");
  const CircuitLayout layout = {{{"RZ", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}};
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  encoding().Initialize(
      {{"KrausReplay", layout}},
      {{initial, {{PauliOperator{false, {}}, "KrausReplay"}}}},
      noise,
      true,
      true,
      "DensityMatrix");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.1, 0);
  Decoding decoder({"Native"});
  for (int shot = 0; shot < 12; ++shot) {
    const auto run = encoding().Run(noise, decoder, "DensityMatrix");
    const auto& trial = run.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("KrausReplay").at(0);
    const auto trace = encoding().ReplayTrial("KrausReplay", trial, noise, decoder, "DensityMatrix");
    ASSERT_TRUE(trace.accepted);
    EXPECT_DOUBLE_EQ(trace.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
    EXPECT_TRUE(trial.trialFaultConfiguration.front().empty());
    EXPECT_TRUE(std::any_of(trace.execution.operations.begin(), trace.execution.operations.end(), [](const auto& op) {
      return op.faultSlot && op.label.starts_with("AmplitudeDamping");
    }));
  }
}

////////////////////////////////////////////////////////////
/// @brief Seeded statevector trajectories replay identically with cold and warm operator caches.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, StateVectorKrausChannelReplay) {
  Noise noise("AmplitudeDamping[GateLevel]", {0.1, 0.1, 1});
  Encoding encoding("None");
  const CircuitLayout layout = {{{"RZ", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}};
  const PauliEigenstate initial = {{{0}, {'Z', true}}};
  encoding().Initialize(
      {{"KrausReplay", layout}},
      {{initial, {{PauliOperator{false, {}}, "KrausReplay"}}}},
      noise,
      true,
      true,
      "StateVector");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.1, 0);
  Decoding decoder({"Native"});
  for (int shot = 0; shot < 32; ++shot) {
    const auto run = encoding().Run(noise, decoder, "StateVector");
    const auto& trial = run.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("KrausReplay").at(0);
    if ((shot % 2) == 0) {
      noise.GetChannel(0)().ClearKrausCaches();
    }
    const auto trace = encoding().ReplayTrial("KrausReplay", trial, noise, decoder, "StateVector");
    ASSERT_TRUE(trace.accepted);
    EXPECT_DOUBLE_EQ(trial.trialWeight, 1.0);
    EXPECT_DOUBLE_EQ(trace.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation);
    EXPECT_TRUE(trial.trialFaultConfiguration.front().empty());
    EXPECT_TRUE(std::any_of(trace.execution.operations.begin(), trace.execution.operations.end(), [](const auto& op) {
      return op.faultSlot && op.label.starts_with("AmplitudeDamping");
    }));
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct-backend sweeps replay saved records and reject mismatched contributions.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, DirectVisualizationSweepUsesSavedSeeds) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "DirectReplaySweep");
  const auto data = root / "Data";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  DATA_PATH = data;
  for (const std::string backend : {"StateVector", "DensityMatrix"}) {
    Experiment experiment(
        "Memory(+X)",
        "Unitary(Z)[GateLevel]",
        {0.01, 0.01, 1},
        "ChannelInfidelity(WRST)",
        "None",
        {"Native"},
        backend,
        false,
        false);
    experiment.UpdateNoiseParameter(0.01, 0);
    experiment.Run(2, false);
    experiment.Export();
  }
  const auto config = root / "replay.ini";
  {
    std::ofstream out(config);
    out << "[CodeInit]\nCircuitLayouts = Memory(+X)\nEncodings = None\nNoises = Unitary(Z)[GateLevel]\n"
        << "Decoders = Native\nSimulators = StateVector, DensityMatrix\nLogicalMetric = Infidelity\nPhysicalMetric = "
           "ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 2\nConvergenceThreshold = 0.1\nMinPhysicalMetric = 0.01\nMaxPhysicalMetric = "
           "0.01\nResolution = 1\nUseRejectionSampling = False\n"
        << "[DataProcessing]\nDarkMode = True\nSweepFactors = CircuitDiagrams(1)\nConfidenceLevel = 95\nSimulate = "
           "False\nCollate = False\nVisualize = True\n"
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
    if (entry.path().filename() != "circuit.pdf" || entry.path().string().find("AcceptedSource") == std::string::npos) {
      continue;
    }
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
  // A corrupted saved contribution must not silently produce a plausible-looking replay. Rewriting a trial file
  // changes its frame size, so the statistics file beside it is saved again to commit the rewritten length.
  const auto RewriteTrials = [](const std::filesystem::path& file, const std::vector<TrialData>& records) {
    {
      std::ofstream output(file, std::ios::binary | std::ios::trunc);
      WriteCompressedTrialDataBatch(output, records);
    }
    const auto statisticsFile = GetStatisticsFileBesideStratumFile(file);
    WriteExperimentStatsToFile(statisticsFile, ReadExperimentStatsFromFile(statisticsFile));
  };
  std::map<std::filesystem::path, std::vector<TrialData>> originalRecords;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(data)) {
    if (entry.path().filename() == "trials_data.bin.zst") {
      std::ifstream input(entry.path(), std::ios::binary);
      std::vector<TrialData> records;
      ASSERT_TRUE(ReadCompressedTrialDataBatch(input, records));
      originalRecords.emplace(entry.path(), records);
    }
  }
  ASSERT_EQ(originalRecords.size(), 2U);
  for (const auto& [file, records] : originalRecords) {
    auto corrupted = records;
    for (auto& trial : corrupted) {
      trial.trialExpectation = 42.0;
    }
    RewriteTrials(file, corrupted);
  }
  // Each failing context prints its own reason; the thrown error counts the failed contexts.
  std::string thrownMessage;
  testing::internal::CaptureStderr();
  try {
    Visualization(cfg);
  } catch (const std::runtime_error& error) {
    thrownMessage = error.what();
  }
  const std::string printedReasons = testing::internal::GetCapturedStderr();
  EXPECT_NE(thrownMessage.find("CircuitDiagrams failed for 2 experiment contexts"), std::string::npos)
      << "A replay that differs from its saved contribution was accepted: " << thrownMessage;
  EXPECT_NE(printedReasons.find("Replay contribution differs from the saved trial"), std::string::npos)
      << printedReasons;
  for (const auto& [file, records] : originalRecords) {
    RewriteTrials(file, records);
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
/// @brief Setup snapshots are sufficient with empty resource caches; a differing or unparseable snapshot does not match
///        the encoding (so Export clears the stored trials), and saving over it or loading it fails.
////////////////////////////////////////////////////////////
TEST(TrialReplayTest, FreshSetupRestorationAndValidation) {
  const auto root = std::filesystem::absolute(GetTestResultsPath() / "ReplaySetupValidation");
  std::filesystem::remove_all(root);
  for (const std::string scheme : {"None", "CliNR(1|1)", "CliNR(2|1)"}) {
    SCOPED_TRACE(scheme);
    const auto setup = root / SanitizeFilenameToken(scheme);
    Noise noise("Unitary(X)[GateLevel]", {0.02, 0.02, 1});
    Encoding original(scheme);
    const PauliEigenstate initial = {{{0}, {'Z', true}}};
    const CircuitLayout layout = {{{"H", {{0}}}}, {{"I", {{0}}}}};
    original().Initialize(
        {{"Snapshot", layout}},
        {{initial, {{PauliOperator{false, {}}, "Snapshot"}}}},
        noise,
        false,
        false,
        "StabilizerState",
        2);
    EXPECT_TRUE(original().ReplaySetupMatches(setup, "Snapshot"));
    original().SaveReplaySetup(setup, "Snapshot");
    EXPECT_TRUE(original().ReplaySetupMatches(setup, "Snapshot"));
    const auto modified = std::filesystem::last_write_time(setup / "setup.json");
    std::ifstream savedFile(setup / "setup.json");
    const auto saved = nlohmann::json::parse(savedFile);
    EXPECT_EQ(saved.at("declaredWidth"), 2);
    const auto previousResources = RESOURCES_PATH;
    RESOURCES_PATH = setup / "EmptyResources";
    std::filesystem::create_directories(RESOURCES_PATH);
    for (int pass = 0; pass < 2; ++pass) {
      SCOPED_TRACE((pass == 0) ? "cold" : "warm");
      Encoding fresh(scheme);
      ASSERT_NO_THROW(fresh().LoadReplaySetup(setup, noise, "StabilizerState"));
      EXPECT_EQ(fresh().GetEncodedCircuit(), original().GetEncodedCircuit());
      EXPECT_NO_THROW(fresh().SaveReplaySetup(setup, "Snapshot"));
      EXPECT_EQ(std::filesystem::last_write_time(setup / "setup.json"), modified);
    }
    RESOURCES_PATH = previousResources;
    Encoding missing(scheme);
    EXPECT_THROW(missing().LoadReplaySetup(setup / "Missing", noise, "StabilizerState"), std::runtime_error);
    auto corrupt = saved;
    corrupt["encodedCircuit"] = nlohmann::json::array();
    {
      std::ofstream out(setup / "setup.json");
      out << corrupt;
    }
    EXPECT_FALSE(original().ReplaySetupMatches(setup, "Snapshot"));
    EXPECT_THROW(original().SaveReplaySetup(setup, "Snapshot"), std::runtime_error);
    EXPECT_THROW(missing().LoadReplaySetup(setup, noise, "StabilizerState"), std::runtime_error);
    {
      std::ofstream out(setup / "setup.json");
      out << "{\"circuit\": not json";
    }
    EXPECT_FALSE(original().ReplaySetupMatches(setup, "Snapshot"));
    EXPECT_THROW(original().SaveReplaySetup(setup, "Snapshot"), std::runtime_error);
    {
      std::ofstream out(setup / "setup.json");
      out << saved;
    }
    EXPECT_TRUE(original().ReplaySetupMatches(setup, "Snapshot"));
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
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Noise noise("Unitary(X)[GateLevel]", {0.01, 0.01, 1});
    Encoding encoding("None");
    Decoding decoder({"Native"});
    TrialData trial;
    trial.randomSeed = 0;
    EXPECT_THROW(encoding().ReplayTrial("Valid", trial, noise, decoder, backend), std::runtime_error);
    encoding().Initialize(
        {{"Valid", CircuitLayout{{{"H", {{0}}}}}}},
        {{PauliEigenstate{{{0}, {'Z', true}}}, {{PauliOperator{false, {}}, "Valid"}}}},
        noise,
        false,
        false,
        backend);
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
  const CircuitLayout layout = {
      {{"H", {{0}}}},
      {{"CX", {{0}, {1}}}},
      {{"MZ", {{0}}}},
      {{"RX", {{0}}}},
      {{"RY", {{1}}}},
      {{"MX", {{0}}}},
      {{"MY", {{1}}}}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const auto placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
      Noise noise("Unitary(X)[GateLevel]", {0.05, 0.05, 1}, "ChannelInfidelity(WRST)", placement);
      Encoding encoding("None");
      encoding().Initialize(
          {{"NoisyOverloads", layout}},
          {{PauliEigenstate{{{0}, {'Z', true}}, {{1}, {'Z', true}}},
            {{PauliOperator{false, {{{0}, 'Z'}}}, "NoisyOverloads"}}}},
          noise,
          false,
          false,
          backend);
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(0.05, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      for (int overload = 0; overload < 3; ++overload) {
        for (const std::uint64_t seed : {0ULL, 1ULL, 0xfedcba9876543210ULL}) {
          SCOPED_TRACE(
              backend + "/" + std::to_string(static_cast<int>(placement)) + "/" + std::to_string(overload) + "/" +
              std::to_string(seed));
          Simulator ordinary(backend, 2);
          Simulator recorded(backend, 2);
          ordinary().RegisterQubits({{0}, {1}});
          recorded().RegisterQubits({{0}, {1}});
          ordinary.ReseedMeasurementRNG(seed);
          recorded.ReseedMeasurementRNG(seed);
          SimulatorBase::ExecutionRecord record;
          recorded().SetExecutionRecord(&record);
          const auto EvolveWithOverload = [&](Simulator& state) {
            if (overload == 0) {
              state().Evolve(layout, {}, noise);
            }
            if (overload == 1) {
              state().Evolve(std::vector<CircuitLayout>{layout}, {}, noise);
            }
            if (overload == 2) {
              state().Evolve(*state().PrepareCircuit(layout), {}, noise);
            }
          };
          EvolveWithOverload(ordinary);
          EvolveWithOverload(recorded);
          EXPECT_EQ(ordinary().GetMeasurementRegister(), recorded().GetMeasurementRegister());
          EXPECT_EQ(ordinary().GetCycleIndex(), recorded().GetCycleIndex());
          ASSERT_FALSE(record.measurements.empty());
          // Density-matrix reset applies the channel without sampling an internal measurement.
          EXPECT_TRUE(std::any_of(record.operations.begin(), record.operations.end(), [](const auto& operation) {
            return operation.label == "RX";
          }));
          EXPECT_TRUE(std::any_of(record.operations.begin(), record.operations.end(), [](const auto& operation) {
            return operation.label == "RY";
          }));
          if (backend != "StabilizerState") {
            EXPECT_TRUE(std::any_of(record.operations.begin(), record.operations.end(), [](const auto& op) {
              return op.faultSlot != 0 && op.label.starts_with("Unitary(X)");
            }));
          }
          for (const char first : std::string("IXYZ")) {
            for (const char second : std::string("IXYZ")) {
              const PauliOperator pauli{false, {{{0}, first}, {{1}, second}}};
              EXPECT_NEAR(
                  ordinary().PeekPauliExpectation(pauli), recorded().PeekPauliExpectation(pauli), EVALUATION_TOLERANCE);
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
  DATA_PATH = GetTestDataPath() / "ParallelReplayCoverage";
  std::filesystem::remove_all(DATA_PATH);
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    const std::string name = "Memory(+X)";
    const std::string channel = "Unitary(Z)[GateLevel]";
    Experiment experiment(
        name, channel, {0.01, 0.01, 1}, "ChannelInfidelity(WRST)", "None", {"Native"}, backend, false, false);
    experiment.UpdateNoiseParameter(0.01, 0);
    for (const auto count : {8U, 5U}) {
      experiment.Run(count, true);
      experiment.Export();
    }
    const auto path =
        DATA_PATH / Experiment::GetExperimentPath(name, "None", channel, "ChannelInfidelity(WRST)", backend, "Native");
    Noise noise(channel, {0.01, 0.01, 1});
    Encoding restored("None");
    restored().LoadReplaySetup(path / "ReplaySetup", noise, backend);
    noise.localization().Initialize(restored, noise);
    noise.localization().UpdateNoiseParameter(0.01, 0);
    noise.localization().ConstructNoiseMap(restored, noise);
    Decoding decoder({"Native"});
    const auto file = path / ToScientificString(0.01) / TrialStorageFile(backend, 0, "data.bin.zst");
    EXPECT_TRUE(std::filesystem::exists(file.string() + ".diagram-index"));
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
    const auto stats = ReadExperimentStatsFromFile(
        path / ToScientificString(0.01) / TrialStorageFile(backend, 0, "cumulative_stats.bin"));
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 13);
    EXPECT_DOUBLE_EQ(stats.totalExpectationSum, sum);
  }
  ApplyTestPathRedirects();
}

////////////////////////////////////////////////////////////
/// @brief Diagram record selection ignores a partial frame left by an interrupted run, and treats saved records whose
///        complete frames cannot be decoded as holding none: it returns nothing, reports zero records, removes the
///        record index, leaves the selection generator unchanged, prints nothing at the informational level and
///        names the unreadable file at the verbose level.
////////////////////////////////////////////////////////////
TEST(CircuitDiagramRecordCacheTest, UnreadableSavedRecordsSelectNothingAndPartialFramesAreIgnored) {
  const auto directory = GetTestScratchPath() / "FaultSimDiagramRecordDamage";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  const auto file = directory / "0_data.bin.zst";
  const auto index = std::filesystem::path(file.string() + ".diagram-index");
  constexpr std::size_t frameSizePrefixBytes = sizeof(std::uint64_t);

  ////////////////////////////////////////////////////////////
  /// @brief Writes accepted-trial frames with consecutive seeds.
  ////////////////////////////////////////////////////////////
  const auto Write = [&](const std::vector<std::size_t>& sizes) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    std::uint64_t seed = 0;
    for (const auto size : sizes) {
      std::vector<TrialData> trials;
      for (std::size_t i = 0; i < size; ++i, ++seed) {
        TrialData trial{};
        trial.randomSeed = seed;
        trial.trialWeight = 1;
        trial.trialExpectation = 1;
        trials.push_back(trial);
      }
      WriteCompressedTrialDataBatch(output, trials);
    }
  };
  LOGGING = Logging::INFO;
  Write({3, 2});
  std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
  std::mt19937_64 tailRng(5);
  std::size_t tailCount = 0;
  testing::internal::CaptureStdout();
  const auto tail = SampleDiagramRecords(file, false, 10, tailRng, &tailCount);
  (void)testing::internal::GetCapturedStdout();
  EXPECT_EQ(tail.size(), 3u);
  EXPECT_EQ(tailCount, 3u);

  ////////////////////////////////////////////////////////////
  /// @brief Writes two frames and overwrites the start of the first frame's payload.
  ////////////////////////////////////////////////////////////
  const auto WriteDamaged = [&] {
    Write({3, 2});
    std::fstream damaged(file, std::ios::binary | std::ios::in | std::ios::out);
    damaged.seekp(static_cast<std::streamoff>(frameSizePrefixBytes));
    const std::string garbage(4, '\0');
    damaged.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
  };
  WriteDamaged();
  std::mt19937_64 rng(5);
  const auto before = rng;
  std::size_t count = 1;
  testing::internal::CaptureStderr();
  testing::internal::CaptureStdout();
  std::vector<TrialData> selected;
  EXPECT_NO_THROW(selected = SampleDiagramRecords(file, false, 2, rng, &count));
  const std::string infoOutput = testing::internal::GetCapturedStdout();
  const std::string messages = testing::internal::GetCapturedStderr();
  EXPECT_TRUE(selected.empty());
  EXPECT_EQ(count, 0u);
  EXPECT_EQ(rng, before);
  EXPECT_FALSE(std::filesystem::exists(index));
  EXPECT_TRUE(infoOutput.empty()) << infoOutput;
  EXPECT_TRUE(messages.empty()) << messages;

  LOGGING = Logging::VERBOSE;
  WriteDamaged();
  testing::internal::CaptureStderr();
  testing::internal::CaptureStdout();
  EXPECT_TRUE(SampleDiagramRecords(file, false, 2, rng, &count).empty());
  (void)testing::internal::GetCapturedStdout();
  const std::string verboseMessages = testing::internal::GetCapturedStderr();
  EXPECT_NE(verboseMessages.find("unreadable"), std::string::npos) << verboseMessages;
  EXPECT_NE(verboseMessages.find(file.string()), std::string::npos) << verboseMessages;
  std::filesystem::remove_all(directory);
}

////////////////////////////////////////////////////////////
/// @brief Diagram record selection, counting and stratum listing read only the committed part of each stratum file:
///        records appended after the stratum's statistics were written are ignored, a stratum with no committed
///        records is not listed, and a committed frame that cannot be decoded discards the stratum's statistics file.
////////////////////////////////////////////////////////////
TEST(CircuitDiagramRecordCacheTest, ReadersIgnoreUncommittedRecords) {
  const auto directory = GetTestScratchPath() / "FaultSimDiagramUncommittedRecords";
  std::filesystem::remove_all(directory);
  const auto strength = directory / ToScientificString(0.01);
  std::filesystem::create_directories(strength);
  const auto Append = [](const std::filesystem::path& file, std::size_t records, std::uint64_t firstSeed) {
    std::ofstream output(file, std::ios::binary | std::ios::app);
    std::vector<TrialData> trials;
    for (std::size_t index = 0; index < records; ++index) {
      TrialData trial{};
      trial.randomSeed = firstSeed + index;
      trial.trialWeight = 1;
      trial.trialExpectation = 1;
      trials.push_back(trial);
    }
    WriteCompressedTrialDataBatch(output, trials);
  };
  constexpr std::uint64_t uncommittedSeed = 100;
  Append(strength / "0_data.bin.zst", 3, 0);
  WriteExperimentStatsToFile(strength / "0_cumulative_stats.bin", {});
  Append(strength / "0_data.bin.zst", 4, uncommittedSeed);
  WriteExperimentStatsToFile(strength / "1_cumulative_stats.bin", {});
  Append(strength / "1_data.bin.zst", 2, uncommittedSeed);
  Append(strength / "2_data.bin.zst", 2, 0);
  WriteExperimentStatsToFile(strength / "2_cumulative_stats.bin", {});
  {
    std::fstream damaged(strength / "2_data.bin.zst", std::ios::binary | std::ios::in | std::ios::out);
    damaged.seekp(static_cast<std::streamoff>(sizeof(std::uint64_t)));
    const std::string garbage(4, '\0');
    damaged.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
  }

  LOGGING = Logging::NONE;
  std::mt19937_64 rng(5);
  std::size_t count = 0;
  const auto selected = SampleDiagramRecords(strength / "0_data.bin.zst", false, 100, rng, &count);
  EXPECT_EQ(count, 3U);
  ASSERT_EQ(selected.size(), 3U);
  for (const auto& trial : selected) {
    EXPECT_LT(trial.randomSeed, uncommittedSeed);
  }
  EXPECT_EQ(CountDiagramRecords(strength / "1_data.bin.zst", false), 0U);
  EXPECT_EQ(CountDiagramRecords(strength / "2_data.bin.zst", false), 0U);
  EXPECT_FALSE(std::filesystem::exists(strength / "2_cumulative_stats.bin"));
  const auto strata = DiagramStrata(directory, "StabilizerState");
  ASSERT_EQ(strata.size(), 1U);
  EXPECT_EQ(strata.begin()->second, (std::set<std::size_t>{0, 2}));
  std::filesystem::remove_all(directory);
}
