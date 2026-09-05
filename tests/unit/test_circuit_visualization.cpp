////////////////////////////////////////////////////////////
/// @file test_circuit_visualization.cpp
/// @brief Tests for ExportCircuitDiagram (filesystem + content checks).
///
/// Artifacts persist under ${CMAKE_BINARY_DIR}/Testing/Results/Visualizations/Testing/
/// so you can open .tex / .pdf after running FaultSimTests from the build directory.
////////////////////////////////////////////////////////////

#include <TestCircuitVizArtifactDir.hpp>
#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>
#include <test_paths.hpp>

#include <cstdint>
#include <cstdlib>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>

#include <gtest/gtest.h>

namespace {

////////////////////////////////////////////////////////////
/// @class ScopedStreamSilencer
/// @brief RAII redirect of `std::cout` and `std::cerr` to string sinks.
///
/// Suppresses console output during verbose encoding iterations without disabling
/// their diagram exports.
////////////////////////////////////////////////////////////
class ScopedStreamSilencer {
public:
  ////////////////////////////////////////////////////////////
  /// @brief Redirect stdout and stderr into this scope's capture buffers.
  ////////////////////////////////////////////////////////////
  ScopedStreamSilencer()
      : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())),
        oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {}

  ////////////////////////////////////////////////////////////
  /// @brief Restore the original stdout and stderr stream buffers.
  ////////////////////////////////////////////////////////////
  ~ScopedStreamSilencer() {
    std::cout.rdbuf(oldCout_);
    std::cerr.rdbuf(oldCerr_);
  }

private:
  ////////////////////////////////////////////////////////////
  /// @brief Buffer receiving redirected standard output.
  ////////////////////////////////////////////////////////////
  std::ostringstream coutSink_;
  ////////////////////////////////////////////////////////////
  /// @brief Buffer receiving redirected standard error.
  ////////////////////////////////////////////////////////////
  std::ostringstream cerrSink_;
  ////////////////////////////////////////////////////////////
  /// @brief Original standard-output stream buffer, restored at scope exit.
  ////////////////////////////////////////////////////////////
  std::streambuf* oldCout_;
  ////////////////////////////////////////////////////////////
  /// @brief Original standard-error stream buffer, restored at scope exit.
  ////////////////////////////////////////////////////////////
  std::streambuf* oldCerr_;
};

////////////////////////////////////////////////////////////
/// @brief Builds the path for a circuit-visualization `.tex` artifact under the test artifact root.
///
/// Creates the parent directory if needed.
///
/// @param stem Filename stem (without extension) for the output TeX file.
/// @return Absolute path `FaultSimCircuitVizTestArtifactDir() / (stem + ".tex")`.
////////////////////////////////////////////////////////////
std::filesystem::path ArtifactTexPath(
    const std::string& stem) {
  const auto root = FaultSimCircuitVizTestArtifactDir();
  std::filesystem::create_directories(root);
  return root / (stem + ".tex");
}

////////////////////////////////////////////////////////////
/// @brief Returns the PDF path produced alongside a given TeX path (same stem and parent).
///
/// @param texPath Path to a `.tex` file.
/// @return Sibling path with `.pdf` extension.
////////////////////////////////////////////////////////////
std::filesystem::path PdfSibling(
    const std::filesystem::path& texPath) {
  return texPath.parent_path() / (texPath.stem().string() + ".pdf");
}

////////////////////////////////////////////////////////////
/// @brief Heuristic probe for whether an executable exists and responds to a version flag.
///
/// Tries `cmd --version` or `cmd -version` via `std::system`; intended for optional tools
/// (e.g. LaTeX, PDF engines) in visualization tests.
///
/// @param cmd Executable basename or path as passed to the shell.
/// @return True if the probe command exits with status zero.
////////////////////////////////////////////////////////////
bool CommandExists(
    const char* cmd) {
  std::string full =
      std::string(cmd) + " --version >/dev/null 2>&1 || " + cmd + " -version >/dev/null 2>&1";
  return std::system(full.c_str()) == 0;
}

}  // namespace

////////////////////////////////////////////////////////////
/// @brief Verify conceptual writes non empty tex.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ConceptualWritesNonEmptyTex) {
  const std::filesystem::path outTex = ArtifactTexPath("conceptual");

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  c0["I"].push_back({1, 0});
  InstructionCycle c1;
  c1["CNOT"].push_back({0, 0});
  c1["CNOT"].push_back({1, 0});

  const CircuitLayout layout = {c0, c1};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  std::vector<ConceptualNoiseSite> sites;
  sites.push_back({CircuitLocation{0, "H", {{0, 0}}}, "\\mathcal{N}_{D}", NoisePlacement::after});

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.conceptualNoiseSites = std::move(sites);
  p.evolveBatches.clear();
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  EXPECT_GT(std::filesystem::file_size(outTex), 0u);
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("\\documentclass"), std::string::npos);
  EXPECT_NE(tex.find("quantikz"), std::string::npos);
  EXPECT_NE(tex.find("\\begin{document}"), std::string::npos);
  EXPECT_NE(tex.find("\\slice{"), std::string::npos)
      << "Multi-timestep conceptual export should use Quantikz \\slice timestep dividers.";
  EXPECT_EQ(tex.find("\\mathrm{t}="), std::string::npos)
      << "Slice dividers should be unlabeled (no explicit t=... text).";
  EXPECT_NE(tex.find("zigzag"), std::string::npos)
      << "Conceptual noise should use TikZ zigzag decoration on the channel box.";
  const std::size_t lstickPos = tex.find("\\lstick{");
  ASSERT_NE(lstickPos, std::string::npos);
  EXPECT_LT(tex.find("} & ", lstickPos), tex.find("\\gate", lstickPos))
      << "\\lstick should occupy its own first column (closing brace, ampersand, then gate columns).";
  const std::size_t qzBegin = tex.find("\\begin{quantikz}");
  ASSERT_NE(qzBegin, std::string::npos);
  EXPECT_LT(tex.find("\\Fsglabel{H}", qzBegin), tex.find("\\Fsglabel{\\mathcal{N}", qzBegin))
      << "Non-measurement noise should appear after ideal gates in conceptual mode.";

}

////////////////////////////////////////////////////////////
/// @brief Verify wire order groups by coordinate dimension descending.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, WireOrderGroupsByCoordinateDimensionDescending) {
  const std::filesystem::path outTex = ArtifactTexPath("wire_order_dimension_groups");

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  c0["H"].push_back({0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.evolveBatches.clear();
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();

  const std::size_t pos2d = tex.find("\\lstick{$0,0$}");
  const std::size_t pos1d = tex.find("\\lstick{$0$}");
  ASSERT_NE(pos2d, std::string::npos);
  ASSERT_NE(pos1d, std::string::npos);
  EXPECT_LT(pos2d, pos1d)
      << "Two-coordinate wires should appear above one-coordinate wires.";
}

////////////////////////////////////////////////////////////
/// @brief Verify fault trial writes tex with fault style.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, FaultTrialWritesTexWithFaultStyle) {
  const Logging saved = LOGGING;
  LOGGING = Logging::INFO;

  const std::filesystem::path outTex = ArtifactTexPath("fault_trial");

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  c0["I"].push_back({1, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  SampledFaultConfiguration faults;
  CircuitLocation loc{0, "H", {{0, 0}}};
  const std::vector<std::pair<CircuitLocation, uint8_t>> encodedLocalizedSchedule = {{loc, 0}};
  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  faults[0].second.first = {0};
  faults[0].second.second = {labelIndexMap.at("X")};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::FaultTrial;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.faultConfiguration = &faults;
  p.encodedLocalizedSchedule = &encodedLocalizedSchedule;
  p.tryCompilePdf = CommandExists("pdflatex");

  ExportCircuitDiagram(p);
  LOGGING = saved;

  ASSERT_TRUE(std::filesystem::exists(outTex));
  EXPECT_GT(std::filesystem::file_size(outTex), 0u);
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("faultgate"), std::string::npos);
  EXPECT_NE(tex.find("fill=red"), std::string::npos);

  if (p.tryCompilePdf) {
    const auto pdfPath = PdfSibling(outTex);
    ASSERT_TRUE(std::filesystem::exists(pdfPath))
        << "Expected PDF next to " << outTex.string();
    EXPECT_GT(std::filesystem::file_size(pdfPath), 0u);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify fault trial uses sampled pre and post slots around ideal cycle.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, FaultTrialUsesSampledPreAndPostSlotsAroundIdealCycle) {
  const std::filesystem::path outTex = ArtifactTexPath("fault_trial_pre_and_post_order");
  const CircuitLayout layout = {{{"H", {{0, 0}, {1, 0}}}}};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};
  const std::vector<std::pair<CircuitLocation, uint8_t>> encodedLocalizedSchedule = {
      {CircuitLocation{0, "H", {{0, 0}}}, 0},
      {CircuitLocation{0, "H", {{1, 0}}}, 0}};
  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  SampledFaultConfiguration faults;
  faults[0].first.first = {0};
  faults[0].first.second = {labelIndexMap.at("X")};
  faults[0].second.first = {1};
  faults[0].second.second = {labelIndexMap.at("Z")};

  CircuitDiagramExportParams params;
  params.outputTex = outTex;
  params.mode = CircuitDiagramMode::FaultTrial;
  params.encodedCircuit = &encoded;
  params.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  params.faultConfiguration = &faults;
  params.encodedLocalizedSchedule = &encodedLocalizedSchedule;
  params.tryCompilePdf = CommandExists("pdflatex");
  ExportCircuitDiagram(params);

  std::ifstream input(outTex);
  std::stringstream buffer;
  buffer << input.rdbuf();
  const std::string tex = buffer.str();
  const std::size_t preFaultPosition = tex.find("style=faultgate");
  const std::size_t preIdealPosition = tex.find("\\Fsglabel{H}");
  const std::size_t postIdealPosition = tex.rfind("\\Fsglabel{H}");
  const std::size_t postFaultPosition = tex.rfind("style=faultgate");
  ASSERT_NE(preFaultPosition, std::string::npos);
  ASSERT_NE(preIdealPosition, std::string::npos);
  ASSERT_NE(postIdealPosition, std::string::npos);
  ASSERT_NE(postFaultPosition, std::string::npos);
  EXPECT_LT(preFaultPosition, preIdealPosition);
  EXPECT_LT(postIdealPosition, postFaultPosition);
  if (params.tryCompilePdf) {
    ASSERT_TRUE(std::filesystem::exists(PdfSibling(outTex)));
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify conceptual measurement noise precedes measurement gate.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ConceptualMeasurementNoisePrecedesMeasurementGate) {
  const std::filesystem::path outTex = ArtifactTexPath("conceptual_measurement_order");

  InstructionCycle c0;
  c0["MZ"].push_back({0, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  std::vector<ConceptualNoiseSite> sites;
  sites.push_back({CircuitLocation{0, "MZ", {{0, 0}}}, "\\mathcal{N}_{m}", NoisePlacement::before});

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.conceptualNoiseSites = std::move(sites);
  p.evolveBatches.clear();
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_LT(tex.find(",style=fsnoisechannel"), tex.find("\\mathrm{MZ}"))
      << "Noisy measurement should appear in a separate pre-noise column before the measurement gate.";
}

////////////////////////////////////////////////////////////
/// @brief Verify conceptual resolved placement controls ordinary gate and reset columns.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ConceptualResolvedPlacementControlsOrdinaryGateAndResetColumns) {
  ////////////////////////////////////////////////////////////
  /// @brief Export one ideal operation and noise site, then return its TeX text.
  /// Uses `stem` for the artifact filename, `operation` for the single-wire gate,
  /// and `placement` for its relative noise position. Returns the generated TeX document.
  ////////////////////////////////////////////////////////////
  const auto ExportOneCycle = [](
                                  const std::string& stem,
                                  const std::string& operation,
                                  NoisePlacement placement) {
    const std::filesystem::path outTex = ArtifactTexPath(stem);
    const CircuitLayout layout = {{{operation, {{0, 0}}}}};
    const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};
    CircuitDiagramExportParams params;
    params.outputTex = outTex;
    params.mode = CircuitDiagramMode::Conceptual;
    params.encodedCircuit = &encoded;
    params.conceptualNoiseSites = {
        {CircuitLocation{0, operation, {{0, 0}}}, "\\mathcal{N}_{p}", placement}};
    params.tryCompilePdf = false;
    ExportCircuitDiagram(params);

    std::ifstream input(outTex);
    std::stringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
  };

  const std::string beforeGate = ExportOneCycle(
      "conceptual_gate_before", "H", NoisePlacement::before);
  EXPECT_LT(beforeGate.find(",style=fsnoisechannel"), beforeGate.find("\\Fsglabel{H}"));

  const std::string afterGate = ExportOneCycle(
      "conceptual_gate_after", "H", NoisePlacement::after);
  EXPECT_LT(afterGate.find("\\Fsglabel{H}"), afterGate.find(",style=fsnoisechannel"));

  const std::string reset = ExportOneCycle(
      "conceptual_reset_after", "RZ", NoisePlacement::after);
  EXPECT_LT(reset.find("\\mathrm{RZ}"), reset.find(",style=fsnoisechannel"));
}

////////////////////////////////////////////////////////////
/// @brief A mixed cycle with pre/post noise exports TeX and optionally compiles to PDF.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ConceptualMixedCycleWithPreAndPostNoiseExports) {
  const std::filesystem::path outTex = ArtifactTexPath("conceptual_mixed_noise_order");
  const CircuitLayout layout = {
      {{"H", {{0, 0}}}, {"RZ", {{1, 0}}}, {"MZ", {{2, 0}}}}};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  CircuitDiagramExportParams params;
  params.outputTex = outTex;
  params.mode = CircuitDiagramMode::Conceptual;
  params.encodedCircuit = &encoded;
  params.conceptualNoiseSites = {
      {CircuitLocation{0, "H", {{0, 0}}}, "\\mathcal{N}", NoisePlacement::before},
      {CircuitLocation{0, "RZ", {{1, 0}}}, "\\mathcal{N}", NoisePlacement::after},
      {CircuitLocation{0, "MZ", {{2, 0}}}, "\\mathcal{N}", NoisePlacement::before}};
  params.tryCompilePdf = CommandExists("pdflatex");
  ExportCircuitDiagram(params);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  if (params.tryCompilePdf) {
    ASSERT_TRUE(std::filesystem::exists(PdfSibling(outTex)));
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify conceptual noise labels reflect only meaningful channel and strength differences.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ConceptualNoiseLabelsReflectOnlyMeaningfulChannelAndStrengthDifferences) {
  ////////////////////////////////////////////////////////////
  /// @brief Write a localization fixture with separate H and I noise choices.
  /// Writes `filename` with `hChannel`/`hStrength` for H locations and
  /// `iChannel`/`iStrength` for I locations. Strengths are relative physical-metric
  /// multipliers. Returns the written fixture path.
  ////////////////////////////////////////////////////////////
  const auto WriteNoiseFile = [](
                                  const std::string& filename,
                                  const std::string& hChannel,
                                  double hStrength,
                                  const std::string& iChannel,
                                  double iStrength) {
    std::ostringstream config;
    config << "{\n"
           << "  \"useTwoQubitChannels\": false,\n"
           << "  \"relativePhysicalMetricValues\": true,\n"
           << "  \"logicalNoise\": {\n"
           << "    \"gates\": \"NONE\",\n"
           << "    \"initialization\": false,\n"
           << "    \"measurement\": false\n"
           << "  },\n"
           << "  \"physicalNoise\": [\n"
           << "    { \"gateType\": \"H\", \"channel\": \"" << hChannel
           << "\", \"channelInfidelity\": " << hStrength << " },\n"
           << "    { \"gateType\": \"I\", \"channel\": \"" << iChannel
           << "\", \"channelInfidelity\": " << iStrength << " }\n"
           << "  ]\n"
           << "}\n";
    return WriteTestNoiseConfigFile(filename, config.str());
  };

  ////////////////////////////////////////////////////////////
  /// @brief Initialize a two-wire fixture and derive its conceptual noise labels.
  /// Reads the localization fixture at `noiseFile` and returns conceptual noise
  /// sites for the H and I operations.
  ////////////////////////////////////////////////////////////
  const auto BuildSites = [](const std::string& noiseFile) {
    const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {"ConceptualLabels", layout}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        initializationObservableConfigs = {
            {PauliEigenstate{},
             {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "ConceptualLabels"}}}};
    Noise noise(noiseFile, {1e-3, 1e-3, 1});
    Encoding encoding("None");
    encoding().Initialize(
        circuitLayouts,
        initializationObservableConfigs,
        noise,
        false,
        false);
    noise.localization().Initialize(encoding, noise);
    return BuildConceptualNoiseSites(noise);
  };

  const std::string uniformFile = WriteNoiseFile(
      "conceptual_uniform_channel.json",
      "Depolarizing",
      1.0,
      "Depolarizing",
      1.0);
  const std::string multiChannelFile = WriteNoiseFile(
      "conceptual_multiple_channels.json",
      "Depolarizing",
      1.0,
      "Unitary(X)",
      1.0);
  const std::string relativeStrengthFile = WriteNoiseFile(
      "conceptual_relative_strengths.json",
      "Depolarizing",
      1.0,
      "Depolarizing",
      0.5);
  const std::string combinedFile = WriteNoiseFile(
      "conceptual_channels_and_strengths.json",
      "Depolarizing",
      1.0,
      "Unitary(X)",
      0.5);

  const auto uniformSites = BuildSites(uniformFile);
  const auto multiChannelSites = BuildSites(multiChannelFile);
  const auto relativeStrengthSites = BuildSites(relativeStrengthFile);
  const auto combinedSites = BuildSites(combinedFile);
  std::filesystem::remove(uniformFile);
  std::filesystem::remove(multiChannelFile);
  std::filesystem::remove(relativeStrengthFile);
  std::filesystem::remove(combinedFile);

  ASSERT_EQ(uniformSites.size(), 2u);
  for (const ConceptualNoiseSite& site : uniformSites) {
    EXPECT_EQ(site.label, "\\mathcal{N}");
  }

  ASSERT_EQ(multiChannelSites.size(), 2u);
  std::set<std::string> multiChannelLabels;
  for (const ConceptualNoiseSite& site : multiChannelSites) {
    multiChannelLabels.insert(site.label);
    EXPECT_EQ(site.label.find("r="), std::string::npos);
  }
  EXPECT_EQ(multiChannelLabels, (std::set<std::string>{
      "\\mathcal{N}_{0}",
      "\\mathcal{N}_{1}"}));

  ASSERT_EQ(relativeStrengthSites.size(), 2u);
  std::unordered_map<std::string, std::string> relativeLabelByOperation;
  for (const ConceptualNoiseSite& site : relativeStrengthSites) {
    relativeLabelByOperation[site.location.operationType] = site.label;
    EXPECT_EQ(site.label.find("_{"), std::string::npos);
  }
  EXPECT_EQ(relativeLabelByOperation.at("H"), "\\mathcal{N}^{(r=1)}");
  EXPECT_EQ(relativeLabelByOperation.at("I"), "\\mathcal{N}^{(r=0.5)}");

  std::set<std::string> combinedLabels;
  for (const ConceptualNoiseSite& site : combinedSites) {
    combinedLabels.insert(site.label);
  }
  EXPECT_EQ(combinedLabels, (std::set<std::string>{
      "\\mathcal{N}_{0}^{(r=1)}",
      "\\mathcal{N}_{1}^{(r=0.5)}"}));

  const std::filesystem::path outTex =
      ArtifactTexPath("conceptual_channel_and_strength_labels");
  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};
  CircuitDiagramExportParams params;
  params.outputTex = outTex;
  params.mode = CircuitDiagramMode::Conceptual;
  params.encodedCircuit = &encoded;
  params.conceptualNoiseSites = combinedSites;
  params.tryCompilePdf = CommandExists("pdflatex");
  ExportCircuitDiagram(params);
  if (params.tryCompilePdf) {
    ASSERT_TRUE(std::filesystem::exists(PdfSibling(outTex)));
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify timestep dividers in a three-wire conceptual TeX export.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ConceptualThreeWiresTimestepDividers) {
  const std::filesystem::path outTex = ArtifactTexPath("conceptual_three_wire");

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  c0["H"].push_back({1, 0});
  c0["H"].push_back({2, 0});
  InstructionCycle c1;
  c1["X"].push_back({0, 0});
  c1["X"].push_back({1, 0});
  c1["X"].push_back({2, 0});
  const CircuitLayout layout = {c0, c1};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  std::vector<ConceptualNoiseSite> sites;
  sites.push_back({CircuitLocation{0, "H", {{0, 0}}}, "\\mathcal{N}_{0}", NoisePlacement::after});

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.conceptualNoiseSites = std::move(sites);
  p.evolveBatches.clear();
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("\\slice{"), std::string::npos)
      << "Multi-timestep three-qubit export should include Quantikz \\slice dividers.";

}

////////////////////////////////////////////////////////////
/// @brief Verify fault trial writes when not verbose.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, FaultTrialWritesWhenNotVerbose) {
  const Logging saved = LOGGING;
  LOGGING = Logging::INFO;

  const std::filesystem::path outTex = ArtifactTexPath("fault_trial_not_verbose");

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};
  SampledFaultConfiguration faults;

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::FaultTrial;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.faultConfiguration = &faults;
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);
  LOGGING = saved;

  ASSERT_TRUE(std::filesystem::exists(outTex));
  EXPECT_GT(std::filesystem::file_size(outTex), 0u);
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_EQ(tex.find("\\midstick"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify fault trial uses slice for timestep boundaries.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, FaultTrialUsesSliceForTimestepBoundaries) {
  const std::filesystem::path outTex = ArtifactTexPath("fault_trial_slice");

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  InstructionCycle c1;
  c1["MZ"].push_back({0, 0});
  const CircuitLayout layout = {c0, c1};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};
  SampledFaultConfiguration faults;

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::FaultTrial;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.faultConfiguration = &faults;
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("\\slice{"), std::string::npos);
  EXPECT_EQ(tex.find("\\midstick"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify fault trial post gate fault remains before slice boundary.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, FaultTrialPostGateFaultRemainsBeforeSliceBoundary) {
  const std::filesystem::path outTex = ArtifactTexPath("fault_trial_post_fault_before_slice");

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  InstructionCycle c1;
  c1["X"].push_back({0, 0});
  const CircuitLayout layout = {c0, c1};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  SampledFaultConfiguration faults;
  CircuitLocation loc{0, "H", {{0, 0}}};
  const std::vector<std::pair<CircuitLocation, uint8_t>> encodedLocalizedSchedule = {{loc, 0}};
  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  faults[0].second.first = {0};
  faults[0].second.second = {labelIndexMap.at("Z")};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::FaultTrial;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.faultConfiguration = &faults;
  p.encodedLocalizedSchedule = &encodedLocalizedSchedule;
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  const std::size_t idealPos = tex.find("\\Fsglabel{H}");
  const std::size_t postFaultPos = tex.find("style=faultgate");
  const std::size_t slicePos = tex.find("\\slice{}");
  ASSERT_NE(idealPos, std::string::npos);
  ASSERT_NE(postFaultPos, std::string::npos);
  ASSERT_NE(slicePos, std::string::npos);
  EXPECT_LT(idealPos, postFaultPos)
      << "Post-gate faults must appear after the ideal gate column.";
  EXPECT_LT(postFaultPos, slicePos)
      << "Slice boundary should be attached after the post-gate fault column.";
}

////////////////////////////////////////////////////////////
/// @brief Verify fault trial under logging path produces pdf.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, FaultTrialUnderLoggingPathExportsTexAndOptionalPdf) {
  const Logging savedLog = LOGGING;
  const std::filesystem::path savedLoggingPath = LOGGING_PATH;
  const std::filesystem::path mirrorRoot = "Testing" / LOGGING_PATH;
  LOGGING_PATH = mirrorRoot;
  LOGGING = Logging::INFO;

  std::filesystem::path faultTex = LOGGING_PATH / "CircuitDiagrams" / "TestEncoding" / "TestNoise" /
      ("fault_under_logging_path.tex");
  std::filesystem::create_directories(faultTex.parent_path());

  InstructionCycle c0;
  c0["H"].push_back({0, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};
  SampledFaultConfiguration faults;
  CircuitLocation loc{0, "H", {{0, 0}}};
  const std::vector<std::pair<CircuitLocation, uint8_t>> encodedLocalizedSchedule = {{loc, 0}};
  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  faults[0].second.first = {0};
  faults[0].second.second = {labelIndexMap.at("Z")};

  CircuitDiagramExportParams p;
  p.outputTex = faultTex;
  p.mode = CircuitDiagramMode::FaultTrial;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.faultConfiguration = &faults;
  p.encodedLocalizedSchedule = &encodedLocalizedSchedule;
  p.tryCompilePdf = CommandExists("pdflatex");

  ExportCircuitDiagram(p);

  LOGGING = savedLog;
  LOGGING_PATH = savedLoggingPath;

  ASSERT_TRUE(std::filesystem::exists(faultTex));
  EXPECT_GT(std::filesystem::file_size(faultTex), 0u);
  if (p.tryCompilePdf) {
    const auto pdfPath = PdfSibling(faultTex);
    ASSERT_TRUE(std::filesystem::exists(pdfPath))
        << "PDF should appear next to .tex under mirrored LOGGING_PATH: " << pdfPath.string();
    EXPECT_GT(std::filesystem::file_size(pdfPath), 0u);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify packs overlapping CNOT spans into separate columns.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, PacksOverlappingCnotSpansIntoSeparateColumns) {
  const std::filesystem::path outTex = ArtifactTexPath("cnot_overlap_split");

  InstructionCycle c0;
  c0["CNOT"].push_back({0, 0});
  c0["CNOT"].push_back({3, 0});
  c0["CNOT"].push_back({1, 0});
  c0["CNOT"].push_back({2, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("\\lstick{$0,0$} & \\ctrl{3}  & \\qw"), std::string::npos);
  EXPECT_NE(tex.find("\\lstick{$1,0$} & \\qw  & \\ctrl{1}"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify packs CNOT and single qubit span conflicts into separate columns.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, PacksCnotAndSingleQubitSpanConflictsIntoSeparateColumns) {
  const std::filesystem::path outTex = ArtifactTexPath("cnot_single_span_split");

  InstructionCycle c0;
  c0["CNOT"].push_back({0, 0});
  c0["CNOT"].push_back({3, 0});
  c0["H"].push_back({2, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  const std::string rowPrefix = "\\lstick{$2,0$} & \\qw  & ";
  const std::size_t rowPos = tex.find(rowPrefix);
  ASSERT_NE(rowPos, std::string::npos)
      << "Qubit {2,0} should have an idle first ideal column before its H gate.";
  const std::size_t gatePos = tex.find("\\gate[disable auto height", rowPos);
  ASSERT_NE(gatePos, std::string::npos)
      << "Expected an ideal gate in the follow-up column for qubit {2,0}.";
  EXPECT_NE(tex.find("{\\Fsglabel{H}}", gatePos), std::string::npos)
      << "Expected the follow-up gate on qubit {2,0} to be H.";
}

////////////////////////////////////////////////////////////
/// @brief Verify swap uses quantikz swap and target x.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, SwapUsesQuantikzSwapAndTargetX) {
  const std::filesystem::path outTex = ArtifactTexPath("swap_quantikz");

  InstructionCycle c0;
  c0["SWAP"].push_back({0, 0});
  c0["SWAP"].push_back({1, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("\\swap{1}"), std::string::npos);
  EXPECT_NE(tex.find("\\targX{}"), std::string::npos);
  EXPECT_EQ(tex.find("\\Fsglabel{\\mathrm{SWAP}}"), std::string::npos)
      << "SWAP should use \\swap/\\targX lines, not boxed SWAP labels.";
}

////////////////////////////////////////////////////////////
/// @brief Verify packs overlapping swap spans into separate columns.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, PacksOverlappingSwapSpansIntoSeparateColumns) {
  const std::filesystem::path outTex = ArtifactTexPath("swap_overlap_split");

  InstructionCycle c0;
  c0["SWAP"].push_back({0, 0});
  c0["SWAP"].push_back({3, 0});
  c0["SWAP"].push_back({1, 0});
  c0["SWAP"].push_back({2, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("\\lstick{$0,0$} & \\swap{3}  & \\qw"), std::string::npos);
  EXPECT_NE(tex.find("\\lstick{$1,0$} & \\qw  & \\swap{1}"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify controlled gate rendering for cx cy cz.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, ControlledGateRenderingForCxCyCz) {
  const std::filesystem::path outTex = ArtifactTexPath("controlled_gate_rendering");

  InstructionCycle c0;
  c0["CX"].push_back({0, 0});
  c0["CX"].push_back({1, 0});
  c0["CY"].push_back({2, 0});
  c0["CY"].push_back({3, 0});
  c0["CZ"].push_back({4, 0});
  c0["CZ"].push_back({5, 0});
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.evolveBatches = BuildEvolveBatchesErrorCorrectionCodeBase(encoded, false);
  p.tryCompilePdf = false;

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  std::ifstream in(outTex);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string tex = buf.str();
  EXPECT_NE(tex.find("\\ctrl{1}"), std::string::npos);
  EXPECT_NE(tex.find("\\targ{}"), std::string::npos);
  EXPECT_NE(tex.find("\\Fsglabel{Y}"), std::string::npos);
  EXPECT_NE(tex.find("\\Fsglabel{Z}"), std::string::npos);
  EXPECT_EQ(tex.find("\\Fsglabel{\\mathrm{CX}}"), std::string::npos)
      << "CX should render with control-target CNOT symbology, not boxed CX labels.";
}

////////////////////////////////////////////////////////////
/// @brief Export a seeded small schedule to TeX and optionally compile its PDF.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, SeededSmallScheduleExportsTexAndOptionalPdf) {
  std::mt19937 rng(42);
  std::uniform_int_distribution<std::uint16_t> dQ(0, 2);

  InstructionCycle c0;
  for (std::uint16_t i = 0; i < 3; ++i) {
    c0["H"].push_back({dQ(rng), i});
  }
  const CircuitLayout layout = {c0};
  const std::vector<std::vector<CircuitLayout>> encoded = {{layout}};

  const std::filesystem::path outTex = ArtifactTexPath("random");

  CircuitDiagramExportParams p;
  p.outputTex = outTex;
  p.mode = CircuitDiagramMode::Conceptual;
  p.encodedCircuit = &encoded;
  p.evolveBatches.clear();
  p.tryCompilePdf = CommandExists("pdflatex");

  ExportCircuitDiagram(p);

  ASSERT_TRUE(std::filesystem::exists(outTex));
  EXPECT_GT(std::filesystem::file_size(outTex), 0u);

  if (p.tryCompilePdf) {
    const auto pdfPath = PdfSibling(outTex);
    ASSERT_TRUE(std::filesystem::exists(pdfPath))
        << "Expected PDF next to " << outTex.string();
    EXPECT_GT(std::filesystem::file_size(pdfPath), 0u);
  }
}

////////////////////////////////////////////////////////////
/// @brief Disabled check for fault-trial diagrams from verbose None and CliNR runs.
////////////////////////////////////////////////////////////
TEST(CircuitVisualization, DISABLED_VerboseEncodingRunsExportFaultTrialDiagramsForNoneAndCliNR) {
  const Logging savedLog = LOGGING;
  const std::filesystem::path savedLoggingPath = LOGGING_PATH;
  const std::filesystem::path testLoggingPath = "Testing" / LOGGING_PATH;
  std::filesystem::remove_all(testLoggingPath);
  std::filesystem::create_directories(testLoggingPath);
  LOGGING_PATH = testLoggingPath;
  LOGGING = Logging::VERBOSE;

  std::mt19937 rng(1337);
  std::uniform_int_distribution<int> qubitDistribution(3, 4);
  std::uniform_int_distribution<int> depthDistribution(5, 7);
  const std::vector<std::string> encodingSchemes = {
      "None",
      "CliNR(2.0|1)",
      "CliNR(4.0|1)"};
  constexpr std::size_t trialsPerScheme = 5;
  constexpr std::size_t circuitsPerTrial = 1;

  for (const std::string& scheme : encodingSchemes) {
    for (std::size_t trial = 0; trial < trialsPerScheme; ++trial) {
      for (std::size_t circuitIdx = 0; circuitIdx < circuitsPerTrial; ++circuitIdx) {
        ScopedStreamSilencer silenceEncodingIteration;
        std::unordered_map<std::string, CircuitLayout> circuitLayouts;
        const std::size_t qubits = qubitDistribution(rng);
        const std::size_t depth = depthDistribution(rng);
        const std::string name =
            "RandomTrial_" + FilesystemPathSanitizer(scheme) + "_" + std::to_string(trial) + "_" +
            std::to_string(circuitIdx);
        circuitLayouts[name] = Random::GenerateRandomUniformCliffordCircuit(qubits, depth, true);

        std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-3, 1};
        Noise noise("Depolarizing", noiseRange);
        Encoding enc(scheme);
        std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;
        std::vector<QubitCoordinates> reg;
        reg.reserve(qubits);
        for (std::size_t i = 0; i < qubits; ++i) {
          reg.push_back({{static_cast<std::uint16_t>(i)}});
        }
        PauliOperator registerWideZ{false, {}};
        for (const auto& q : reg) {
          registerWideZ.second[q] = 'Z';
        }
        initObs[PauliEigenstate{}] = {{std::move(registerWideZ), name}};
        ASSERT_NO_THROW(enc().Initialize(circuitLayouts, initObs, noise, false, false));
        ASSERT_NO_THROW(noise.localization().Initialize(enc, noise));
        noise.localization().UpdateNoiseParameter(1e-3, 1);
        ASSERT_NO_THROW(noise.localization().ConstructNoiseMap(enc, noise));
        Decoding decoding({NATIVE_DECODER_IDENTIFIER});
        ASSERT_NO_THROW((void)enc().Run(noise, decoding));
      }
    }
  }

  LOGGING = savedLog;
  LOGGING_PATH = savedLoggingPath;

  const std::filesystem::path diagramRoot = testLoggingPath / "CircuitDiagrams";
  ASSERT_TRUE(std::filesystem::exists(diagramRoot));

  std::size_t texCount = 0;
  std::size_t redFaultGateCount = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(diagramRoot)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".tex") {
      continue;
    }
    ++texCount;
    std::ifstream in(entry.path());
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string tex = buf.str();
    if (tex.find("style=faultgate") != std::string::npos && tex.find("fill=red") != std::string::npos) {
      ++redFaultGateCount;
    }
  }

  const std::size_t expectedCount = encodingSchemes.size() * trialsPerScheme * circuitsPerTrial;
  EXPECT_GE(texCount, expectedCount)
      << "Expected at least one fault-trial .tex per scheme/trial under LOGGING_PATH/CircuitDiagrams.";
  EXPECT_GE(redFaultGateCount, expectedCount)
      << "Expected generated fault-trial diagrams to contain red fault gate styling and fault usage.";
}
