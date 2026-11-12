////////////////////////////////////////////////////////////
/// @file test_visualization_pipeline.cpp
/// @brief Visualization entry-point tests using parameter calls and configuration fixtures.
///
/// Integration coverage exercises configured data, collation and rendering
/// together, including generated files and external plotting processes.
///
/// Checks metric conversion, generated data, labels, and Portable Network Graphics (PNG) and Scalable Vector Graphics
/// (SVG) artifacts under the configured `RESULTS_PATH`. No simulation is needed for the synthetic result fixtures.
///
/// Plotting runs through FaultSim's own GNUplot build. `ApplyTestPathRedirects()` restores test output roots after
/// parsing.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Collation/FaultCountData.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>
#include <Simulation/Visualization/Visualization.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <test_paths.hpp>
#include <unordered_map>
#include <vector>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Built-in memory policies keep ideal endpoints around the correctly sized solid body.
///
/// Uses the production Memory constructor for CodeCapacity and CircuitLevel memory.
////////////////////////////////////////////////////////////
TEST(SpacetimeVisualization, MemoryLocalizationDeterminesEndpointModes) {
  for (const std::size_t distance : {3, 5, 7}) {
    for (const bool circuitLevel : {false, true}) {
      for (const std::string state : {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}) {
        const std::string config = "Memory(" + state + ")";
        const std::string scheme = (circuitLevel ? "Depolarizing[CircuitLevel(0)]" : "Depolarizing[CodeCapacity]");
        SCOPED_TRACE(config + " " + scheme + " d=" + std::to_string(distance));
        // Geometry-only probe: decoder calibration does not affect the description.
        Memory memory(
            config,
            scheme,
            {.001, .001, 1},
            "ChannelInfidelity(WRST)",
            "RotatedSurfaceCode(" + std::to_string(distance) + ")",
            {},
            "StabilizerState",
            true);
        memory.noise.localization().ConstructNoiseMap(memory.encoding, memory.noise);
        EXPECT_FALSE(memory.encoding().HasNoisyInitalization());
        EXPECT_FALSE(memory.encoding().HasNoisyObservables());
        const auto before = memory.encoding().GetEncodedCircuit();
        const auto description = memory.encoding().DescribeCircuit(config, memory.noise, "StabilizerState");
        EXPECT_EQ(before, memory.encoding().GetEncodedCircuit());
        EXPECT_TRUE(description.cachedPreparation);
        EXPECT_TRUE(description.idealReadout);
        ASSERT_FALSE(description.preparation.empty());
        EXPECT_EQ(description.readout.size(), 8U);
        std::size_t depth = 0;
        for (const auto& batch : description.batches) {
          depth += MaxDepth(batch);
        }
        EXPECT_EQ(depth, 8 * (circuitLevel ? distance : 1));
        EXPECT_EQ(
            memory.noise.localization().GetFaultLocationCount(),
            circuitLevel ? 8 * distance * (2 * distance * distance - 1) : distance * distance);
        const double begin = description.preparation.size();
        const double end = begin + depth;
        std::size_t caps = 0;
        std::size_t bodyFaces = 0;
        for (const auto& face : description.spacetimeDefects) {
          if (face.temporal) {
            ++caps;
            EXPECT_TRUE(face.ideal);
          }
          if (face.type != 'X' && face.type != 'Z') {
            continue;
          }
          for (const auto& point : face.vertices) {
            if (!face.ideal) {
              EXPECT_GE(point[2], begin);
              EXPECT_LE(point[2], end);
            } else {
              EXPECT_TRUE(point[2] <= begin || point[2] >= end);
            }
          }
          bodyFaces += !face.ideal;
        }
        EXPECT_EQ(caps, (state[1] == 'Y') ? 4U : 2U);
        EXPECT_EQ(bodyFaces, 4U);
        const auto mesh = BuildCircuitSpacetimeMesh(description);
        EXPECT_TRUE(
            std::any_of(mesh.begin(), mesh.end(), [](const auto& triangle) { return triangle.color[3] == 0.28; }));
        EXPECT_TRUE(
            std::any_of(mesh.begin(), mesh.end(), [](const auto& triangle) { return triangle.color[3] == 1.0; }));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Rendering rejects malformed spacetime descriptions before creating artifacts.
////////////////////////////////////////////////////////////
TEST(SpacetimeVisualization, InvalidGeometryDoesNotPublish) {
  RenderScratch scratch;
  const auto prefix = scratch.directory / "invalid";
  CircuitDiagramDescription description;
  description.spacetimeCodeDistance = 3;
  description.spacetimeReferenceRoundCycles = 8;
  EXPECT_NO_THROW(RenderCircuitSpacetime(description, prefix, false));
  EXPECT_FALSE(std::filesystem::exists(prefix.string() + ".pdf"));
  const double largest = std::numeric_limits<double>::max();
  for (const CircuitSpacetimeDefect& defect : std::vector<CircuitSpacetimeDefect>{
           {'Q', {{0, 0, 0}, {1, 1, 1}}, false, {}},
           {'X', {{0, 0, 0}, {1, 1, 1}}, false, {}},
           {'Y', {{0, 0, 0}, {1, 1, std::numeric_limits<double>::quiet_NaN()}}, false, {}},
           {'Y', {{-largest, 0, 0}, {largest, 1, 1}}, false, {}}}) {
    description.spacetimeDefects = {defect};
    EXPECT_THROW(RenderCircuitSpacetime(description, prefix, false), std::invalid_argument);
  }
  EXPECT_FALSE(std::filesystem::exists(prefix.string() + ".pdf"));
  EXPECT_FALSE(std::filesystem::exists(prefix.string() + ".png"));
  EXPECT_FALSE(std::filesystem::exists(prefix.string() + ".usda"));
}

////////////////////////////////////////////////////////////
/// @brief Vector and raster exports cover surfaces, temporal faces, walls, and twist paths.
///
/// This synthetic fixture tests rendering only. Physical schedules are verified by encoding tests.
////////////////////////////////////////////////////////////
TEST(SpacetimeVisualization, BoundaryStylesRenderInBothThemes) {
  const std::vector<CircuitSpacetimeDefect> defects{
      {'X', {{0, 0, 0}, {3, 0, 0}, {3, 0, 24}, {0, 0, 24}}, false, "X side"},
      {'Z', {{0, 0, 0}, {0, 3, 0}, {0, 3, 24}, {0, 0, 24}}, false, "Z side"},
      {'Z', {{0, 0, 0}, {3, 0, 0}, {3, 3, 0}, {0, 3, 0}}, true, "Preparation"},
      {'X', {{0, 0, 24}, {3, 0, 24}, {3, 3, 24}, {0, 3, 24}}, true, "Measurement"},
      {'H', {{0, 0, 12}, {3, 3, 12}, {3, 3, 24}, {0, 0, 24}}, false, "Domain wall"},
      {'Y', {{0, 0, 0}, {0, 0, 12}, {3, 3, 24}}, false, "Twist"}};
  const auto directory = RESULTS_PATH / "Visualizations" / "Testing" / "Spacetime";
  std::filesystem::create_directories(directory);
  for (bool dark : {false, true}) {
    const auto prefix = directory / (dark ? "renderer-fixture-dark" : "renderer-fixture-light");
    CircuitDiagramDescription description;
    description.spacetimeDefects = defects;
    description.spacetimeCodeDistance = 3;
    description.spacetimeReferenceRoundCycles = 8;
    description.encodingIdentifier = "Renderer fixture - not a compiled logical circuit";
    ASSERT_NO_THROW(RenderCircuitSpacetime(description, prefix, dark));
    EXPECT_GT(std::filesystem::file_size(prefix.string() + ".usda"), 1000);
    std::ifstream pdf(prefix.string() + ".pdf", std::ios::binary);
    std::string header(5, '\0');
    pdf.read(header.data(), header.size());
    EXPECT_EQ(header, "%PDF-");
    auto* png = cairo_image_surface_create_from_png((prefix.string() + ".png").c_str());
    ASSERT_EQ(cairo_surface_status(png), CAIRO_STATUS_SUCCESS);
    EXPECT_EQ(cairo_image_surface_get_width(png), 1200);
    EXPECT_EQ(cairo_image_surface_get_height(png), 950);
    cairo_surface_flush(png);
    const auto* pixels = cairo_image_surface_get_data(png);
    const auto stride = cairo_image_surface_get_stride(png);
    std::size_t opaqueRed = 0;
    std::size_t opaqueBlue = 0;
    for (int y = 100; y < 850; ++y) {
      for (int x = 200; x < 1000; ++x) {
        std::uint32_t pixel;
        std::memcpy(&pixel, pixels + y * stride + 4 * x, sizeof(pixel));
        const int red = (pixel >> 16) & 255;
        const int green = (pixel >> 8) & 255;
        const int blue = pixel & 255;
        opaqueRed += (std::abs(red - 242) <= 1 && std::abs(green - 15) <= 1 && std::abs(blue - 9) <= 1);
        opaqueBlue += (std::abs(red - 41) <= 1 && std::abs(green - 77) <= 1 && std::abs(blue - 255) <= 1);
      }
    }
    EXPECT_GT(opaqueRed, 1000U);
    EXPECT_GT(opaqueBlue, 1000U);
    cairo_surface_destroy(png);
  }
}

////////////////////////////////////////////////////////////
/// @brief Real compiled schedules publish spacetime files only when visualization is invoked.
///
/// H and idle memory cross the complete conceptual export path. S and Bell exercise the
/// same native spacetime renderer without duplicating their large wire Portable Document Format (PDF) files.
/// The fixtures derive geometry from ordinary encoding descriptions.
////////////////////////////////////////////////////////////
TEST(SpacetimeVisualization, SurfaceCompilerExportsDeferredGeometry) {
  for (const std::string operation : {"H", "S", "Bell", "I"}) {
    SCOPED_TRACE(operation);
    const bool bell = (operation == "Bell");
    const CircuitLayout circuit =
        (bell ? CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}} : CircuitLayout{{{operation, {{0}}}}});
    PauliEigenstate initial{{{0}, {'Z', true}}};
    if (bell) {
      initial[{1}] = {'Z', true};
    }
    const PauliOperator observable{false, {{{0}, 'Z'}}};
    Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
    noise.localization().UpdateNoiseParameter(0.0, 0);
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{operation, circuit}}, {{initial, {{observable, operation}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    const auto description = encoding().DescribeCircuit(operation, noise, "StabilizerState");
    EXPECT_EQ(description.circuitConfig, operation);
    EXPECT_EQ(description.noiseIdentifier, noise.GetNoiseIdentifier());
    EXPECT_EQ(description.noisePlacementIdentifier, noise.GetNoisePlacementIdentifier());
    ASSERT_FALSE(description.spacetimeDefects.empty());
    ASSERT_FALSE(description.spacetimeNotes.empty());
    if (operation != "I") {
      EXPECT_TRUE(
          std::any_of(description.spacetimeNotes.begin(), description.spacetimeNotes.end(), [](const auto& note) {
            return note.starts_with("Occupied qubit-cycles:");
          }));
      EXPECT_TRUE(
          std::any_of(description.spacetimeNotes.begin(), description.spacetimeNotes.end(), [](const auto& note) {
            return note.starts_with("L0 X:");
          }));
    }
    for (const auto& wire : description.wires) {
      EXPECT_TRUE(description.positions.contains(wire));
    }
    RenderScratch scratch;
    const auto directory = scratch.directory / operation;
    EXPECT_FALSE(std::filesystem::exists(directory));
    if (operation == "H" || operation == "I") {
      ASSERT_NO_THROW(RenderConceptualCircuit(description, directory, false));
      EXPECT_TRUE(std::filesystem::exists(directory / "circuit.pdf"));
    } else {
      std::filesystem::create_directories(directory);
      ASSERT_NO_THROW(RenderCircuitSpacetime(description, directory / "spacetime", false));
    }
    EXPECT_GT(std::filesystem::file_size(directory / "spacetime.pdf"), 1000);
    EXPECT_GT(std::filesystem::file_size(directory / "spacetime.usda"), 1000);
    auto* png = cairo_image_surface_create_from_png((directory / "spacetime.png").c_str());
    EXPECT_EQ(cairo_surface_status(png), CAIRO_STATUS_SUCCESS);
    cairo_surface_destroy(png);
  }
}

////////////////////////////////////////////////////////////
/// @brief Writes a synthetic fault-count collation file, including probabilities and sample counts, and marks its
///        collated folder as completed with the collation settings of @p cfg.
///
/// @param cfg Configuration supplying output paths and confidence settings.
/// @param circuit Circuit identifier for the fixture.
/// @param encoding Encoding identifier for the fixture.
/// @param parameter Noise-strength coordinate.
/// @param estimator Estimator identifier.
/// @param exact Exact fault-count observations.
/// @param fit Column-major fitted curve and uncertainty bounds.
/// @param probability Fault-count probability table.
/// @param conditional Whether the fixture represents conditional contributions.
////////////////////////////////////////////////////////////
static void TestVisualizationPipelineWriteFaultFixture(
    const Configurator& cfg,
    const std::string& circuit,
    const std::string& encoding,
    double parameter,
    const std::string& estimator,
    std::vector<std::vector<double>> exact,
    const std::vector<std::vector<double>>& fit,
    std::vector<std::vector<double>> probability = {},
    bool conditional = false) {
  if (exact.size() == 5) {
    exact.emplace_back(exact.front().size(), 50);
  }
  if (probability.empty()) {
    Experiment experiment(
        circuit,
        "Depolarizing",
        {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution},
        cfg.physicalMetric,
        encoding,
        {},
        "StabilizerState",
        cfg.quickSimulation,
        cfg.useRejectionSampling,
        cfg.minimumRejectionAcceptance,
        cfg.interpolateFaultCounts,
        cfg.useFaultCountRange,
        cfg.minFaultCount,
        cfg.maxFaultCount,
        cfg.confidenceLevel,
        cfg.noisePlacement,
        cfg.decompositionApproximationTolerance);
    probability.resize(2);
    for (const auto& [k, p] : experiment.GetFaultDistribution(parameter)) {
      probability[0].push_back(k);
      probability[1].push_back(p);
    }
  }
  const auto path = RESULTS_PATH / "CollatedData" /
      Experiment::GetExperimentPath(
                        circuit,
                        encoding,
                        "Depolarizing",
                        cfg.physicalMetric,
                        "StabilizerState",
                        "NATIVE",
                        cfg.noisePlacement,
                        cfg.decompositionApproximationTolerance) /
      ToScientificString(parameter);
  WriteFaultCountData(
      path / (estimator + "_FaultCount.bin"), {exact, fit, probability, cfg.confidenceLevel, conditional});
  WriteCollationSettings(path.parent_path(), ConfiguredCollationSettings(cfg, "StabilizerState"));
}

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Inspects Institute of Electrical and Electronics Engineers (IEEE) 754 exponent bits without relying on
///        floating-point finiteness optimizations.
///
/// @param value Value to classify.
/// @return True for finite doubles.
////////////////////////////////////////////////////////////
static bool TestVisualizationPipelineIsIeeeFinite(double value) {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

////////////////////////////////////////////////////////////
/// @brief Inspects IEEE-754 exponent and mantissa bits for not-a-number (NaN).
///
/// @param value Value to classify.
/// @return True for a NaN bit pattern.
////////////////////////////////////////////////////////////
static bool TestVisualizationPipelineIsIeeeNan(double value) {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL && (bits & 0x000fffffffffffffULL) != 0;
}

////////////////////////////////////////////////////////////
/// @brief Counts regular files ending in `.png` under @p root (recursive).
///
/// @param root Directory tree to scan (may be missing; then returns zero).
/// @return Number of PNG files found.
////////////////////////////////////////////////////////////
static std::size_t TestVisualizationPipelineCountPngUnder(const std::filesystem::path& root) {
  std::size_t n = 0;
  if (!std::filesystem::exists(root)) {
    return 0;
  }
  for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".png") {
      ++n;
    }
  }
  return n;
}

////////////////////////////////////////////////////////////
/// @brief Finds regular files recursively beneath a test output root.
///
/// @param root Root directory to search.
/// @param extension Required filename extension, including its leading dot.
/// @return Matching paths in traversal order; empty if the root does not exist.
////////////////////////////////////////////////////////////
static std::vector<std::filesystem::path> TestVisualizationPipelineFilesWithExtensionUnder(
    const std::filesystem::path& root,
    const std::string& extension) {
  std::vector<std::filesystem::path> files;
  if (!std::filesystem::exists(root)) {
    return files;
  }
  for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == extension) {
      files.push_back(entry.path());
    }
  }
  return files;
}

////////////////////////////////////////////////////////////
/// @brief Reads a text fixture into a string.
///
/// @param path Filesystem path to inspect.
/// @return Stream contents; an unreadable stream yields no extracted text.
////////////////////////////////////////////////////////////
static std::string TestVisualizationPipelineReadTextFile(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::stringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

////////////////////////////////////////////////////////////
/// @brief Writes a two-point fitted-curve fixture under the selected experiment result path.
///
/// @param circuitConfig Circuit configuration identifier.
/// @param mean Mean at the first point; the second point uses mean + 0.01.
/// @param simulatorIdentifier Simulator backend identifier.
/// @param noisePlacement Before/after placement used in the fixture's cache identity.
/// @return Collated folder holding the fixture.
////////////////////////////////////////////////////////////
static std::filesystem::path TestVisualizationPipelineWriteChannelInfidelityFitData(
    const std::string& circuitConfig,
    double mean,
    const std::string& simulatorIdentifier = "StabilizerState",
    NoisePlacement noisePlacement = NoisePlacement::AFTER) {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, simulatorIdentifier, "NATIVE", noisePlacement);
  const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::create_directories(collatedDir);
  const std::vector<std::vector<double>> fitData = {
      {1e-3, 1e-2}, {mean, mean + 0.01}, {1e-4, 1e-4}, {std::max(1e-6, mean - 0.01), mean}, {mean + 0.02, mean + 0.03}};
  WriteData(collatedDir / "Fit_Data.txt", fitData);
  if (simulatorIdentifier == "StabilizerState") {
    WriteData(collatedDir / "NIS_Fit_Data.txt", fitData);
  }
  return collatedDir;
}

////////////////////////////////////////////////////////////
/// @brief Marks collated fixture folders as completed with the collation settings of a configuration.
///
/// @param cfg Configuration the fixtures are visualized with.
/// @param simulatorIdentifier Simulator backend of the fixtures.
/// @param folders Collated fixture folders.
////////////////////////////////////////////////////////////
static void TestVisualizationPipelineWriteCollationSettings(
    const Configurator& cfg,
    const std::string& simulatorIdentifier,
    const std::vector<std::filesystem::path>& folders) {
  for (const auto& folder : folders) {
    WriteCollationSettings(folder, ConfiguredCollationSettings(cfg, simulatorIdentifier));
  }
}

////////////////////////////////////////////////////////////
/// @brief Removes the selected experiment's collated fixture directory.
///
/// @param circuitConfig Circuit configuration identifier.
/// @param simulatorIdentifier Simulator backend identifier.
/// @param noisePlacement Before/after placement used in the fixture's cache identity.
////////////////////////////////////////////////////////////
static void TestVisualizationPipelineRemoveChannelInfidelityFitData(
    const std::string& circuitConfig,
    const std::string& simulatorIdentifier = "StabilizerState",
    NoisePlacement noisePlacement = NoisePlacement::AFTER) {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, simulatorIdentifier, "NATIVE", noisePlacement);
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);
}

////////////////////////////////////////////////////////////
/// @brief Empty, space-padded and unknown-argument physical sweep factors make the configuration throw.
////////////////////////////////////////////////////////////
TEST(VisualizationValidationTest, InvalidPhysicalSweepFactorFormsThrow) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimInvalidPhysicalSweepFactorViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const auto WriteConfig = [&](const std::string& sweepFactor) {
    const std::filesystem::path configPath = testRoot / ("invalid_" + SanitizeFilenameToken(sweepFactor) + ".ini");
    std::ofstream cfg(configPath);
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = Random(Brickwork|2|2|2)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 2\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = " << sweepFactor << "\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
    return configPath;
  };

  for (const std::string sweepFactor :
       {"ChannelInfidelity()", "ChannelInfidelity( WRST )", "FaultProbability(AVERAGE)"}) {
    const std::filesystem::path configPath = WriteConfig(sweepFactor);
    EXPECT_THROW(
        ([&] {
          std::vector<std::string> args = {"FaultSim", configPath.string()};
          std::vector<char*> argv;
          argv.reserve(args.size());
          for (auto& arg : args) {
            argv.push_back(arg.data());
          }
          Configurator cfg(argv.size(), argv.data());
          ApplyTestPathRedirects();
          Visualization(cfg);
        }()),
        std::invalid_argument)
        << sweepFactor;
  }
}

////////////////////////////////////////////////////////////
/// @class TestVisualizationPipelineScopedStreamSilencer
/// @brief Resource-acquisition-is-initialization (RAII) redirect of `std::cout` and `std::cerr` for quiet visualization
///        pipeline runs.
///
/// Used so verbose visualization logging does not flood the test runner while PNG artifacts are generated.
////////////////////////////////////////////////////////////
class TestVisualizationPipelineScopedStreamSilencer {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Redirects stdout and stderr into this scope's capture buffers.
    ////////////////////////////////////////////////////////////
    TestVisualizationPipelineScopedStreamSilencer()
        : oldCout(std::cout.rdbuf(coutSink.rdbuf())), oldCerr(std::cerr.rdbuf(cerrSink.rdbuf())) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the original stdout and stderr stream buffers.
    ////////////////////////////////////////////////////////////
    ~TestVisualizationPipelineScopedStreamSilencer() {
      std::cout.rdbuf(oldCout);
      std::cerr.rdbuf(oldCerr);
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard output.
    ////////////////////////////////////////////////////////////
    std::ostringstream coutSink;

    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard error.
    ////////////////////////////////////////////////////////////
    std::ostringstream cerrSink;

    ////////////////////////////////////////////////////////////
    /// @brief Original standard-output stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCout;

    ////////////////////////////////////////////////////////////
    /// @brief Original standard-error stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCerr;
};

////////////////////////////////////////////////////////////
/// @class TestVisualizationPipelineScopedStreamCapture
/// @brief RAII capture of stdout and stderr with restoration on destruction.
////////////////////////////////////////////////////////////
class TestVisualizationPipelineScopedStreamCapture {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Redirects stdout and stderr into this scope's capture buffers.
    ////////////////////////////////////////////////////////////
    TestVisualizationPipelineScopedStreamCapture()
        : oldCout(std::cout.rdbuf(coutSink.rdbuf())), oldCerr(std::cerr.rdbuf(cerrSink.rdbuf())) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the original stdout and stderr stream buffers.
    ////////////////////////////////////////////////////////////
    ~TestVisualizationPipelineScopedStreamCapture() {
      std::cout.rdbuf(oldCout);
      std::cerr.rdbuf(oldCerr);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Concatenates the captured stdout and stderr buffers.
    ///
    /// @return Stdout text followed by stderr text; chronological order across streams is lost.
    ////////////////////////////////////////////////////////////
    std::string Output() const {
      return coutSink.str() + cerrSink.str();
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard output.
    ////////////////////////////////////////////////////////////
    std::ostringstream coutSink;

    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard error.
    ////////////////////////////////////////////////////////////
    std::ostringstream cerrSink;

    ////////////////////////////////////////////////////////////
    /// @brief Original standard-output stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCout;

    ////////////////////////////////////////////////////////////
    /// @brief Original standard-error stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCerr;
};

////////////////////////////////////////////////////////////
/// @brief Runs a visualization callback with `std::cout` and `std::cerr` silenced.
///
/// Installs `TestVisualizationPipelineScopedStreamSilencer` for the duration of `visualize`.
///
/// @param visualize Nullary callable that invokes the visualization entry point under test.
////////////////////////////////////////////////////////////
static void TestVisualizationPipelineRunVisualizationQuiet(const std::function<void()>& visualize) {
  TestVisualizationPipelineScopedStreamSilencer silence;
  visualize();
}

////////////////////////////////////////////////////////////
/// @brief Lower physical-metric bound for plotting fixtures.
////////////////////////////////////////////////////////////
constexpr double MIN_CHANNEL_INFIDELITY = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Upper physical-metric bound for plotting fixtures.
////////////////////////////////////////////////////////////
constexpr double MAX_CHANNEL_INFIDELITY = 1e-1;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for results that equal their expected value up to floating-point rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values computed along different but equivalent floating-point paths, such as a
///        physical-metric conversion and its inverse.
////////////////////////////////////////////////////////////
constexpr double EVALUATION_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for collated channel-diagnostic values compared with a direct recomputation from the
///        channel; EVALUATION_TOLERANCE is the absolute floor near zero.
////////////////////////////////////////////////////////////
constexpr double DIAGNOSTIC_RELATIVE_TOLERANCE = 5e-4;

////////////////////////////////////////////////////////////
/// @brief Default number of physical-metric points in plotting tests.
////////////////////////////////////////////////////////////
constexpr int DEFAULT_RESOLUTION = 9;

////////////////////////////////////////////////////////////
/// @brief Number of diagnostic rejection-range grid points.
////////////////////////////////////////////////////////////
constexpr int REJECTION_RANGES_RESOLUTION = 3;

////////////////////////////////////////////////////////////
/// @brief Number of distribution-sweep grid points.
////////////////////////////////////////////////////////////
constexpr int DISTRIBUTION_RESOLUTION = 4;

////////////////////////////////////////////////////////////
/// @brief Image format requested by the plotting fixtures.
////////////////////////////////////////////////////////////
const std::string PLOT_EXTENSION = "png";

////////////////////////////////////////////////////////////
/// @brief Noise identifiers exercised by the default visualization workload.
////////////////////////////////////////////////////////////
const std::vector<std::string> DEFAULT_NOISES = {
    "Unitary(Z)",
    "NonunitaryWithFixedRatios(3|2)",
    "NonunitaryWithFixedRatios(4|3)",
    "AmplitudeDamping"};

////////////////////////////////////////////////////////////
/// @class VisualizationPipelineTest
/// @brief Google Test fixture for full `Visualization()` pipeline runs.
///
/// Setup redirects paths to the test roots and sets informational logging. There is no fixture teardown;
/// individual tests perform any additional cleanup or path redirection they require.
///
/// @note Many tests retain generated artifacts; others remove their own output trees.
////////////////////////////////////////////////////////////
class VisualizationPipelineTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Prepares test environment for visualization runs.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      LOGGING = Logging::INFO;
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @brief Converting between the average and worst-case physical metrics succeeds, in both directions, when every
///        active channel maps the two metrics alike.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalMetricConversionAcceptsEquivalentActiveMappings) {
  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 5};
  Noise noise("Depolarizing[GateLevel(1|1|0.5)]", noiseRange, "ChannelInfidelity(WRST)");
  Encoding encoding("None");
  const CircuitLayout layout = {{{"H", {{0}}}, {"CNOT", {{1}, {2}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MetricConversionCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}, {{2}, 'Z'}}}, "MetricConversionCircuit"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& multipliers = noise.localization().GetEncodedLocalizedMultipliers();
  ASSERT_EQ(schedule.size(), 2u);
  ASSERT_EQ(multipliers.size(), 2u);

  const double convertedValue =
      ConvertChannelPhysicalMetricValue(noise, 1e-3, "ChannelInfidelity(WRST)", "ChannelInfidelity(AVG)");
  const double reverseConvertedValue =
      ConvertChannelPhysicalMetricValue(noise, 1e-3, "ChannelInfidelity(AVG)", "ChannelInfidelity(WRST)");

  EXPECT_TRUE(TestVisualizationPipelineIsIeeeFinite(convertedValue));
  EXPECT_TRUE(TestVisualizationPipelineIsIeeeFinite(reverseConvertedValue));

  std::vector<double> configuredEquivalentValues;
  std::vector<double> reverseConfiguredEquivalentValues;
  configuredEquivalentValues.reserve(schedule.size());
  reverseConfiguredEquivalentValues.reserve(schedule.size());
  for (std::size_t index = 0; index < schedule.size(); ++index) {
    const auto& [location, channelIndex] = schedule[index];
    const std::size_t numQubits =
        ((location.qubits.size() == 2 && TWO_QUBIT_OPERATIONS.contains(location.operationType)) ? 2 : 1);
    const double multiplier = multipliers[index];
    const auto krausOperators = noise.GetChannel(channelIndex)().GetKrausOperators(multiplier * 1e-3, numQubits);
    configuredEquivalentValues.push_back(CalculateAverageChannelInfidelity(krausOperators) / multiplier);
    reverseConfiguredEquivalentValues.push_back(
        noise.GetChannel(channelIndex)().ResolveChannelInfidelity(
            multiplier * 1e-3, numQubits, "ChannelInfidelity(AVG)") /
        multiplier);
  }

  EXPECT_NEAR(configuredEquivalentValues[0], configuredEquivalentValues[1], EVALUATION_TOLERANCE);
  EXPECT_NEAR(convertedValue, configuredEquivalentValues[0], EVALUATION_TOLERANCE);
  EXPECT_NEAR(reverseConfiguredEquivalentValues[0], reverseConfiguredEquivalentValues[1], EVALUATION_TOLERANCE);
  EXPECT_NEAR(reverseConvertedValue, reverseConfiguredEquivalentValues[0], EVALUATION_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Converting between the physical metrics gives NaN values, in both directions, when active
///        channels map the two metrics differently.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalMetricConversionRejectsDifferentActiveMappings) {
  const std::string noiseFilename = "test_visualization_metric_conversion_mismatch.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "H",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "X",
      "channel": "AmplitudeDamping",
      "channelInfidelity": 1.0
    }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 5};
  Noise noise(noiseFilename, noiseRange, "ChannelInfidelity(WRST)");
  Encoding encoding("None");
  const CircuitLayout layout = {{{"H", {{0}}}, {"X", {{1}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MetricConversionCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "MetricConversionCircuit"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(schedule.size(), 2u);
  EXPECT_NE(schedule[0].second, schedule[1].second);

  const double convertedValue =
      ConvertChannelPhysicalMetricValue(noise, 1e-3, "ChannelInfidelity(WRST)", "ChannelInfidelity(AVG)");
  const double reverseConvertedValue =
      ConvertChannelPhysicalMetricValue(noise, 1e-3, "ChannelInfidelity(AVG)", "ChannelInfidelity(WRST)");

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);

  EXPECT_TRUE(TestVisualizationPipelineIsIeeeNan(convertedValue));
  EXPECT_TRUE(TestVisualizationPipelineIsIeeeNan(reverseConvertedValue));
}

////////////////////////////////////////////////////////////
/// @brief A configured channel that no gate uses does not affect the physical-metric conversion.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalMetricConversionIgnoresUnusedConfiguredChannels) {
  const std::string noiseFilename = "test_visualization_metric_conversion_unused_channel.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "H",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "X",
      "channel": "AmplitudeDamping",
      "channelInfidelity": 1.0
    }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 5};
  Noise noise(noiseFilename, noiseRange, "ChannelInfidelity(WRST)");
  Encoding encoding("None");
  const CircuitLayout layout = {{{"H", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MetricConversionCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "MetricConversionCircuit"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(schedule.size(), 1u);

  const double convertedValue =
      ConvertChannelPhysicalMetricValue(noise, 1e-3, "ChannelInfidelity(WRST)", "ChannelInfidelity(AVG)");
  const double expectedValue =
      CalculateAverageChannelInfidelity(noise.GetChannel(schedule.front().second)().GetKrausOperators(1e-3, 1));

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);

  EXPECT_TRUE(TestVisualizationPipelineIsIeeeFinite(convertedValue));
  EXPECT_NEAR(convertedValue, expectedValue, EVALUATION_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Channel-strength and fault-probability progress labels name the average channel infidelity when it is the
///        physical metric.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalDiagnosticProgressLabelsIncludeAverageMetric) {
  std::filesystem::remove_all(
      RESULTS_PATH / "Visualizations" / "ChannelStrength" / SanitizeFilenameToken("ChannelInfidelity(AVG)"));

  std::string output;
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(VisualizeChannelStrength(
        {"Depolarizing"}, 1e-5, 2e-5, 2, "ChannelInfidelity(AVG)", PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE));
    output = capture.Output();
  }

  EXPECT_NE(output.find("Channel Strength | Average Channel Infidelity | Depolarizing"), std::string::npos);
  EXPECT_NE(output.find("Visualization | Channel Strength | Average Channel Infidelity"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Fault-probability progress labels name the worst-case channel infidelity when it is the physical metric.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalDiagnosticProgressLabelsIncludeWorstCaseMetric) {
  std::filesystem::remove_all(
      RESULTS_PATH / "Visualizations" / "FaultProbability" / SanitizeFilenameToken("ChannelInfidelity(WRST)"));

  std::string output;
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(VisualizeFaultProbability(
        {"Depolarizing"}, 1e-5, 2e-5, 2, "ChannelInfidelity(WRST)", PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE));
    output = capture.Output();
  }

  EXPECT_NE(output.find("Fault Probability | Worst-Case Channel Infidelity | Depolarizing"), std::string::npos);
  EXPECT_NE(output.find("Visualization | Fault Probability | Worst-Case Channel Infidelity"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief One-qubit channel strength, fault probability, negativity, proxy negativity, stratified trial weight and
///        distribution data at the average metric match values computed directly from the channel.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, OneQubitChannelDiagnosticsMatchAverageMetric) {
  constexpr double minPhysicalMetric = 1e-3;
  constexpr double maxPhysicalMetric = 2e-3;
  constexpr std::size_t resolution = 2;
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string plotExtension = "svg";
  const std::string noiseScheme = "NonunitaryWithFixedRatios(3|2)[GateLevel(0)]";

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] {
    VisualizeChannelStrength(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeFaultProbability(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeNegativity(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeProxyNegativity(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeStratifiedTrialWeight(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "QuasiDistribution",
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "SamplingDistribution",
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));

  const auto noiseRange = std::make_tuple(minPhysicalMetric, maxPhysicalMetric, resolution);
  Noise noise(noiseScheme, noiseRange, physicalMetric);
  const Channel& channel = noise.GetChannel(0);
  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::filesystem::path relativeSeriesPath =
      std::filesystem::path(noise.GetNoiseIdentifier(true)) / "Channel_0" / channel().GetChannelIdentifier(true) / "1Q";

  const double channelInfidelity = channel().ResolveChannelInfidelity(minPhysicalMetric, 1, physicalMetric);
  const double channelStrength = channel().GetStrength(channelInfidelity, 1);
  const auto quasiDistribution = channel().GetQuasiDistribution(channelInfidelity, 1);
  const auto samplingDistribution = channel().GetSamplingDistribution(channelInfidelity, 1);

  const auto strengthData = ReadData(
      RESULTS_PATH / "CollatedData" / "ChannelStrength" / physicalMetricPath / relativeSeriesPath /
      "ChannelStrength_Data.txt");
  ASSERT_EQ(strengthData.size(), 2u);
  ASSERT_EQ(strengthData[0].size(), resolution);
  EXPECT_NEAR(
      strengthData[0][0],
      channelStrength,
      std::max(EVALUATION_TOLERANCE, std::abs(channelStrength) * DIAGNOSTIC_RELATIVE_TOLERANCE));
  EXPECT_NEAR(strengthData[1][0], minPhysicalMetric, ROUNDING_TOLERANCE);

  double faultProbability = 0.0;
  for (const auto& [operation, probability] : samplingDistribution) {
    if (operation != "I") {
      faultProbability += probability;
    }
  }
  const auto faultProbabilityData = ReadData(
      RESULTS_PATH / "CollatedData" / "FaultProbability" / physicalMetricPath / relativeSeriesPath /
      "FaultProbability_Data.txt");
  ASSERT_EQ(faultProbabilityData.size(), 2u);
  EXPECT_NEAR(faultProbabilityData[0][0], minPhysicalMetric, ROUNDING_TOLERANCE);
  EXPECT_NEAR(
      faultProbabilityData[1][0],
      faultProbability,
      std::max(EVALUATION_TOLERANCE, std::abs(faultProbability) * DIAGNOSTIC_RELATIVE_TOLERANCE));

  double negativity = 0.0;
  for (const auto& [operation, quasiProbability] : quasiDistribution) {
    (void)operation;
    if (quasiProbability < 0.0) {
      negativity += std::abs(quasiProbability);
    }
  }
  const auto negativityData = ReadData(
      RESULTS_PATH / "CollatedData" / "Negativity" / physicalMetricPath / relativeSeriesPath / "Negativity_Data.txt");
  ASSERT_EQ(negativityData.size(), 2u);
  EXPECT_NEAR(negativityData[0][0], minPhysicalMetric, ROUNDING_TOLERANCE);
  EXPECT_NEAR(
      negativityData[1][0],
      negativity,
      std::max(EVALUATION_TOLERANCE, std::abs(negativity) * DIAGNOSTIC_RELATIVE_TOLERANCE));

  const double identityWeight = (quasiDistribution.contains("I") ? quasiDistribution.at("I") : 0.0);
  const double proxyNegativity = negativity / (1.0 - identityWeight);
  const auto proxyNegativityData = ReadData(
      RESULTS_PATH / "CollatedData" / "ProxyNegativity" / physicalMetricPath / relativeSeriesPath /
      "ProxyNegativity_Data.txt");
  ASSERT_EQ(proxyNegativityData.size(), 2u);
  EXPECT_NEAR(proxyNegativityData[0][0], minPhysicalMetric, ROUNDING_TOLERANCE);
  EXPECT_NEAR(
      proxyNegativityData[1][0],
      proxyNegativity,
      std::max(EVALUATION_TOLERANCE, std::abs(proxyNegativity) * DIAGNOSTIC_RELATIVE_TOLERANCE));

  const double referenceChannelInfidelity = channel().ResolveChannelInfidelity(1e-5, 1, physicalMetric);
  const auto referenceDistribution = channel().GetQuasiDistribution(referenceChannelInfidelity, 1);
  double referenceNegativity = 0.0;
  for (const auto& [operation, quasiProbability] : referenceDistribution) {
    (void)operation;
    if (quasiProbability < 0.0) {
      referenceNegativity += std::abs(quasiProbability);
    }
  }
  const double referenceIdentityWeight = (referenceDistribution.contains("I") ? referenceDistribution.at("I") : 0.0);
  const double trialWeightBase = 1.0 + 2.0 * referenceNegativity / (1.0 - referenceIdentityWeight);
  const auto stratifiedWeightData = ReadData(
      RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" / physicalMetricPath / relativeSeriesPath /
      "StratifiedTrialWeight_Data.txt");
  ASSERT_EQ(stratifiedWeightData.size(), 2u);
  ASSERT_GE(stratifiedWeightData[0].size(), 2u);
  EXPECT_NEAR(stratifiedWeightData[0][1], 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(
      stratifiedWeightData[1][1],
      trialWeightBase,
      std::max(EVALUATION_TOLERANCE, std::abs(trialWeightBase) * DIAGNOSTIC_RELATIVE_TOLERANCE));

  const auto noiseParameters = GenerateRange(minPhysicalMetric, maxPhysicalMetric, resolution);
  const auto CompareDistributionData = [&](const std::string& distributionType, bool sampling) {
    std::vector<std::unordered_map<std::string, double>> distributions;
    std::set<std::string> operationLabels;
    for (const double noiseParameter : noiseParameters) {
      const double resolvedInfidelity = channel().ResolveChannelInfidelity(noiseParameter, 1, physicalMetric);
      const auto distribution =
          (sampling ? channel().GetSamplingDistribution(resolvedInfidelity, 1)
                    : channel().GetQuasiDistribution(resolvedInfidelity, 1));
      for (const auto& [operation, weight] : distribution) {
        (void)weight;
        operationLabels.insert(operation);
      }
      distributions.push_back(distribution);
    }

    const auto data = ReadData(
        RESULTS_PATH / "CollatedData" / distributionType / physicalMetricPath / relativeSeriesPath /
        (ToScientificString(minPhysicalMetric) + "_Data.txt"));
    ASSERT_EQ(data.size(), 2u);
    ASSERT_EQ(data[1].size(), operationLabels.size());

    std::size_t operationIndex = 0;
    for (const std::string& operation : operationLabels) {
      const double expectedWeight = (distributions[0].contains(operation) ? distributions[0].at(operation) : 0.0);
      EXPECT_NEAR(
          data[1][operationIndex],
          expectedWeight,
          std::max(EVALUATION_TOLERANCE, std::abs(expectedWeight) * DIAGNOSTIC_RELATIVE_TOLERANCE));
      ++operationIndex;
    }
  };

  CompareDistributionData("QuasiDistribution", false);
  CompareDistributionData("SamplingDistribution", true);
}

////////////////////////////////////////////////////////////
/// @brief Channel diagnostics write data for every channel of a multi-channel noise and for each arity of a
///        two-qubit noise, under paths that name the channel and arity.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelDiagnosticsUseFullNoiseRegistryAndAritySpecificPaths) {
  const std::string noiseFilename = "test_visualization_multi_channel.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "H",
      "channel": "NonunitaryWithFixedRatios(3|2)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "I",
      "channel": "NonunitaryWithFixedRatios(4|3)",
      "channelInfidelity": 1.0
    }
  ]
})json");

  constexpr double minPhysicalMetric = 1e-3;
  constexpr double maxPhysicalMetric = 2e-3;
  constexpr std::size_t resolution = 2;
  const std::string physicalMetric = "ChannelInfidelity(WRST)";
  const std::string plotExtension = "svg";
  const std::vector<std::string> noiseSchemes = {noiseFilename, "NonunitaryWithFixedRatios(3|2)[GateLevel(1)]"};

  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  for (const std::string diagnostic :
       {"ChannelStrength",
        "FaultProbability",
        "Negativity",
        "ProxyNegativity",
        "StratifiedTrialWeight",
        "QuasiDistribution",
        "SamplingDistribution"}) {
    std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / diagnostic / physicalMetricPath);
    std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / diagnostic / physicalMetricPath);
  }

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] {
    VisualizeChannelStrength(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeFaultProbability(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeNegativity(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeProxyNegativity(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeStratifiedTrialWeight(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "QuasiDistribution",
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "SamplingDistribution",
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));

  const auto noiseRange = std::make_tuple(minPhysicalMetric, maxPhysicalMetric, resolution);
  Noise multiChannelNoise(noiseFilename, noiseRange, physicalMetric);
  ASSERT_EQ(multiChannelNoise.GetChannelCount(), 2u);
  for (std::size_t channelIndex = 0; channelIndex < multiChannelNoise.GetChannelCount(); ++channelIndex) {
    const Channel& channel = multiChannelNoise.GetChannel(channelIndex);
    const std::filesystem::path relativeSeriesPath =
        std::filesystem::path(multiChannelNoise.GetNoiseCacheIdentifier(true)) /
        ("Channel_" + std::to_string(channelIndex)) / channel().GetChannelIdentifier(true) / "1Q";

    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "ChannelStrength" / physicalMetricPath / relativeSeriesPath /
            "ChannelStrength_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "FaultProbability" / physicalMetricPath / relativeSeriesPath /
            "FaultProbability_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "Negativity" / physicalMetricPath / relativeSeriesPath /
            "Negativity_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "ProxyNegativity" / physicalMetricPath / relativeSeriesPath /
            "ProxyNegativity_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" / physicalMetricPath / relativeSeriesPath /
            "StratifiedTrialWeight_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "QuasiDistribution" / physicalMetricPath / relativeSeriesPath /
            "3D_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "SamplingDistribution" / physicalMetricPath / relativeSeriesPath /
            "3D_Data.txt"));
  }

  Noise twoQubitNoise("NonunitaryWithFixedRatios(3|2)[GateLevel(1)]", noiseRange, physicalMetric);
  ASSERT_TRUE(twoQubitNoise.UseTwoQubitChannels());
  const Channel& twoQubitChannel = twoQubitNoise.GetChannel(0);
  for (const std::size_t arity : {1u, 2u}) {
    const std::filesystem::path relativeSeriesPath =
        std::filesystem::path(twoQubitNoise.GetNoiseCacheIdentifier(true)) / "Channel_0" /
        twoQubitChannel().GetChannelIdentifier(true) / (std::to_string(arity) + "Q");

    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "ChannelStrength" / physicalMetricPath / relativeSeriesPath /
            "ChannelStrength_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "FaultProbability" / physicalMetricPath / relativeSeriesPath /
            "FaultProbability_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "Negativity" / physicalMetricPath / relativeSeriesPath /
            "Negativity_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "ProxyNegativity" / physicalMetricPath / relativeSeriesPath /
            "ProxyNegativity_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" / physicalMetricPath / relativeSeriesPath /
            "StratifiedTrialWeight_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "QuasiDistribution" / physicalMetricPath / relativeSeriesPath /
            "3D_Data.txt"));
    EXPECT_TRUE(
        std::filesystem::exists(
            RESULTS_PATH / "CollatedData" / "SamplingDistribution" / physicalMetricPath / relativeSeriesPath /
            "3D_Data.txt"));
  }

  for (const std::string diagnostic :
       {"ChannelStrength", "FaultProbability", "Negativity", "ProxyNegativity", "StratifiedTrialWeight"}) {
    const auto plots = TestVisualizationPipelineFilesWithExtensionUnder(
        RESULTS_PATH / "Visualizations" / diagnostic / physicalMetricPath, ".svg");
    std::string combinedPlot;
    for (const auto& plot : plots) {
      if (plot.filename().string().find("Combined_") == 0) {
        combinedPlot += TestVisualizationPipelineReadTextFile(plot);
      }
    }
    EXPECT_NE(combinedPlot.find(twoQubitChannel().GetChannelIdentifier()), std::string::npos);
    EXPECT_NE(combinedPlot.find("1Q"), std::string::npos);
    EXPECT_NE(combinedPlot.find("2Q"), std::string::npos);
  }

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

////////////////////////////////////////////////////////////
/// @brief A distribution sweep writes every operation of the union at each point, and an approximate decomposition
///        writes under its own cache identifier.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, DistributionSweepWritesCompleteOperationUnionAtEveryPoint) {
  constexpr double minPhysicalMetric = 1e-9;
  constexpr double maxPhysicalMetric = 1e-2;
  constexpr std::size_t resolution = 3;
  const std::string physicalMetric = "ChannelInfidelity(WRST)";
  const std::string noiseScheme = "Unitary(Z)";
  const auto noiseRange = std::make_tuple(minPhysicalMetric, maxPhysicalMetric, resolution);

  Noise noise(noiseScheme, noiseRange, physicalMetric);
  const Channel& channel = noise.GetChannel(0);
  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::filesystem::path relativeSeriesPath =
      std::filesystem::path(noise.GetNoiseIdentifier(true)) / "Channel_0" / channel().GetChannelIdentifier(true) / "1Q";
  const std::filesystem::path dataRoot =
      RESULTS_PATH / "CollatedData" / "QuasiDistribution" / physicalMetricPath / relativeSeriesPath;
  std::filesystem::remove_all(dataRoot);

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] {
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        "svg",
        "QuasiDistribution",
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));

  std::set<std::string> operationUnion;
  const auto noiseParameters = GenerateRange(minPhysicalMetric, maxPhysicalMetric, resolution);
  for (const double noiseParameter : noiseParameters) {
    const double channelInfidelity = channel().ResolveChannelInfidelity(noiseParameter, 1, physicalMetric);
    const auto distribution = channel().GetQuasiDistribution(channelInfidelity, 1);
    for (const auto& [operation, weight] : distribution) {
      (void)weight;
      operationUnion.insert(operation);
    }
  }

  ASSERT_FALSE(operationUnion.empty());
  const auto combinedData = ReadData(dataRoot / "3D_Data.txt");
  ASSERT_EQ(combinedData.size(), 3u);
  EXPECT_EQ(combinedData[0].size(), operationUnion.size() * resolution);

  for (const double noiseParameter : noiseParameters) {
    const auto sliceData = ReadData(dataRoot / (ToScientificString(noiseParameter) + "_Data.txt"));
    ASSERT_EQ(sliceData.size(), 2u);
    EXPECT_EQ(sliceData[0].size(), operationUnion.size());
  }

  constexpr double approximationTolerance = 0.05;
  Noise approximateNoise(noiseScheme, noiseRange, physicalMetric, NoisePlacement::AFTER, approximationTolerance);
  EXPECT_EQ(approximateNoise.GetNoiseIdentifier(), noise.GetNoiseIdentifier());
  EXPECT_NE(approximateNoise.GetNoiseCacheIdentifier(), noise.GetNoiseCacheIdentifier());
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] {
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        "svg",
        "QuasiDistribution",
        false,
        approximationTolerance,
        TEST_PLOT_DARK_MODE);
  }));
  const std::filesystem::path approximateDataRoot = RESULTS_PATH / "CollatedData" / "QuasiDistribution" /
      physicalMetricPath / approximateNoise.GetNoiseCacheIdentifier(true) / "Channel_0" /
      channel().GetChannelIdentifier(true) / "1Q";
  EXPECT_TRUE(std::filesystem::exists(approximateDataRoot / "3D_Data.txt"));
}

////////////////////////////////////////////////////////////
/// @brief The `ChannelStrength` sweep of the default noises renders at least one PNG of channel strength against
///        infidelity under `Visualizations/ChannelStrength/`.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelStrengthRealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  std::filesystem::remove_all(resultsRoot / "Visualizations" / "ChannelStrength");
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([] {
    VisualizeChannelStrength(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(TestVisualizationPipelineCountPngUnder(resultsRoot / "Visualizations" / "ChannelStrength"), 1u);
}

////////////////////////////////////////////////////////////
/// @brief Strength plots of a scaled composition record the requested reference and the composite infidelity the
///        channel achieves, for both physical metrics.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ScaledCompositionStrengthUsesAchievedInfidelity) {
  const std::string scheme = "ScaledComposition(1|Depolarizing|2|Depolarizing)[GateLevel]";
  constexpr double referenceTolerance = 1e-9;
  constexpr double achievedTolerance = 1e-8;
  for (const std::string metric : {"ChannelInfidelity(WRST)", "ChannelInfidelity(AVG)"}) {
    ASSERT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet(
        [&] { VisualizeChannelStrength({scheme}, 0.001, 0.002, 2, metric, "svg", 0.0, TEST_PLOT_DARK_MODE); }));
    Noise noise(scheme, {0.001, 0.002, 2}, metric);
    const auto& channel = noise.GetChannel(0)();
    const auto data = ReadData(
        RESULTS_PATH / "CollatedData" / "ChannelStrength" / SanitizeFilenameToken(metric) /
        noise.GetNoiseCacheIdentifier(true) / "Channel_0" / channel.GetChannelIdentifier(true) / "1Q" /
        "ChannelStrength_Data.txt");
    ASSERT_EQ(data.size(), 2U);
    ASSERT_EQ(data[0].size(), 2U);
    for (std::size_t i = 0; i < 2; ++i) {
      const double reference = 0.001 * (i + 1);
      const auto kraus = channel.GenerateKrausOperators(reference, 1);
      const double achieved =
          ((metric == "ChannelInfidelity(AVG)") ? CalculateAverageChannelInfidelity(kraus)
                                                : CalculateChannelInfidelity(kraus));
      EXPECT_NEAR(data[0][i], reference, referenceTolerance);
      EXPECT_NEAR(data[1][i], achieved, achievedTolerance);
      EXPECT_GT(data[1][i], reference * 2.9);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The `FaultProbability` sweep of the default noises renders at least one PNG of the sampled non-identity
///        probability against channel infidelity under `Visualizations/FaultProbability/`.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, FaultProbabilityRealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  std::filesystem::remove_all(resultsRoot / "Visualizations" / "FaultProbability");
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([] {
    VisualizeFaultProbability(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(TestVisualizationPipelineCountPngUnder(resultsRoot / "Visualizations" / "FaultProbability"), 1u);
}

////////////////////////////////////////////////////////////
/// @brief The `Negativity` sweep of the default noises, which include nonunitary channels, renders at least one PNG of
///        quasi-distribution negativity under `Visualizations/Negativity/`.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, NegativityNonunitaryChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  std::filesystem::remove_all(resultsRoot / "Visualizations" / "Negativity");
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] {
    VisualizeNegativity(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(TestVisualizationPipelineCountPngUnder(resultsRoot / "Visualizations" / "Negativity"), 1u);
}

////////////////////////////////////////////////////////////
/// @brief The `ProxyNegativity` sweep of the default noises, which include nonunitary channels, renders at least one
///        PNG of normalized negativity against channel infidelity under `Visualizations/ProxyNegativity/`.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ProxyNegativityNonunitaryChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  std::filesystem::remove_all(resultsRoot / "Visualizations" / "ProxyNegativity");
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] {
    VisualizeProxyNegativity(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(TestVisualizationPipelineCountPngUnder(resultsRoot / "Visualizations" / "ProxyNegativity"), 1u);
}

////////////////////////////////////////////////////////////
/// @brief The `StratifiedTrialWeight` sweep of the default noises renders at least one PNG of trial weight against
///        fault count under `Visualizations/StratifiedTrialWeight/`.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, StratifiedTrialWeightRealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  std::filesystem::remove_all(resultsRoot / "Visualizations" / "StratifiedTrialWeight");
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([] {
    VisualizeStratifiedTrialWeight(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(TestVisualizationPipelineCountPngUnder(resultsRoot / "Visualizations" / "StratifiedTrialWeight"), 1u);
}

////////////////////////////////////////////////////////////
/// @brief A channel-infidelity sweep of a composite circuit plots the composite and its components, and the combined
///        plot leaves out components that only the composite produced.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityCompositeCreatesComponentPlotsWithoutCombinedSideEffects) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimChannelInfidelityCompositeViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string compositeCircuit = "Memory(AVG)";
  const std::string explicitComponentCircuit = "Memory(+X)";
  std::vector<std::filesystem::path> fixtureFolders = {
      TestVisualizationPipelineWriteChannelInfidelityFitData(compositeCircuit, 0.10),
      TestVisualizationPipelineWriteChannelInfidelityFitData(explicitComponentCircuit, 0.20)};
  for (const auto& componentCircuit : Circuit::GetComponentCircuitConfigurations(compositeCircuit)) {
    fixtureFolders.push_back(TestVisualizationPipelineWriteChannelInfidelityFitData(
        componentCircuit, (componentCircuit == explicitComponentCircuit) ? 0.20 : 0.80));
  }

  const std::filesystem::path configPath = testRoot / "channel_infidelity.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = " << compositeCircuit << ", " << explicitComponentCircuit << "\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 2\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", fixtureFolders);

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] { Visualization(cfg); }));

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC);
  const auto combinedFiles = TestVisualizationPipelineFilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(combinedFiles.begin(), combinedFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);

  const auto compositePlotDir =
      channelVizRoot /
      Experiment::GetExperimentPath(
          compositeCircuit, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "NATIVE");
  EXPECT_GE(TestVisualizationPipelineFilesWithExtensionUnder(compositePlotDir, ".svg").size(), 1u);
  for (const auto& componentCircuit : Circuit::GetComponentCircuitConfigurations(compositeCircuit)) {
    const auto componentPlotDir =
        channelVizRoot /
        Experiment::GetExperimentPath(
            componentCircuit, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "NATIVE");
    EXPECT_GE(TestVisualizationPipelineFilesWithExtensionUnder(componentPlotDir, ".svg").size(), 1u)
        << "missing component plot for " << componentCircuit;
  }

  const std::string combinedSvg = TestVisualizationPipelineReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find(compositeCircuit), std::string::npos);
  EXPECT_NE(combinedSvg.find(explicitComponentCircuit), std::string::npos);
  for (const std::string sideEffectOnlyComponent :
       {"Memory(-X)", "Memory(+Y)", "Memory(-Y)", "Memory(+Z)", "Memory(-Z)"}) {
    EXPECT_EQ(combinedSvg.find(sideEffectOnlyComponent), std::string::npos)
        << "side-effect component should not appear in combined plot legend";
  }
}

////////////////////////////////////////////////////////////
/// @brief An average-metric channel-infidelity plot shows every configured estimator and spans the configured physical
///        view bounds.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityAveragePlotUsesConfiguredPhysicalViewBounds) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimChannelInfidelityAverageViewBoundsViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+X)";
  TestVisualizationPipelineRemoveChannelInfidelityFitData(circuitConfig);
  const auto fixtureFolder = TestVisualizationPipelineWriteChannelInfidelityFitData(circuitConfig, 0.10);
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "NATIVE");
  WriteData(
      RESULTS_PATH / "CollatedData" / experimentPath / "RIS_Fit_Data.txt",
      {{1e-3, 1e-2}, {0.11, 0.12}, {1e-4, 1e-4}, {0.10, 0.11}, {0.12, 0.13}});

  const std::filesystem::path configPath = testRoot / "channel_infidelity_avg_view.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = " << circuitConfig << "\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 2\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MinPhysicalView = 1e-5\n"
        << "MaxPhysicalView = 1e-3\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = true\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = ChannelInfidelity(AVG)\n"
        << "Estimator = NIS, RIS\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", {fixtureFolder});

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] { Visualization(cfg); }));

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken("ChannelInfidelity(AVG)");
  const auto svgFiles = TestVisualizationPipelineFilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(svgFiles.begin(), svgFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);
  const std::string combinedSvg = TestVisualizationPipelineReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find("Estimator: NIS"), std::string::npos);
  EXPECT_NE(combinedSvg.find("Estimator: RIS"), std::string::npos);

  const std::string svg = TestVisualizationPipelineReadTextFile(combinedPlots.front());
  EXPECT_NE(svg.find("1.0e-05"), std::string::npos);
  EXPECT_NE(svg.find("1.0e-03"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief A channel-infidelity plot of one simulator names that simulator in its subtitle.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelitySingleSimulatorSubtitleIncludesSimulator) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimChannelInfidelitySingleSimulatorViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+Z)";
  TestVisualizationPipelineRemoveChannelInfidelityFitData(circuitConfig, "StabilizerState", NoisePlacement::BEFORE);
  const auto fixtureFolder = TestVisualizationPipelineWriteChannelInfidelityFitData(
      circuitConfig, 0.10, "StabilizerState", NoisePlacement::BEFORE);

  const std::filesystem::path configPath = testRoot / "channel_infidelity_single_simulator.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = " << circuitConfig << "\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "NoisePlacement = Before\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 2\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", {fixtureFolder});

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] { Visualization(cfg); }));

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC);
  const auto svgFiles = TestVisualizationPipelineFilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(svgFiles.begin(), svgFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);
  const std::string combinedSvg = TestVisualizationPipelineReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find("Simulator: StabilizerState"), std::string::npos);
  EXPECT_NE(combinedSvg.find("Noise Placement: Before"), std::string::npos);
  EXPECT_NE(combinedPlots.front().string().find("NoisePlacement/Before"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Markers preserve source statistics and ignore stale data for unsupported decoders.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityMarkersUseCollatedPointsWithoutChangingData) {
  const auto root = GetTestScratchPath() / "FaultSimEstimatorMarkers";
  std::filesystem::create_directories(root);
  const auto configPath = root / "markers.ini";
  {
    std::ofstream out(configPath);
    out << "[CodeInit]\nCircuitLayouts = Memory(+Z)\nEncodings = None\n"
        << "Noises = Depolarizing\nDecoders = Native\nSimulators = StabilizerState\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\nMaxPhysicalMetric = 1e-2\nResolution = 2\n"
        << "[DataProcessing]\nDarkMode = True\nEstimator = NIS, IS, RIS\n"
        << "ConfidenceLevel = 99\nMinLogicalView = 0\nMaxLogicalView = 1\n"
        << "MinPhysicalView = 1e-3\nMaxPhysicalView = 1e-2\n"
        << "MetricAxisLogScale = False\nSweptAxisLogScale = False\n"
        << "DisplayShadedUncertainty = True\nSweepFactors = ChannelInfidelity\nPlotExtension = svg\n"
        << "Simulate = False\nCollate = False\nVisualize = True\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << '\n'
        << "DataDirectory = " << DATA_PATH.string() << '\n'
        << "LogsDirectory = " << (root / "Logs").string() << '\n'
        << "[General]\nClearData = Visualization\n";
  }
  std::string name = configPath.string();
  const char* argv[] = {"FaultSim", name.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  ApplyTestPathRedirects();
  const auto experiment = Experiment::GetExperimentPath(
      "Memory(+Z)", "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
  const auto input = RESULTS_PATH / "CollatedData" / experiment;
  std::filesystem::create_directories(input);
  const std::vector<std::vector<double>> fit{
      {.001, .005, .01}, {.1, .15, .2}, {.001, .001, .001}, {.09, .14, .19}, {.11, .16, .21}};
  const std::vector<std::vector<double>> observed{{.001, .01}, {.11, .21}, {.001, .001}, {.1, .2}, {.12, .22}};
  std::map<std::filesystem::path, std::string> before;
  for (const std::string estimator : {"NIS", "IS", "RIS"}) {
    WriteData(input / (estimator + "_Fit_Data.txt"), fit);
    WriteData(input / (estimator + "_Collated_Data.txt"), observed);
    for (const auto& suffix : {"_Fit_Data.txt", "_Collated_Data.txt"}) {
      const auto path = input / (estimator + suffix);
      before[path] = TestVisualizationPipelineReadTextFile(path);
    }
  }
  cfg.decoders.push_back("MWPM");
  const auto unsupportedExperiment = Experiment::GetExperimentPath(
      "Memory(+Z)", "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "MWPM");
  const auto unsupportedInput = RESULTS_PATH / "CollatedData" / unsupportedExperiment;
  std::filesystem::create_directories(unsupportedInput);
  WriteData(unsupportedInput / "NIS_Fit_Data.txt", fit);
  WriteData(unsupportedInput / "NIS_Collated_Data.txt", observed);
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", {input, unsupportedInput});
  // Visualization warnings print only in verbose mode.
  LOGGING = Logging::VERBOSE;
  testing::internal::CaptureStderr();
  ASSERT_NO_THROW(Visualization(cfg));
  const std::string warnings = testing::internal::GetCapturedStderr();
  LOGGING = Logging::INFO;
  EXPECT_EQ(warnings.find("Warning:"), std::string::npos) << warnings;
  EXPECT_FALSE(
      std::filesystem::exists(
          RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC) /
          unsupportedExperiment));
  const auto output = RESULTS_PATH / "Visualizations" / "ChannelInfidelity" /
      SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC) / experiment;
  for (const std::string estimator : {"NIS", "IS", "RIS"}) {
    const auto marker = ReadData(output / (estimator + "_MetricMarkers.txt"));
    ASSERT_EQ(marker.size(), 2u);
    EXPECT_EQ(marker[0], observed[0]);
    EXPECT_EQ(marker[1], observed[1]);
  }
  for (const auto& [path, contents] : before) {
    EXPECT_EQ(TestVisualizationPipelineReadTextFile(path), contents);
  }
  std::filesystem::remove_all(root);
}

////////////////////////////////////////////////////////////
/// @brief Single-strength plots render with default equal limits and requested shading.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelitySingletonRendersWithShading) {
  const auto root = GetTestScratchPath() / "FaultSimSingletonPlot";
  std::filesystem::create_directories(root);
  const auto configPath = root / "singleton.ini";
  {
    std::ofstream out(configPath);
    out << "[CodeInit]\nCircuitLayouts = Memory(+Z)\nEncodings = None\n"
        << "Noises = Depolarizing\nDecoders = Native\nSimulators = StabilizerState\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\nMaxPhysicalMetric = 1e-3\nResolution = 1\n"
        << "[DataProcessing]\nConfidenceLevel = 99\nEstimator = NIS\nMinLogicalView = 0\nMaxLogicalView = 1\n"
        << "MetricAxisLogScale = False\nSweptAxisLogScale = True\n"
        << "DisplayShadedUncertainty = True\nSweepFactors = ChannelInfidelity\nPlotExtension = svg\n"
        << "Simulate = False\nCollate = False\nVisualize = True\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << '\n'
        << "DataDirectory = " << DATA_PATH.string() << '\n'
        << "LogsDirectory = " << (root / "Logs").string() << '\n'
        << "[General]\nClearData = Visualization\n";
  }
  std::string name = configPath.string();
  const char* argv[] = {"FaultSim", name.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  ApplyTestPathRedirects();
  const auto experiment = Experiment::GetExperimentPath(
      "Memory(+Z)", "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
  const auto input = RESULTS_PATH / "CollatedData" / experiment;
  std::filesystem::create_directories(input);
  const std::vector<std::vector<double>> point{{.001}, {.4}, {.01}, {.2}, {.6}};
  WriteData(input / "NIS_Fit_Data.txt", point);
  WriteData(input / "NIS_Collated_Data.txt", point);
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", {input});
  for (bool logarithmic : {false, true}) {
    cfg.sweptAxisLogScale = logarithmic;
    ASSERT_NO_THROW(Visualization(cfg));
  }
  EXPECT_EQ(ReadData(input / "NIS_Fit_Data.txt"), point);
  std::filesystem::remove_all(root);
}

////////////////////////////////////////////////////////////
/// @brief In verbose mode, missing backend data is reported once in the skip summary without creating an empty plot
///        directory.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityMissingSimulatorPrintsOneSummaryAndNoEmptyDirectory) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimChannelInfidelityMissingSimulatorViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+Z)";
  TestVisualizationPipelineRemoveChannelInfidelityFitData(circuitConfig, "StateVector");
  TestVisualizationPipelineRemoveChannelInfidelityFitData(circuitConfig, "DensityMatrix");
  const auto fixtureFolder = TestVisualizationPipelineWriteChannelInfidelityFitData(circuitConfig, 0.10, "StateVector");

  const std::filesystem::path configPath = testRoot / "channel_infidelity_missing_simulator.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = " << circuitConfig << "\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StateVector, DensityMatrix\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 2\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = false\n"
        << "Verbose = true\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StateVector", {fixtureFolder});

  std::string output;
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(Visualization(cfg));
    output = capture.Output();
  }

  EXPECT_EQ(output.find("Visualization: skipping missing collated data"), std::string::npos);
  EXPECT_NE(
      output.find(
          "Visualization skipped 1 ChannelInfidelity plot terms (1 missing, 0 malformed, 0 from other collation "
          "settings)."),
      std::string::npos)
      << output;

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC);
  const auto validPlotDir =
      channelVizRoot /
      Experiment::GetExperimentPath(
          circuitConfig, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StateVector", "NATIVE");
  const auto missingPlotDir =
      channelVizRoot /
      Experiment::GetExperimentPath(
          circuitConfig, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "DensityMatrix", "NATIVE");
  EXPECT_TRUE(std::filesystem::exists(validPlotDir));
  EXPECT_FALSE(std::filesystem::exists(missingPlotDir));

  const auto svgFiles = TestVisualizationPipelineFilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(svgFiles.begin(), svgFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);
  const std::string combinedSvg = TestVisualizationPipelineReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find("Simulator: StateVector"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Metric conversion omits an empty term and reports it in one deferred summary in verbose mode, and prints
///        nothing when quiet.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityMetricConversionOmitsEmptyTermAndDefersWarning) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimChannelInfidelityMetricConversionWarningViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::string noiseFilename = "test_visualization_absolute_metric_conversion.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "I",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 0.5
    }
  ]
})json");

  const std::string circuitConfig = "Memory(+X)";
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, "None", noiseFilename, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "NATIVE");
  const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::remove_all(collatedDir);
  std::filesystem::create_directories(collatedDir);
  WriteData(collatedDir / "Fit_Data.txt", {{1e-3, 1e-2}, {0.1, 0.2}, {1e-4, 1e-4}, {0.09, 0.19}, {0.11, 0.21}});
  WriteData(collatedDir / "NIS_Fit_Data.txt", {{1e-3, 1e-2}, {0.1, 0.2}, {1e-4, 1e-4}, {0.09, 0.19}, {0.11, 0.21}});

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken("ChannelInfidelity(AVG)");
  std::filesystem::remove_all(visualizationRoot);

  const auto WriteConfig = [&](bool quiet) {
    const std::filesystem::path configPath = testRoot / (quiet ? "quiet.ini" : "warning.ini");
    std::ofstream cfg(configPath);
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = " << circuitConfig << "\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = " << noiseFilename << "\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 2\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = ChannelInfidelity(AVG)\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = " << (quiet ? "true" : "false") << "\n"
        << "Verbose = " << (quiet ? "false" : "true") << "\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
    return configPath;
  };

  const auto RunConfig = [&](const std::filesystem::path& configPath) {
    std::vector<std::string> args = {"FaultSim", configPath.string()};
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& arg : args) {
      argv.push_back(arg.data());
    }
    Configurator cfg(argv.size(), argv.data());
    ApplyTestPathRedirects();
    TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", {collatedDir});
    Visualization(cfg);
  };

  std::string warningOutput;
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(RunConfig(WriteConfig(false)));
    warningOutput = capture.Output();
  }

  EXPECT_NE(
      warningOutput.find(
          "Visualization skipped 2 ChannelInfidelity data points across 1 plot terms "
          "because active localized AVG/WRST mappings disagreed; 1 plot terms had no "
          "convertible points."),
      std::string::npos)
      << warningOutput;
  EXPECT_EQ(warningOutput.find("ChannelInfidelity plot terms ("), std::string::npos) << warningOutput;
  EXPECT_TRUE(TestVisualizationPipelineFilesWithExtensionUnder(visualizationRoot, ".svg").empty());

  std::string quietOutput;
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(RunConfig(WriteConfig(true)));
    quietOutput = capture.Output();
  }

  EXPECT_EQ(quietOutput.find("active localized AVG/WRST mappings disagreed"), std::string::npos) << quietOutput;

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

////////////////////////////////////////////////////////////
/// @brief Metric conversion preserves rows, plots gaps, and reports the unconvertible point in verbose mode.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityMetricConversionPreservesRowsAndPlotsGaps) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimChannelInfidelityMetricConversionGapViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::string noiseFilename = "test_visualization_pointwise_metric_conversion.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "RX",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "I",
      "channel": "AmplitudeDamping",
      "channelInfidelity": 1.0
    }
  ]
})json");

  const std::string circuitConfig = "Memory(+X)";
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, "None", noiseFilename, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "NATIVE");
  const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::remove_all(collatedDir);
  std::filesystem::create_directories(collatedDir);
  WriteData(collatedDir / "Fit_Data.txt", {{0.0, 1e-3}, {0.1, 0.2}, {1e-4, 1e-4}, {0.09, 0.19}, {0.11, 0.21}});
  WriteData(collatedDir / "NIS_Fit_Data.txt", {{0.0, 1e-3}, {0.1, 0.2}, {1e-4, 1e-4}, {0.09, 0.19}, {0.11, 0.21}});

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken("ChannelInfidelity(AVG)");
  std::filesystem::remove_all(visualizationRoot);

  const std::filesystem::path configPath = testRoot / "pointwise_conversion.ini";
  {
    std::ofstream cfg(configPath);
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = " << circuitConfig << "\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = " << noiseFilename << "\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 2\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = ChannelInfidelity(AVG)\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = false\n"
        << "Verbose = true\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", {collatedDir});

  std::string output;
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(Visualization(cfg));
    output = capture.Output();
  }

  EXPECT_NE(
      output.find(
          "Visualization skipped 1 ChannelInfidelity data points across 1 plot terms "
          "because active localized AVG/WRST mappings disagreed; 0 plot terms had no "
          "convertible points."),
      std::string::npos)
      << output;

  const std::filesystem::path plotDir = visualizationRoot / experimentPath;
  const std::filesystem::path convertedData =
      plotDir / ("NIS_Fit_Data_" + SanitizeFilenameToken("ChannelInfidelity(AVG)") + ".txt");
  ASSERT_TRUE(std::filesystem::exists(convertedData));

  std::ifstream convertedStream(convertedData);
  ASSERT_TRUE(convertedStream.is_open());
  std::vector<std::vector<std::string>> convertedRows;
  std::string convertedLine;
  while (std::getline(convertedStream, convertedLine)) {
    std::istringstream lineStream(convertedLine);
    std::vector<std::string> row;
    std::string token;
    while (lineStream >> token) {
      row.push_back(token);
    }
    convertedRows.push_back(std::move(row));
  }

  ASSERT_EQ(convertedRows.size(), 2u);
  ASSERT_EQ(convertedRows[0].size(), 4u);
  ASSERT_EQ(convertedRows[1].size(), 4u);
  EXPECT_TRUE(TestVisualizationPipelineIsIeeeFinite(std::stod(convertedRows[0][0])));
  EXPECT_TRUE(TestVisualizationPipelineIsIeeeNan(std::stod(convertedRows[1][0])));
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[0][1]), 0.1);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[1][1]), 0.2);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[0][2]), 0.09);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[1][2]), 0.19);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[0][3]), 0.11);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[1][3]), 0.21);
  EXPECT_FALSE(TestVisualizationPipelineFilesWithExtensionUnder(plotDir, ".svg").empty());

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

////////////////////////////////////////////////////////////
/// @brief Circuit-specific rejection-range plots include references and diagnostics.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, RejectionRangesIncludeReferenceDiagnostics) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimRejectionRangeVisualization";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::filesystem::path configPath = testRoot / "rejection_ranges.ini";
  {
    std::ofstream config(configPath);
    ASSERT_TRUE(config.is_open());
    config << "[CodeInit]\n"
           << "CircuitLayouts = Memory(+X)\n"
           << "LogicalMetric = Infidelity\n"
           << "PhysicalMetric = ChannelInfidelity(WRST)\n"
           << "Encodings = None\n"
           << "Noises = Depolarizing[GateLevel(1|1|0.333)]\n"
           << "Decoders = Native\n"
           << "Simulators = StabilizerState\n\n"
           << "[CodeSim]\n"
           << "BatchSize = 10\n"
           << "ConvergenceThreshold = 0.1\n"
           << "MinPhysicalMetric = 1e-4\n"
           << "MaxPhysicalMetric = 1e-2\n"
           << "Resolution = 3\n"
           << "UseRejectionSampling = True\n"
           << "MinimumRejectionAcceptance = 0.85\n\n"
           << "[DataProcessing]\nDarkMode = True\n"
           << "ConfidenceLevel = 95\n"
           << "SweepFactors = RejectionRanges\n"
           << "PlotExtension = png\n"
           << "Simulate = false\n"
           << "Collate = false\n"
           << "Visualize = true\n"
           << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
           << "DataDirectory = " << DATA_PATH.string() << "\n"
           << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
           << "[General]\n"
           << "Quiet = true\n"
           << "Verbose = false\n"
           << "QuickSimulation = true\n"
           << "Parallel = false\n";
  }

  std::vector<std::string> arguments = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(arguments.size());
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "RejectionRanges" / SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC);
  const std::filesystem::path dataRoot =
      RESULTS_PATH / "CollatedData" / "RejectionRanges" / SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC);
  std::filesystem::remove_all(visualizationRoot);
  std::filesystem::remove_all(dataRoot);

  RESET_CACHE = true;
  EXPECT_NO_THROW(
      TestVisualizationPipelineRunVisualizationQuiet([&] { VisualizeRejectionRanges(cfg, DEFAULT_PHYSICAL_METRIC); }));
  RESET_CACHE = false;
  EXPECT_GE(TestVisualizationPipelineCountPngUnder(visualizationRoot), 2u);

  const auto dataFiles = TestVisualizationPipelineFilesWithExtensionUnder(dataRoot, ".txt");
  ASSERT_FALSE(dataFiles.empty());
  std::unordered_map<std::string, std::string> coldData;
  bool foundDiagnosticRow = false;
  for (const auto& dataFile : dataFiles) {
    std::ifstream input(dataFile);
    std::ostringstream contents;
    contents << input.rdbuf();
    coldData[dataFile.string()] = contents.str();
    input.clear();
    input.seekg(0);
    std::string line;
    while (std::getline(input, line)) {
      if (line.empty()) {
        continue;
      }
      std::istringstream row(line);
      std::vector<std::string> columns;
      std::string column;
      while (row >> column) {
        columns.push_back(column);
      }
      if (columns.size() == 10u) {
        foundDiagnosticRow = true;
        break;
      }
    }
  }
  EXPECT_TRUE(foundDiagnosticRow);

  EXPECT_NO_THROW(
      TestVisualizationPipelineRunVisualizationQuiet([&] { VisualizeRejectionRanges(cfg, DEFAULT_PHYSICAL_METRIC); }));
  for (const auto& dataFile : TestVisualizationPipelineFilesWithExtensionUnder(dataRoot, ".txt")) {
    ASSERT_TRUE(coldData.contains(dataFile.string()));
    std::ifstream cachedInput(dataFile);
    std::ostringstream cachedContents;
    cachedContents << cachedInput.rdbuf();
    EXPECT_EQ(cachedContents.str(), coldData.at(dataFile.string()));
  }

  std::filesystem::remove_all(visualizationRoot);
  std::filesystem::remove_all(dataRoot);
  std::filesystem::remove_all(testRoot);
}

////////////////////////////////////////////////////////////
/// @brief The normalized and full `SamplingDistribution` and `QuasiDistribution` sweeps each render at least one PNG in
///        their own folder under `Visualizations/`.
///
/// The sweeps run at resolution 4 to limit the slice count.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, SamplingAndQuasiDistributionsRealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  const std::vector<std::string> outputFolders = {
      "SamplingDistribution", "SamplingDistributionNorm", "QuasiDistribution", "QuasiDistributionNorm"};
  for (const auto& folder : outputFolders) {
    std::filesystem::remove_all(resultsRoot / "Visualizations" / folder);
  }
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] {
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "SamplingDistribution",
        true,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "SamplingDistribution",
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "QuasiDistribution",
        true,
        0.0,
        TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "QuasiDistribution",
        false,
        0.0,
        TEST_PLOT_DARK_MODE);
  }));
  for (const auto& folder : outputFolders) {
    EXPECT_GE(TestVisualizationPipelineCountPngUnder(resultsRoot / "Visualizations" / folder), 1u) << folder;
  }
}

////////////////////////////////////////////////////////////
/// @brief Circuit sweeps keep each estimator's numeric curve and confidence bounds separate.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, CircuitSweepKeepsEstimatorSeriesSeparate) {
  const std::filesystem::path sweepRoot =
      RESULTS_PATH / "Visualizations" / "Circuit(QubitCount)" / "NoisePlacement" / "After";
  std::filesystem::remove_all(sweepRoot);
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimCircuitEstimatorSweepViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::vector<std::string> circuits = {"Random(Uniform|2|2|0|1)", "Random(Uniform|3|2|0|1)"};
  const std::vector<std::pair<std::string, double>> estimators = {{"IS", 0.10}, {"NIS", 0.20}, {"RIS", 0.30}};
  std::vector<std::filesystem::path> fixtureFolders;
  for (const auto& circuit : circuits) {
    const auto experimentPath = Experiment::GetExperimentPath(
        circuit, "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "NATIVE");
    const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
    std::filesystem::create_directories(collatedDir);
    fixtureFolders.push_back(collatedDir);
    for (const auto& [estimator, mean] : estimators) {
      WriteData(collatedDir / (estimator + "_Fit_Data.txt"), {{1e-3}, {mean}, {1e-4}, {mean - 0.01}, {mean + 0.01}});
    }
  }

  const std::filesystem::path configPath = testRoot / "circuit_sweep.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = " << circuits[0] << ", " << circuits[1] << "\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = NATIVE\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-3\n"
        << "Resolution = 1\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = Circuit(QubitCount)\n"
        << "Estimator = IS, NIS, RIS\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", fixtureFolders);

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] { Visualization(cfg); }));

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "Circuit(QubitCount)" / "NoisePlacement" / "After";
  const auto svgFiles = TestVisualizationPipelineFilesWithExtensionUnder(visualizationRoot, ".svg");
  const auto combined = std::find_if(svgFiles.begin(), svgFiles.end(), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_NE(combined, svgFiles.end());
  const std::string svg = TestVisualizationPipelineReadTextFile(*combined);
  EXPECT_NE(svg.find("Estimator: IS"), std::string::npos);
  EXPECT_NE(svg.find("Estimator: NIS"), std::string::npos);
  EXPECT_NE(svg.find("Estimator: RIS"), std::string::npos);
  const auto dataFiles = TestVisualizationPipelineFilesWithExtensionUnder(visualizationRoot, ".txt");
  for (const auto& [estimator, mean] : estimators) {
    const auto dataFile = std::find_if(dataFiles.begin(), dataFiles.end(), [&](const auto& path) {
      return path.filename() == "Composite_Data.txt" && path.parent_path().filename() == estimator;
    });
    ASSERT_NE(dataFile, dataFiles.end()) << estimator;
    const auto data = ReadData(*dataFile);
    ASSERT_EQ(data.size(), 4u);
    for (const auto& column : data) {
      ASSERT_EQ(column.size(), 2u);
    }
    EXPECT_DOUBLE_EQ(data[0][0], 2.0);
    EXPECT_DOUBLE_EQ(data[0][1], 3.0);
    for (std::size_t row = 0; row < 2; ++row) {
      EXPECT_NEAR(data[1][row], mean, ROUNDING_TOLERANCE) << estimator;
      EXPECT_NEAR(data[2][row], mean - 0.01, ROUNDING_TOLERANCE) << estimator;
      EXPECT_NEAR(data[3][row], mean + 0.01, ROUNDING_TOLERANCE) << estimator;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief An encoding sweep plots each surface-code distance as one point of one family curve.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, EncodingSweepPlotsCodeDistance) {
  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "Encoding(Distance)" / "NoisePlacement" / "After";
  std::filesystem::remove_all(visualizationRoot);
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimEncodingDistanceSweepViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::vector<std::pair<std::string, double>> encodings = {
      {"RotatedSurfaceCode(3)", 0.20}, {"RotatedSurfaceCode(5)", 0.10}};
  std::vector<std::filesystem::path> fixtureFolders;
  for (const auto& [encoding, mean] : encodings) {
    const auto experimentPath = Experiment::GetExperimentPath(
        "Memory(+Z)", encoding, "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "MWPM");
    const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
    std::filesystem::create_directories(collatedDir);
    fixtureFolders.push_back(collatedDir);
    WriteData(collatedDir / "NIS_Fit_Data.txt", {{1e-3}, {mean}, {1e-4}, {mean - 0.01}, {mean + 0.01}});
  }

  const std::filesystem::path configPath = testRoot / "encoding_sweep.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = Memory(+Z)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = " << encodings[0].first << ", " << encodings[1].first << "\n"
        << "Noises = Depolarizing\n"
        << "Decoders = MWPM\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-3\n"
        << "Resolution = 1\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = Encoding(Distance)\n"
        << "Estimator = NIS\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", fixtureFolders);

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] { Visualization(cfg); }));

  const auto svgFiles = TestVisualizationPipelineFilesWithExtensionUnder(visualizationRoot, ".svg");
  EXPECT_NE(
      std::find_if(
          svgFiles.begin(),
          svgFiles.end(),
          [](const auto& path) { return path.filename().string().rfind("Combined_Plot_", 0) == 0; }),
      svgFiles.end());
  const auto dataFiles = TestVisualizationPipelineFilesWithExtensionUnder(visualizationRoot, ".txt");
  const auto dataFile = std::find_if(dataFiles.begin(), dataFiles.end(), [](const auto& path) {
    return path.filename() == "Composite_Data.txt" && path.parent_path().filename() == "NIS";
  });
  ASSERT_NE(dataFile, dataFiles.end());
  const auto data = ReadData(*dataFile);
  ASSERT_EQ(data.size(), 4u);
  ASSERT_EQ(data[0].size(), 2u);
  EXPECT_DOUBLE_EQ(data[0][0], 3.0);
  EXPECT_DOUBLE_EQ(data[0][1], 5.0);
  EXPECT_NEAR(data[1][0], 0.20, ROUNDING_TOLERANCE);
  EXPECT_NEAR(data[1][1], 0.10, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief A sweep completes when stored fit files hold NaN rows: the distance whose statistics are NaN at the plotted
///        physical metric is left out, and the distance whose NaN row lies elsewhere keeps its stored point.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, SweepSkipsNaNFitRowsWithoutAborting) {
  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "Encoding(Distance)" / "NoisePlacement" / "After";
  std::filesystem::remove_all(visualizationRoot);
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimNaNFitSweepViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::pair<std::string, std::vector<std::vector<double>>>> encodings = {
      {"RotatedSurfaceCode(3)", {{1e-3}, {nan}, {nan}, {nan}, {nan}}},
      {"RotatedSurfaceCode(5)", {{5e-4, 1e-3}, {nan, 0.10}, {nan, 1e-4}, {nan, 0.09}, {nan, 0.11}}}};
  std::vector<std::filesystem::path> fixtureFolders;
  for (const auto& [encoding, fitData] : encodings) {
    const auto experimentPath = Experiment::GetExperimentPath(
        "Memory(+Z)", encoding, "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "MWPM");
    const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
    std::filesystem::create_directories(collatedDir);
    fixtureFolders.push_back(collatedDir);
    WriteData(collatedDir / "NIS_Fit_Data.txt", fitData);
  }

  const std::filesystem::path configPath = testRoot / "nan_fit_sweep.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = Memory(+Z)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = " << encodings[0].first << ", " << encodings[1].first << "\n"
        << "Noises = Depolarizing\n"
        << "Decoders = MWPM\n"
        << "Simulators = StabilizerState\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-3\n"
        << "Resolution = 1\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = Encoding(Distance)\n"
        << "Estimator = NIS\n"
        << "PlotExtension = svg\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
        << "DataDirectory = " << DATA_PATH.string() << "\n"
        << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", fixtureFolders);

  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] { Visualization(cfg); }));

  const auto dataFiles = TestVisualizationPipelineFilesWithExtensionUnder(visualizationRoot, ".txt");
  const auto dataFile = std::find_if(dataFiles.begin(), dataFiles.end(), [](const auto& path) {
    return path.filename() == "Composite_Data.txt" && path.parent_path().filename() == "NIS";
  });
  ASSERT_NE(dataFile, dataFiles.end());
  const auto data = ReadData(*dataFile);
  ASSERT_EQ(data.size(), 4u);
  ASSERT_EQ(data[0].size(), 1u);
  EXPECT_DOUBLE_EQ(data[0][0], 5.0);
  EXPECT_NEAR(data[1][0], 0.10, ROUNDING_TOLERANCE);
  EXPECT_NEAR(data[2][0], 0.09, ROUNDING_TOLERANCE);
  EXPECT_NEAR(data[3][0], 0.11, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief A fault-count sweep over 1:2 renders its plot, limits the fitted curve to the visible counts plus the upper
///        clipping endpoint, keeps the measured points at the sampled counts, and shows the zero-fault probability bar
///        without adding a zero-fault fidelity point.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, FaultCountSweepOverlayPlotPipeline) {
  const std::filesystem::path testRoot = GetTestScratchPath() / "FaultSimFaultCountVizPipeline";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::filesystem::path configPath = testRoot / "faultcount.ini";
  const std::filesystem::path resultDir = RESULTS_PATH;
  const std::filesystem::path dataDir = DATA_PATH;
  const std::filesystem::path logsDir = testRoot / "Logs";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg << "[CodeInit]\n"
        << "CircuitLayouts = Random(Uniform|3|2|0|1)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = NATIVE\n\n"
        << "[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\n"
        << "MaxPhysicalMetric = 1e-3\n"
        << "Resolution = 1\n\n"
        << "[DataProcessing]\nDarkMode = True\n"
        << "ConfidenceLevel = 99\n"
        << "MinLogicalView = 0.0\n"
        << "MaxLogicalView = 1.0\n"
        << "MetricAxisLogScale = false\n"
        << "SweptAxisLogScale = false\n"
        << "DisplayShadedUncertainty = false\n"
        << "SweepFactors = FaultCount(1:2)\n"
        << "Estimator = NIS, RIS\n"
        << "PlotExtension = png\n"
        << "Simulate = false\n"
        << "Collate = false\n"
        << "Visualize = true\n"
        << "ResultsDirectory = " << resultDir.string() << "\n"
        << "DataDirectory = " << dataDir.string() << "\n"
        << "LogsDirectory = " << logsDir.string() << "\n\n"
        << "[General]\n"
        << "Quiet = true\n"
        << "Verbose = false\n"
        << "QuickSimulation = true\n"
        << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  const auto experimentPath = Experiment::GetExperimentPath(
      "Random(Uniform|3|2|0|1)", "None", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "NATIVE");
  const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath / ToScientificString(1e-3);
  std::filesystem::create_directories(collatedDir);
  WriteData(
      collatedDir / "NIS_Data_Real.txt",
      {{1.0, 2.0, 3.0}, {0.95, 0.90, 0.80}, {0.001, 0.002, 0.003}, {0.93, 0.88, 0.78}, {0.97, 0.92, 0.82}});
  WriteData(
      collatedDir / "NIS_Data_Fit.txt",
      {{1.0, 2.0, 3.0, 4.0},
       {0.95, 0.91, 0.84, 0.79},
       {0.001, 0.002, 0.002, 0.003},
       {0.93, 0.89, 0.82, 0.77},
       {0.97, 0.93, 0.86, 0.81}});
  WriteData(
      collatedDir / "RIS_Data_Real.txt",
      {{1.0, 2.0, 3.0}, {0.96, 0.91, 0.81}, {0.0008, 0.0018, 0.0028}, {0.94, 0.89, 0.79}, {0.98, 0.93, 0.83}});
  WriteData(
      collatedDir / "RIS_Data_Fit.txt",
      {{1.0, 2.0, 3.0, 4.0},
       {0.96, 0.92, 0.85, 0.80},
       {0.0008, 0.0018, 0.0018, 0.0028},
       {0.94, 0.90, 0.83, 0.78},
       {0.98, 0.94, 0.87, 0.82}});

  for (const auto& estimator : cfg.estimators) {
    TestVisualizationPipelineWriteFaultFixture(
        cfg,
        "Random(Uniform|3|2|0|1)",
        "None",
        1e-3,
        estimator,
        ReadData(collatedDir / (estimator + "_Data_Real.txt")),
        ReadData(collatedDir / (estimator + "_Data_Fit.txt")));
  }

  const std::filesystem::path resultsRoot = RESULTS_PATH;
  const std::filesystem::path experimentPlotDir = resultsRoot / "Visualizations" / "FaultCount" / experimentPath;
  std::filesystem::remove_all(experimentPlotDir);
  EXPECT_NO_THROW(TestVisualizationPipelineRunVisualizationQuiet([&] { Visualization(cfg); }));
  EXPECT_GE(TestVisualizationPipelineCountPngUnder(experimentPlotDir), 1u);

  const std::filesystem::path faultCountPlotDir = experimentPlotDir / ToScientificString(1e-3);
  const std::string safeCircuit = SanitizeFilenameToken("Random(Uniform|3|2|0|1)");
  const std::filesystem::path fitExpectationFile = faultCountPlotDir / (safeCircuit + "_NIS_Fit.txt");
  const std::filesystem::path exactExpectationFile = faultCountPlotDir / (safeCircuit + "_NIS_Exact.txt");
  const std::filesystem::path risFitExpectationFile = faultCountPlotDir / (safeCircuit + "_RIS_Fit.txt");
  const std::filesystem::path probabilityPlotDataFile =
      faultCountPlotDir / (safeCircuit + "_FaultProbability_PlotData.txt");

  ASSERT_TRUE(std::filesystem::exists(fitExpectationFile));
  const auto fitExpectationData = ReadData(fitExpectationFile);
  ASSERT_EQ(fitExpectationData.size(), 5u);
  EXPECT_DOUBLE_EQ(fitExpectationData[2][0], 0.001);
  // Restrict the fixture to visible bins plus the immediate upper clipping endpoint.
  ASSERT_EQ(fitExpectationData[0].size(), 3u);
  EXPECT_DOUBLE_EQ(fitExpectationData[0][0], 1.0);
  EXPECT_DOUBLE_EQ(fitExpectationData[0][1], 2.0);
  EXPECT_DOUBLE_EQ(fitExpectationData[0][2], 3.0);
  EXPECT_EQ(ReadData(collatedDir / "NIS_Data_Fit.txt")[0].size(), 4u);

  ASSERT_TRUE(std::filesystem::exists(exactExpectationFile));
  ASSERT_TRUE(std::filesystem::exists(risFitExpectationFile));
  const auto exactExpectationData = ReadData(exactExpectationFile);
  ASSERT_EQ(exactExpectationData.size(), 6u);  // Rows include accepted counts.
  ASSERT_EQ(exactExpectationData[0].size(), 2u);
  EXPECT_DOUBLE_EQ(exactExpectationData[0][0], 1.0);
  EXPECT_DOUBLE_EQ(exactExpectationData[0][1], 2.0);

  ASSERT_TRUE(std::filesystem::exists(probabilityPlotDataFile));
  const auto probabilityPlotData = ReadData(probabilityPlotDataFile);
  ASSERT_GE(probabilityPlotData.size(), 2u);
  // The requested 1:2 interval must also display the probable, unsampled zero-fault bar.
  ASSERT_EQ(probabilityPlotData[0].size(), 3u);
  EXPECT_DOUBLE_EQ(probabilityPlotData[0][0], 0.0);
  EXPECT_DOUBLE_EQ(probabilityPlotData[0][1], 1.0);
  EXPECT_DOUBLE_EQ(probabilityPlotData[0][2], 2.0);
  EXPECT_GT(probabilityPlotData[1][0], 0.9);
  // No synthetic zero-fault fidelity point was introduced.
  EXPECT_DOUBLE_EQ(exactExpectationData[0].front(), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Missing incompatible aggregates preserve every concrete plot and remove stale aggregate figures.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, FaultCountSweepCliNRPreservesLeavesWithoutInvalidAggregate) {
  const auto testRoot = GetTestScratchPath() / "FaultSimCliNRFaultCountVizPipeline";
  std::filesystem::create_directories(testRoot);
  const auto configPath = testRoot / "faultcount_clinr.ini";
  {
    std::ofstream out(configPath);
    out << "[CodeInit]\nCircuitLayouts = Random(Brickwork|2:3|5|92173:92174)\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = CliNR(2|1:2)\nNoises = Depolarizing\nDecoders = NATIVE\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\nMaxPhysicalMetric = 1e-3\nResolution = 1\n"
        << "[DataProcessing]\nConfidenceLevel = 99\nMinLogicalView = 0\nMaxLogicalView = 1\n"
        << "SweepFactors = FaultCount(0:2)\nEstimator = NIS\nPlotExtension = png\n"
        << "Simulate = False\nCollate = False\nVisualize = True\n"
        << "[General]\nQuickSimulation = True\nParallel = False\nQuiet = True\n";
  }
  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  const auto components = Circuit::GetComponentCircuitConfigurations(cfg.circuitConfigs.front());
  ASSERT_GT(components.size(), 1U);
  std::vector<std::filesystem::path> expected;
  for (const auto& component : components) {
    const auto encodings = Encoding::GetComponentEncodingSchemes(cfg.encodings.front(), component, {1e-3, 1e-3, 1});
    for (const auto& encoding : encodings) {
      const std::vector<std::vector<double>> series = {{1, 2}, {.8, .6}, {.0001, .0001}, {.78, .58}, {.82, .62}};
      TestVisualizationPipelineWriteFaultFixture(
          cfg, component, encoding, 1e-3, "NIS", series, series, {{0, 1, 2}, {.7, .2, .1}});
      const auto path = Experiment::GetExperimentPath(
          component,
          encoding,
          "Depolarizing",
          cfg.physicalMetric,
          "StabilizerState",
          "NATIVE",
          cfg.noisePlacement,
          cfg.decompositionApproximationTolerance);
      expected.push_back(
          RESULTS_PATH / "Visualizations" / "FaultCount" / path / ToScientificString(1e-3) /
          (SanitizeFilenameToken(component) + "_FaultCountExpectation.png"));
    }
  }
  const auto parentPath = Experiment::GetExperimentPath(
      cfg.circuitConfigs.front(),
      cfg.encodings.front(),
      "Depolarizing",
      cfg.physicalMetric,
      "StabilizerState",
      "NATIVE",
      cfg.noisePlacement,
      cfg.decompositionApproximationTolerance);
  const auto parentInput = RESULTS_PATH / "CollatedData" / parentPath / ToScientificString(1e-3) / "NIS_FaultCount.bin";
  std::filesystem::remove(parentInput);
  const auto stale = RESULTS_PATH / "Visualizations" / "FaultCount" / parentPath / ToScientificString(1e-3) /
      "Combined_FaultCountExpectation.png";
  std::filesystem::create_directories(stale.parent_path());
  {
    std::ofstream out(stale);
    out << "obsolete aggregate";
  }
  cfg.decoders.push_back("MWPM");
  ASSERT_NO_THROW(Visualization(cfg));
  EXPECT_FALSE(std::filesystem::exists(stale));
  for (const auto& image : expected) {
    EXPECT_TRUE(std::filesystem::exists(image)) << image;
    EXPECT_GT(std::filesystem::file_size(image), 100U);
  }
}

////////////////////////////////////////////////////////////
/// @brief Composite and component fault-count plots use their collated fault-count probabilities at every strength
///        and render in one batch; strengths that share a rounded directory render in separate batches.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, FaultCountCompositeAndComponentPlotsUseCollatedProbabilities) {
  const auto testRoot = GetTestScratchPath() / "FaultSimCompositeProbabilityReuse";
  std::filesystem::create_directories(testRoot);
  const auto configPath = testRoot / "composite.ini";
  {
    std::ofstream out(configPath);
    out << "[CodeInit]\nCircuitLayouts = Memory(AVG)\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\nNoises = Depolarizing\nDecoders = NATIVE\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\nMaxPhysicalMetric = 1e-2\nResolution = 3\n"
        << "[DataProcessing]\nConfidenceLevel = 99\nMinLogicalView = 0\nMaxLogicalView = 1\n"
        << "MetricAxisLogScale = False\nSweptAxisLogScale = False\nDisplayShadedUncertainty = False\n"
        << "SweepFactors = FaultCount\nEstimator = NIS\n"
        << "PlotExtension = png\nDarkMode = True\n"
        << "Simulate = False\nCollate = False\nVisualize = True\n"
        << "[General]\nQuickSimulation = True\nParallel = False\nQuiet = True\n";
  }
  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();
  const auto components = Circuit::GetComponentCircuitConfigurations("Memory(AVG)");
  ASSERT_EQ(components.size(), 6u);
  auto contexts = components;
  contexts.push_back("Memory(AVG)");
  const auto parameters = GenerateRange(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
  for (const auto& circuit : contexts) {
    const auto experimentPath =
        Experiment::GetExperimentPath(circuit, "None", "Depolarizing", cfg.physicalMetric, "StabilizerState", "NATIVE");
    // Only this synthetic fixture's result paths are replaced.
    std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);
    std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "FaultCount" / experimentPath);
    for (const double parameter : parameters) {
      const auto directory = RESULTS_PATH / "CollatedData" / experimentPath / ToScientificString(parameter);
      const std::vector<std::vector<double>> series = {{0.0, 1.0}, {1.0, 0.9}, {0.0, 0.001}, {1.0, 0.88}, {1.0, 0.92}};
      WriteData(directory / "NIS_Data_Real.txt", series);
      WriteData(directory / "NIS_Data_Fit.txt", series);
      TestVisualizationPipelineWriteFaultFixture(cfg, circuit, "None", parameter, "NIS", series, series);
    }
  }
  LOGGING = Logging::INFO;
  std::string output;
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(Visualization(cfg));
    output = capture.Output();
  }
  const auto expectedSessions = ((UsableCoreCount() <= 3) ? 3 : 42);
  EXPECT_NE(output.find("42 plots in " + std::to_string(expectedSessions) + " sessions"), std::string::npos);
  EXPECT_NE(output.find("FaultCount: rendering "), std::string::npos);
  EXPECT_EQ(output.find("FaultCount: rendering "), output.rfind("FaultCount: rendering "));
  for (const auto& circuit : contexts) {
    const auto experimentPath =
        Experiment::GetExperimentPath(circuit, "None", "Depolarizing", cfg.physicalMetric, "StabilizerState", "NATIVE");
    const auto plotRoot = RESULTS_PATH / "Visualizations" / "FaultCount" / experimentPath;
    EXPECT_GT(TestVisualizationPipelineCountPngUnder(plotRoot / ToScientificString(parameters[1])), 0u);
    Experiment experiment(
        circuit,
        "Depolarizing",
        {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution},
        cfg.physicalMetric,
        "None",
        {"NATIVE"},
        "StabilizerState",
        cfg.quickSimulation,
        cfg.useRejectionSampling,
        cfg.minimumRejectionAcceptance,
        cfg.interpolateFaultCounts,
        cfg.useFaultCountRange,
        cfg.minFaultCount,
        cfg.maxFaultCount,
        cfg.confidenceLevel,
        cfg.noisePlacement,
        cfg.decompositionApproximationTolerance);
    for (const double parameter : parameters) {
      const auto directory = plotRoot / ToScientificString(parameter);
      const auto filename =
          ((circuit == "Memory(AVG)") ? "FaultProbability_Data.txt"
                                      : SanitizeFilenameToken(circuit) + "_FaultProbability_Data.txt");
      const auto actual = ReadData(directory / filename);
      const auto expected = experiment.GetFaultDistribution(parameter);
      ASSERT_EQ(actual.size(), 2u);
      ASSERT_EQ(actual[0].size(), expected.size());
      for (std::size_t index = 0; index < expected.size(); ++index) {
        EXPECT_DOUBLE_EQ(actual[0][index], expected[index].first);
        EXPECT_NEAR(actual[1][index], expected[index].second, ROUNDING_TOLERANCE);
      }
      EXPECT_GT(TestVisualizationPipelineCountPngUnder(directory), 0u);
    }
  }

  // These distinct strengths share one rounded output directory. Flush before
  // overwriting its inputs.
  cfg.maxPhysicalMetric = 1.0001e-3;
  std::vector<std::filesystem::path> fixtureFolders;
  for (const auto& circuit : contexts) {
    fixtureFolders.push_back(
        RESULTS_PATH / "CollatedData" /
        Experiment::GetExperimentPath(
            circuit, "None", "Depolarizing", cfg.physicalMetric, "StabilizerState", "NATIVE"));
  }
  TestVisualizationPipelineWriteCollationSettings(cfg, "StabilizerState", fixtureFolders);
  {
    TestVisualizationPipelineScopedStreamCapture capture;
    EXPECT_NO_THROW(Visualization(cfg));
    output = capture.Output();
  }
  std::size_t batches = 0;
  std::size_t position = 0;
  while ((position = output.find("FaultCount: rendering ", position)) != std::string::npos) {
    ++batches;
    ++position;
  }
  EXPECT_EQ(batches, 3u);
}

////////////////////////////////////////////////////////////
/// @brief Decoder-free plot setup preserves encoded fault-count probabilities.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, FaultCountProbabilitiesDoNotRequireDecoderSetup) {
  for (const std::string encoding : {"SteaneCode(1|3)", "RotatedSurfaceCode(3)"}) {
    SCOPED_TRACE(encoding);
    Experiment decoded(
        "Memory(+Z)",
        "Depolarizing[GateLevel]",
        {0.001, 0.01, 3},
        "ChannelInfidelity(AVG)",
        encoding,
        {"MWPM"},
        "StabilizerState",
        true,
        false);
    Experiment distribution(
        "Memory(+Z)",
        "Depolarizing[GateLevel]",
        {0.001, 0.01, 3},
        "ChannelInfidelity(AVG)",
        encoding,
        {},
        "StabilizerState",
        true,
        false);
    for (const double parameter : {0.001, 0.003, 0.01}) {
      EXPECT_EQ(decoded.GetFaultDistribution(parameter), distribution.GetFaultDistribution(parameter));
    }
  }
}
