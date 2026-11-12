////////////////////////////////////////////////////////////
/// @file CircuitTrace.hpp
/// @brief Circuit descriptions, seeded execution records, and deferred visualization entry points.
///
/// Connects saved-trial selection and seeded replay to circuit visualization
/// bundles. Execution records, shared animation layers and decoder diagnostics
/// preserve trial provenance without rerunning the experiment sampling stage.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_TRACE_HPP
#define CIRCUIT_TRACE_HPP

#include <Simulation/Decoding/DecoderBase.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Simulator/SimulatorBase.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <execution>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <syncstream>
#include <tuple>
#include <vector>

#include "CircuitVisualization.hpp"
#include "VisualizationHelpers.hpp"

class Configurator;

////////////////////////////////////////////////////////////
/// @brief Records per source per deduplicated context that VisualizeCircuitDiagrams() renders by default.
////////////////////////////////////////////////////////////
inline constexpr std::size_t CIRCUIT_DIAGRAM_DEFAULT_RECORD_LIMIT = 10;

////////////////////////////////////////////////////////////
/// @brief Shared animation artwork registry defined below.
////////////////////////////////////////////////////////////
struct PlotFrameCache;

////////////////////////////////////////////////////////////
/// @brief Writes portable body/header paths for one animation frame.
///
/// An absent header is encoded as a dash; otherwise its Portable Network Graphics (PNG) height defines replacement
/// rows.
///
/// @param output Destination manifest stream.
/// @param frame Complete PNG or virtual composed-frame identifier.
/// @param directory Directory containing the manifest.
/// @param cache Shared layer registry, absent for standalone complete PNGs.
/// @throws std::runtime_error If a layer path relative to @p directory contains a carriage return, line feed or tab.
////////////////////////////////////////////////////////////
void WriteFrameLayers(
    std::ostream& output,
    const std::filesystem::path& frame,
    const std::filesystem::path& directory,
    PlotFrameCache* cache);

////////////////////////////////////////////////////////////
/// @brief Counts selectable records using the existing compressed-frame index.
///
/// Builds the index when necessary without materializing selected trials, and counts only committed records
/// (SampleDiagramRecords()). Failure to persist the optional sidecar does not prevent counting the readable source
/// records.
///
/// @param file Accepted or rejected source file.
/// @param rejected Whether the source stores rejected records.
/// @return Number of records; missing and empty files contain zero.
////////////////////////////////////////////////////////////
std::size_t CountDiagramRecords(const std::filesystem::path& file, bool rejected);

////////////////////////////////////////////////////////////
/// @brief Distributes separate accepted and rejected budgets uniformly across their nonempty strata.
///
/// Records within each selected source are subsequently sampled without replacement.
/// A stratum may receive multiple selections, so even one stratum can supply the whole
/// budget. Only exhaustion of that source's records reduces its requested count.
///
/// @param capacities Accepted/rejected record counts for each eligible stratum.
/// @param limit Requested records per source across all eligible strata.
/// @param rng Random generator for independent per-source stratum selection.
/// @return Accepted/rejected sample quotas in the same stratum order.
////////////////////////////////////////////////////////////
std::vector<std::array<std::size_t, 2>> SelectDiagramQuotas(
    std::vector<std::array<std::size_t, 2>> capacities,
    std::size_t limit,
    std::mt19937_64& rng);

////////////////////////////////////////////////////////////
/// @struct CircuitGlyph
/// @brief One gate, two-qubit pair, or atomic multi-qubit block placed in a display column.
///
/// Indices refer back to the recorded operation and its target list; occupied rows
/// include connecting wires so unrelated glyphs cannot overlap those connections.
////////////////////////////////////////////////////////////
struct CircuitGlyph {
    ////////////////////////////////////////////////////////////
    /// @brief Index of the original recorded instruction.
    ////////////////////////////////////////////////////////////
    std::size_t operation;

    ////////////////////////////////////////////////////////////
    /// @brief First target in that instruction.
    ////////////////////////////////////////////////////////////
    std::size_t target;

    ////////////////////////////////////////////////////////////
    /// @brief Number of targets represented by this glyph.
    ////////////////////////////////////////////////////////////
    std::size_t count;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive top row occupied by the gate or its connecting line.
    ////////////////////////////////////////////////////////////
    std::size_t top;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive bottom row occupied by the gate or its connecting line.
    ////////////////////////////////////////////////////////////
    std::size_t bottom;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit measurement shown at this gate, excluding reset internals.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> measurement;

    ////////////////////////////////////////////////////////////
    /// @brief Recorded classical control responsible for this particular correction occurrence.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> control;
};

////////////////////////////////////////////////////////////
/// @struct DetectorPlotNode
/// @brief Immutable detector position, execution cycle and display layer.
////////////////////////////////////////////////////////////
struct DetectorPlotNode {
    ////////////////////////////////////////////////////////////
    /// @brief Physical horizontal coordinate.
    ////////////////////////////////////////////////////////////
    double x = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Physical vertical coordinate.
    ////////////////////////////////////////////////////////////
    double y = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Resolved execution cycle.
    ////////////////////////////////////////////////////////////
    double cycle = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Zero-based display layer.
    ////////////////////////////////////////////////////////////
    std::size_t layer = 0;
};

////////////////////////////////////////////////////////////
/// @struct DetectorPlotLayout
/// @brief Trial-independent detector geometry shared by overview and connectivity plots.
///
/// Positions and histories are reusable only for the same resolved detector model.
/// Observed flips, selected edges and recovery predictions remain trial-specific.
////////////////////////////////////////////////////////////
struct DetectorPlotLayout {
    ////////////////////////////////////////////////////////////
    /// @brief Positions in detector-index order.
    ////////////////////////////////////////////////////////////
    std::vector<DetectorPlotNode> nodes;

    ////////////////////////////////////////////////////////////
    /// @brief Time-ordered detector indices for each physical support.
    ////////////////////////////////////////////////////////////
    std::map<std::vector<QubitCoordinates>, std::vector<std::size_t>> histories;

    ////////////////////////////////////////////////////////////
    /// @brief Resolved syndrome rounds.
    ////////////////////////////////////////////////////////////
    std::set<int> rounds;

    ////////////////////////////////////////////////////////////
    /// @brief Geometry bounds in xmin, xmax, ymin, ymax order.
    ////////////////////////////////////////////////////////////
    std::array<double, 4> bounds{0, 1, 0, 1};

    ////////////////////////////////////////////////////////////
    /// @brief Number of detector layers before optional recovery.
    ////////////////////////////////////////////////////////////
    std::size_t layerCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether every detector has explicit syndrome-round metadata.
    ////////////////////////////////////////////////////////////
    bool explicitRounds = false;
};

////////////////////////////////////////////////////////////
/// @struct PlotFrameCache
/// @brief Shares exact frame artwork between concurrent plot exports.
///
/// A future publishes an image only after rendering succeeds. Full-source
/// equality prevents hash collisions from merging different visible frames.
////////////////////////////////////////////////////////////
struct PlotFrameCache {
    ////////////////////////////////////////////////////////////
    /// @brief Protects registration, never held while drawing or waiting.
    ////////////////////////////////////////////////////////////
    std::mutex mutex;

    ////////////////////////////////////////////////////////////
    /// @brief Exact drawing keys mapped to published layers or virtual composed-frame identifiers.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::shared_future<std::filesystem::path>> frames;

    ////////////////////////////////////////////////////////////
    /// @brief Batch-owned images, independent of any trial directory.
    ////////////////////////////////////////////////////////////
    std::filesystem::path directory;

    ////////////////////////////////////////////////////////////
    /// @brief Retained body/header PNGs for virtual composed-frame identifiers.
    ///
    /// Header PNG height determines the exact replacement row count. The key need not
    /// name an existing complete PNG: manifests and MPEG-4 Part 14 (MP4) video producers resolve its layers.
    ////////////////////////////////////////////////////////////
    std::map<std::filesystem::path, std::pair<std::filesystem::path, std::filesystem::path>> layers;

    ////////////////////////////////////////////////////////////
    /// @brief Non-owning pixel registry with shared in-progress decoding.
    ////////////////////////////////////////////////////////////
    PlotHeaderCache headers;

    ////////////////////////////////////////////////////////////
    /// @brief Exact geometry keys mapped to immutable detector layouts.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::shared_ptr<const DetectorPlotLayout>> detectorLayouts;

    ////////////////////////////////////////////////////////////
    /// @brief Logging-directory staging; published graph layers leave it immediately.
    ////////////////////////////////////////////////////////////
    RenderScratch scratch;
};

////////////////////////////////////////////////////////////
/// @struct BundleCompletion
/// @brief Counts the two successful rendering branches of one circuit bundle.
///
/// Portable Document Format (PDF) completion and topology/decoder completion each decrement the counter once.
/// The final branch invokes the callback; a failed branch must not report success.
////////////////////////////////////////////////////////////
struct BundleCompletion {
    ////////////////////////////////////////////////////////////
    /// @brief PDF and complete plot/animation branches.
    ////////////////////////////////////////////////////////////
    std::atomic<unsigned> remaining{2};

    ////////////////////////////////////////////////////////////
    /// @brief Called by the last successful branch.
    ////////////////////////////////////////////////////////////
    std::function<void()> completed;

    ////////////////////////////////////////////////////////////
    /// @brief Notifies the caller once both rendering branches succeed.
    ////////////////////////////////////////////////////////////
    void Done() {
      if (remaining.fetch_sub(1) == 1 && completed) {
        completed();
      }
    }
};

////////////////////////////////////////////////////////////
/// @brief Frame byte offsets paired with the number of records in each frame.
////////////////////////////////////////////////////////////
using CircuitDiagramRecordsFrameIndex = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

////////////////////////////////////////////////////////////
/// @struct CircuitTopologyRegion
/// @brief One ordered stabilizer face and its reusable ancilla register in a schematic topology.
////////////////////////////////////////////////////////////
struct CircuitTopologyRegion {
    ////////////////////////////////////////////////////////////
    /// @brief Data-qubit polygon vertices in perimeter order.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> boundary;

    ////////////////////////////////////////////////////////////
    /// @brief Ancilla identities reused to measure this face; relocation is display-only.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> ancillas;

    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer basis ('X' or 'Z') for fixed plaquettes; zero retains schematic face styling.
    ///
    /// Weight-two boundaries form a semicircle toward their check ancilla.
    ////////////////////////////////////////////////////////////
    char pauliType = 0;
};

////////////////////////////////////////////////////////////
/// @struct CircuitDiagramDescription
/// @brief Static register, ideal preparation, and schematic geometry for one circuit context.
///
/// Layouts are owned by this description so rendering does not depend on an encoding lifetime.
////////////////////////////////////////////////////////////
struct CircuitDiagramDescription {
    ////////////////////////////////////////////////////////////
    /// @brief Concrete initialization/observable identifier.
    ////////////////////////////////////////////////////////////
    std::string circuitConfig;

    ////////////////////////////////////////////////////////////
    /// @brief Concrete encoding identifier, including its parameters.
    ////////////////////////////////////////////////////////////
    std::string encodingIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Concrete noise scheme for figure labels and model metadata.
    ////////////////////////////////////////////////////////////
    std::string noiseIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Before/after noise placement for figure labels and model metadata.
    ////////////////////////////////////////////////////////////
    std::string noisePlacementIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief All registered physical wires, including untouched wires.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> wires;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal preparation definition without measurement outcomes.
    ////////////////////////////////////////////////////////////
    CircuitLayout preparation;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal terminal readout definition used only by the conceptual diagram.
    ////////////////////////////////////////////////////////////
    CircuitLayout readout;

    ////////////////////////////////////////////////////////////
    /// @brief Placement-aware noise annotations on the original localized schedule.
    ////////////////////////////////////////////////////////////
    std::vector<ConceptualNoiseSite> noiseSites;

    ////////////////////////////////////////////////////////////
    /// @brief Original noisy cycles mapped to displayed cycles after symbolic/ideal insertions.
    ////////////////////////////////////////////////////////////
    std::map<std::uint64_t, std::uint64_t> noisyCyclePositions;

    ////////////////////////////////////////////////////////////
    /// @brief Physical data wires subject to the conceptual classical recovery step.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> recoveryWires;

    ////////////////////////////////////////////////////////////
    /// @brief Noisy protocol batches for the conceptual view.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<CircuitLayout>> batches;

    ////////////////////////////////////////////////////////////
    /// @brief Optional schematic physical positions keyed by physical coordinate.
    ////////////////////////////////////////////////////////////
    std::map<QubitCoordinates, std::pair<double, double>> positions;

    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer faces; recorded couplings place reused ancillas inside the active face.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitTopologyRegion> topologyRegions;

    ////////////////////////////////////////////////////////////
    /// @brief Compiled spacetime boundaries rendered only by the visualization pipeline.
    ///
    /// Empty for encodings without a verified spacetime description. These surfaces
    /// describe the physical schedule plus explicit ideal experiment boundaries;
    /// they must not be inferred from diagnostic routes or display titles.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitSpacetimeDefect> spacetimeDefects;

    ////////////////////////////////////////////////////////////
    /// @brief Code distance used to express spatial dimensions in units of d.
    ////////////////////////////////////////////////////////////
    std::size_t spacetimeCodeDistance = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Physical cycles per reference syndrome round for the time dimension.
    ///
    /// Surface-code exports use the eight-cycle idle-memory round. Six-cycle
    /// surgery rounds therefore occupy 6/8 reference rounds, without retiming gates.
    ////////////////////////////////////////////////////////////
    double spacetimeReferenceRoundCycles = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Compiler-owned resource counts, patch identities and classical dependencies.
    ///
    /// Diagnostic metadata is retained without a text panel in the spacetime
    /// figure. Generated only when describing a circuit; it does not control
    /// execution or physical scheduling.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> spacetimeNotes;

    ////////////////////////////////////////////////////////////
    /// @brief Whether preparation is restored from the initialized encoding cache.
    ////////////////////////////////////////////////////////////
    bool cachedPreparation = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether terminal observation is ideal, including analytical readout.
    ///
    /// Recorded directly from the encoding policy; readout layout emptiness has no effect.
    ////////////////////////////////////////////////////////////
    bool idealReadout = false;

    ////////////////////////////////////////////////////////////
    /// @brief Optional encoding-supplied conceptual sequence, including ideal symbolic operations.
    ////////////////////////////////////////////////////////////
    std::vector<SimulatorBase::ExecutionOperation> conceptualOperations;

    ////////////////////////////////////////////////////////////
    /// @brief Classical conditions at conceptual cycle boundaries; these are not quantum gates.
    ////////////////////////////////////////////////////////////
    std::map<std::uint64_t, std::string> conceptualConditions;
};

////////////////////////////////////////////////////////////
/// @struct CircuitControlConnection
/// @brief A classical measurement dependency of an ideal Pauli correction.
////////////////////////////////////////////////////////////
struct CircuitControlConnection {
    ////////////////////////////////////////////////////////////
    /// @brief Index in the execution record's measurement list.
    ////////////////////////////////////////////////////////////
    std::size_t measurement = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Execution cycle containing the controlled correction.
    ////////////////////////////////////////////////////////////
    std::uint64_t cycle = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Physical targets and Pauli letters selected by this measurement.
    ////////////////////////////////////////////////////////////
    PauliOperator correction;
};

////////////////////////////////////////////////////////////
/// @struct CircuitExecutionTrace
/// @brief Operations, measurements, and decoder results from one seeded execution attempt.
///
/// A saved trial's seed and setup reproduce its attempt; manual diagnostics may use a fresh seed.
////////////////////////////////////////////////////////////
struct CircuitExecutionTrace {
    ////////////////////////////////////////////////////////////
    /// @brief Concrete component identifier whose initialization is executed.
    ////////////////////////////////////////////////////////////
    std::string circuitConfig;

    ////////////////////////////////////////////////////////////
    /// @brief Fixed sampled faults; empty for direct-channel execution.
    ////////////////////////////////////////////////////////////
    SampledFaultConfiguration faults;

    ////////////////////////////////////////////////////////////
    /// @brief Gates, faults, and measurement outcomes in execution order.
    ////////////////////////////////////////////////////////////
    SimulatorBase::ExecutionRecord execution;

    ////////////////////////////////////////////////////////////
    /// @brief Exact classical dependencies of executed ideal corrections.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitControlConnection> controls;

    ////////////////////////////////////////////////////////////
    /// @brief Resolved measurement seed; absent for structural descriptions.
    ////////////////////////////////////////////////////////////
    std::optional<std::uint64_t> seed;

    ////////////////////////////////////////////////////////////
    /// @brief Whether this attempt passed the encoding's actual acceptance checks.
    ////////////////////////////////////////////////////////////
    bool accepted = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether this record describes structure; false indicates a sampled execution.
    ////////////////////////////////////////////////////////////
    bool conceptual = false;

    ////////////////////////////////////////////////////////////
    /// @brief Results average accepted histories; the pictured execution remains one seeded history.
    ////////////////////////////////////////////////////////////
    bool configurationAveraged = false;

    ////////////////////////////////////////////////////////////
    /// @brief Independent acceptance equations; exact acceptance probability is 2^-rank.
    ///
    /// Present for accepted traces evaluated with symbolic stabilizer analysis.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> acceptanceRank;

    ////////////////////////////////////////////////////////////
    /// @brief Logical contributions; configurationAveraged distinguishes conditional averages.
    ////////////////////////////////////////////////////////////
    std::map<std::string, double> expectations;

    ////////////////////////////////////////////////////////////
    /// @brief Observed detectors and decoder-specific recovery/path diagnostics.
    ////////////////////////////////////////////////////////////
    std::map<std::string, DecoderDiagnostic> decoders;

    ////////////////////////////////////////////////////////////
    /// @brief Diagnostic protocol notes, including rejection and analytical recovery.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> notes;
};

////////////////////////////////////////////////////////////
/// @brief Owned trace, unique output directory, and source label for one rendering job.
////////////////////////////////////////////////////////////
using CircuitRenderRecord = std::tuple<CircuitExecutionTrace, std::filesystem::path, std::string>;

////////////////////////////////////////////////////////////
/// @class CircuitFrameCache
/// @brief Owns exact immutable artwork shared across experimental contexts.
///
/// Retained PNGs remain available after destruction; temporary pixels and
/// layers live until the last rendering context releases this cache.
////////////////////////////////////////////////////////////
class CircuitFrameCache {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Owns immutable topology/decoder artwork for one visualization invocation.
    ///
    /// @param directory Retained frame directory, independent of individual contexts.
    ////////////////////////////////////////////////////////////
    explicit CircuitFrameCache(const std::filesystem::path& directory);

    ////////////////////////////////////////////////////////////
    /// @brief Releases shared frame state and temporary layers; retained outputs remain on disk.
    ////////////////////////////////////////////////////////////
    ~CircuitFrameCache();

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Shared registration, pixels and temporary layer storage.
    ////////////////////////////////////////////////////////////
    struct Storage;

    ////////////////////////////////////////////////////////////
    /// @brief Owns the private rendering state.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Storage> storage;
    friend class CircuitRenderContext;
};

////////////////////////////////////////////////////////////
/// @class CircuitRenderContext
/// @brief Renders successive strata while sharing immutable invocation artwork.
///
/// Each submission completes before returning; replay data, PDF caches
/// and output identities remain context-specific.
////////////////////////////////////////////////////////////
class CircuitRenderContext {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Sets up a context with optional invocation-wide frame reuse.
    ///
    /// @param description Experiment labels and circuit geometry.
    /// @param cache Context-specific PDF cache directory.
    /// @param plotExtension Requested static plot format.
    /// @param darkMode Whether to render the dark theme.
    /// @param completed Callback after each complete bundle.
    /// @param frames Shared artwork owner; omitted creates a private context cache.
    ////////////////////////////////////////////////////////////
    CircuitRenderContext(
        const CircuitDiagramDescription& description,
        const std::filesystem::path& cache,
        const std::string& plotExtension,
        bool darkMode,
        std::function<void()> completed = {},
        std::shared_ptr<CircuitFrameCache> frames = {});

    ////////////////////////////////////////////////////////////
    /// @brief Releases context-owned rendering state and its shared-frame reference.
    ////////////////////////////////////////////////////////////
    ~CircuitRenderContext();

    ////////////////////////////////////////////////////////////
    /// @brief Renders submitted records and waits for their PDF and animation work.
    ///
    /// Output directories must remain distinct across submissions to this context.
    /// Bundle callbacks can run concurrently after both rendering branches succeed;
    /// a failed export leaves completed artifacts intact and propagates an error.
    ///
    /// @param records Selected execution bundles to render with shared context artwork.
    /// @throws std::invalid_argument If a record's output directory was already submitted to this context.
    ////////////////////////////////////////////////////////////
    void Render(const std::vector<CircuitRenderRecord>& records);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Context-specific state and shared artwork ownership.
    ////////////////////////////////////////////////////////////
    struct Storage;

    ////////////////////////////////////////////////////////////
    /// @brief Owns the private rendering state.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Storage> storage;
};

////////////////////////////////////////////////////////////
/// @struct CircuitFrameCache::Storage
/// @brief Owns exact immutable artwork across all contexts in one invocation.
////////////////////////////////////////////////////////////
struct CircuitFrameCache::Storage {
    ////////////////////////////////////////////////////////////
    /// @brief Shared immutable topology artwork.
    ////////////////////////////////////////////////////////////
    PlotFrameCache topology;

    ////////////////////////////////////////////////////////////
    /// @brief Shared immutable decoder artwork.
    ////////////////////////////////////////////////////////////
    PlotFrameCache decoding;
};

////////////////////////////////////////////////////////////
/// @struct CircuitRenderContext::Storage
/// @brief Keeps context-specific state separate from shared invocation artwork.
///
/// Captions, output identities and PDF submissions belong to this context. Only
/// exact immutable frame content is shared with other experimental contexts.
////////////////////////////////////////////////////////////
struct CircuitRenderContext::Storage {
    ////////////////////////////////////////////////////////////
    /// @brief Experiment labels and geometry used by every submitted record.
    ////////////////////////////////////////////////////////////
    CircuitDiagramDescription description;

    ////////////////////////////////////////////////////////////
    /// @brief Context-specific retained PDF page cache.
    ////////////////////////////////////////////////////////////
    std::filesystem::path cache;

    ////////////////////////////////////////////////////////////
    /// @brief Requested static plot format.
    ////////////////////////////////////////////////////////////
    std::string extension;

    ////////////////////////////////////////////////////////////
    /// @brief Selected rendering theme.
    ////////////////////////////////////////////////////////////
    bool dark;

    ////////////////////////////////////////////////////////////
    /// @brief Notification after each complete bundle.
    ////////////////////////////////////////////////////////////
    std::function<void()> completed;

    ////////////////////////////////////////////////////////////
    /// @brief Output identities already submitted by this context.
    ////////////////////////////////////////////////////////////
    std::set<std::filesystem::path> directories;

    ////////////////////////////////////////////////////////////
    /// @brief Distinct retained page-assembly sources for successive strata.
    ////////////////////////////////////////////////////////////
    std::size_t submissions = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Outlives every submitted frame consumer.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<CircuitFrameCache> frames;
};

////////////////////////////////////////////////////////////
/// @brief Returns a canonical key for visible operations, measurements, and recovery outcomes.
///
/// Probabilities retain six significant digits independently of display rounding; seeds are excluded.
///
/// @param trace Recorded execution, measurements, and decoder diagnostics.
/// @return Key encoding the visible execution trajectory for exact deduplication.
////////////////////////////////////////////////////////////
std::string CircuitTrajectoryKey(const CircuitExecutionTrace& trace);

////////////////////////////////////////////////////////////
/// @brief Renders decoder-specific diagnostics without rerunning a simulation.
///
/// Calderbank-Shor-Steane (CSS) graph families are exported separately. Native syndrome histories and analytical
/// recovery marginals are shown without inventing matching edges or executed corrections.
/// Only decoders present in the result are shown when result metadata is available.
/// Empty diagnostics (including None and CliNR traces) produce no decoding artifacts.
///
/// `XCheck` views (detecting Z errors) and `ZCheck` views (detecting X errors) are drawn and animated separately,
/// with detector events red, corrections green and surface-code spatial boundaries yellow; `_full` views also show
/// every unselected detector-edge class, and tab-separated values (TSV) tables record events, edge causes and
/// predictions. Shared layers go to the invocation's `DecoderFrames/` and each record gets a
/// `decoding_<sanitized decoder>_frames.tsv`. Detector events use the encoding's references, including Pauli-frame
/// signs: with fixed +1 references the first event is a negative check parity and later events are changes between
/// rounds. Prediction coordinates follow the decoder's convention, and displayed surface-code boundary endpoints are
/// schematic.
///
/// @param description Encoding geometry and code identifier.
/// @param trace Recorded detector outcomes and backend recovery decisions.
/// @param directory Destination for images, plot sources, and diagnostic tables.
/// @param caption Provenance retained in renderer source comments.
/// @param extension Static image format supported by GNUplot.
/// @param darkMode Whether to use black backgrounds and light neutral foregrounds.
////////////////////////////////////////////////////////////
void RenderDecoderDiagnostics(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension = "png",
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Resolves invariant detector positions and display layers.
///
/// @param description Physical code geometry.
/// @param diagnostic Detector supports and execution/round metadata.
/// @return Layout independent of observed defects and selected corrections.
/// @throws std::runtime_error If a detector has no support qubit with a known position or no resolved measurement
///         cycle, or if check histories grouped by syndrome round have unequal round counts.
////////////////////////////////////////////////////////////
DetectorPlotLayout BuildDetectorPlotLayout(
    const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic);

////////////////////////////////////////////////////////////
/// @brief Draws one check family as separated, vertically stacked detector-event layers.
///
/// Defects are red and corrections green; neutral nodes follow the theme.
/// Native links show check adjacency and history; no matching is performed.
/// Steane checks share a layer per syndrome round; matching boundary stubs are not
/// physical code boundaries. Calibrated single-fault lifts are identified in the heading.
///
/// @param description Encoding-provided physical geometry.
/// @param diagnostic One already-separated check family, with recorded detector events.
/// @param prefix Output filename prefix (without an extension).
/// @param title Descriptive heading identifying the encoding and check family.
/// @param extension GNUplot static output format.
/// @param darkMode Whether to use a black background and light neutral nodes.
/// @param includeAllEdges Whether to also show unselected cross-time and fallback boundary edges.
/// @param cache Invocation-owned immutable layout cache.
/// @param batch When supplied, queues the generated source for one combined renderer invocation.
/// @throws std::runtime_error If the detector layer table or plot source cannot be written.
////////////////////////////////////////////////////////////
void RenderDetectorLayers(
    const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic,
    const std::filesystem::path& prefix,
    const std::string& title,
    const std::string& extension = "png",
    bool darkMode = false,
    bool includeAllEdges = false,
    PlotFrameCache* cache = nullptr,
    std::vector<std::filesystem::path>* batch = nullptr);

////////////////////////////////////////////////////////////
/// @brief Renders a recorded attempt without rerunning or modifying simulation data.
///
/// Writes circuit TeX/PDF, available topology images/animations, and decoder views with TSV tables. Topology
/// animations use 1 frame per second (fps); FFmpeg produces MP4 output from antialiased frames.
/// The frame table and concat manifest preserve every frame's order and duration.
///
/// The circuit diagram draws ideal operations dashed, encloses faults in red and shows signed outcomes and
/// probabilities for explicit measurements; direct-backend records label each applied channel without assigning a
/// sampled Pauli substitute or a Kraus index. Its PDF is assembled with Cairo and Poppler, using LaTeX only for
/// reusable symbols and pages the native path does not support; `circuit.tex` also compiles on its own, and a
/// failed LaTeX compilation keeps its source and diagnostics. The topology view shows Steane's triangular layout or
/// surface-code plaquettes, with blue X and yellow Z checks; reused Steane ancilla positions are schematic.
/// `topology_frames.tsv` lists each animation frame with its simulation cycle and timing. Decoder views are
/// described by RenderDecoderDiagnostics(). Temporary files go to unique folders under `LogsDirectory/Temporary`,
/// to `faultsim-render-*` staging folders beside each published file and to a `<pdf>.part` file beside each PDF;
/// all are removed when rendering finishes, and a killed process can leave them for manual removal.
/// Source labels and optional occurrence counts are retained in renderer-source comments.
///
/// @param description Static circuit structure and optional geometry.
/// @param trace Recorded operations, measurements, and classical decisions.
/// @param directory Destination for renderer sources, logs, and generated diagrams.
/// @param occurrences Optional diagnostic frequency numerator; saved-trial replay passes one.
/// @param repetitions Optional diagnostic frequency denominator; saved-trial replay passes one.
/// @param source Stored-source label, checked against acceptance by the replay sweep.
/// @param plotExtension Static topology/decoder format: png, pdf, or svg. Circuit output is always PDF.
/// @param darkMode Whether to use a dark theme across all generated views.
/// @throws std::runtime_error If writing or an external renderer fails.
////////////////////////////////////////////////////////////
void RenderCircuitTrace(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    std::size_t occurrences,
    std::size_t repetitions,
    const std::string& source,
    const std::string& plotExtension = "png",
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Renders independent saved traces in parallel with invocation-local vector-page reuse.
///
/// Topology and decoder frames are shared through the cache's sibling TopologyFrames and DecoderFrames
/// directories; trial manifests reference those PNGs without per-trial copies or links, and topology bodies
/// and titles are reused independently across records. Local layer scratch is removed after the batch.
/// PDF and plot pipelines overlap; completion requires both to succeed.
///
/// @param description Shared immutable circuit geometry.
/// @param records Validated traces, each with its own output directory and source label.
/// @param cache Directory for shared compiled page batches; retained for reproducible assembly.
/// @param plotExtension Static topology and decoder plot format.
/// @param darkMode Whether to use dark rendering colors.
/// @param completed Optional thread-safe notification after each complete trace rendering.
////////////////////////////////////////////////////////////
void RenderCircuitTraces(
    const CircuitDiagramDescription& description,
    const std::vector<CircuitRenderRecord>& records,
    const std::filesystem::path& cache,
    const std::string& plotExtension,
    bool darkMode,
    const std::function<void()>& completed = {});

////////////////////////////////////////////////////////////
/// @brief Exports a structural wire diagram with symbolic conditions and no invented outcomes.
///
/// Also exports spacetime PDF/PNG and Universal Scene Description text (USDA) files when the encoding
/// supplies boundary geometry. Rendering consumes the owned description; it does not compile a
/// surgery schedule or run a simulation. Saved trials are not required by this function.
///
/// @param description Encoding-provided circuit, ideal setup, and noise locations.
/// @param directory Destination for circuit TeX/PDF/log and optional spacetime PDF/PNG/USDA.
/// @param darkMode Whether to use a dark page and light neutral elements.
////////////////////////////////////////////////////////////
void RenderConceptualCircuit(
    const CircuitDiagramDescription& description,
    const std::filesystem::path& directory,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Selects saved attempts uniformly and replays each once on its original backend.
///
/// Separate accepted and rejected budgets each span the eligible reference/stratum groups.
/// Groups are selected uniformly; records within a selected group are sampled without replacement.
/// Restores ReplaySetup and verifies acceptance and accepted contributions before rendering; a context whose
/// ReplaySetup cannot be loaded is skipped as having no saved records.
/// Readable trial data and rejection-coverage partitions are not modified; a missing or stale .diagram-index sidecar
/// beside a trial file is rewritten after its validating scan. A trial file whose committed records cannot be read
/// counts as empty: its sidecar and its stratum's statistics file are deleted, so the next export restarts that
/// stratum (SampleDiagramRecords()).
/// Each context with selected records also gets one shared conceptual export,
/// including spacetime files when geometry is available. Contexts without selected
/// records produce no conceptual files; an entirely empty selection is an error.
///
/// Only stored strengths that cover the configured physical-metric range (that lie inside it without rejection
/// sampling) and, with `UseFaultCountRange`, only fault counts inside `MinFaultCount`..`MaxFaultCount` are eligible,
/// so narrowing those ranges restricts the records. To render without simulating, set `Simulate = False`,
/// `Collate = False` and `Visualize = True`, add `CircuitDiagrams` or `CircuitDiagrams(N)` to `SweepFactors`, and
/// keep the original circuit, encoding, noise and data settings. Rendering does not depend on `Verbose`; unless
/// `Quiet` is set it reports progress and stage timings, whose summed worker times overlap and are not elapsed time.
///
/// Outputs go under `<ResultsDirectory>/Visualizations/CircuitDiagrams/`, where `<experiment>` is
/// Experiment::GetExperimentPath() and `<invocation>` a numeric identifier of this visualization run:
/// - `<experiment>/<invocation>/Conceptual/`: `circuit.tex` and `circuit.pdf` and, for surface codes,
///   `spacetime.pdf`, `spacetime.png` and `spacetime.usda`, whatever `PlotExtension` is;
/// - `<experiment>/<invocation>/selection.tsv`: each selected reference, stratum, accepted or rejected source,
///   trial seed and output path;
/// - `<experiment>/<strength>/{k_<k>|Direct}/<invocation>/`: a `conceptual.txt` that gives the conceptual PDF's
///   relative path, beside the `AcceptedSource/` and `RejectedSource/` folders;
/// - `<experiment>/<strength>/{k_<k>|Direct}/<invocation>/{AcceptedSource|RejectedSource}/record_<i>/`: one replayed
///   record's figures (RenderCircuitTrace());
/// - `SharedFrames/<invocation>/`: topology and decoder animation frames shared across contexts, which the per-record
///   frame tables reference, so keep it with the record folders.
///
/// Composite memory configurations keep a separate budget for each concrete preparation context. Independent
/// contexts and rendering jobs run in parallel, and a record counts as complete only after all its outputs succeed.
///
/// @param cfg Concrete/composite contexts, ranges, and source/output roots.
/// @param limit Records per source per deduplicated context. Direct backends have one group per strength.
///        Defaults to CIRCUIT_DIAGRAM_DEFAULT_RECORD_LIMIT per source; zero disables rendering. The conceptual
///        export is outside these budgets.
/// @throws std::runtime_error If no records match or any context fails to execute or render.
////////////////////////////////////////////////////////////
void VisualizeCircuitDiagrams(const Configurator& cfg, std::size_t limit = CIRCUIT_DIAGRAM_DEFAULT_RECORD_LIMIT);

////////////////////////////////////////////////////////////
/// @brief Selects stored records uniformly without replacement, preserving seeds and faults.
///
/// A regenerable .diagram-index sidecar records validated frame offsets and counts.
/// Changed source size/time or an invalid index triggers a full validating scan.
/// Warm selection decompresses only selected frames and materializes selected records.
/// New exports maintain the index without scanning saved records.
/// Only the committed part of a stratum file is read: the length recorded in its stratum's statistics file
/// (GetCommittedStoredTrialLengths()), or its complete frames when that file is missing or unreadable or @p file is not
/// named as a stratum file, so records of an uncommitted batch, or a partial frame, are ignored. A source whose
/// committed frames the full scan cannot read is treated as holding no records: its index is removed, its stratum's
/// statistics file is discarded (DiscardDamagedStratumStatistics()), @p rng is left unchanged and nothing is printed
/// unless Verbose() holds.
///
/// @param file Accepted or rejected size-prefixed compressed trial file.
/// @param rejected Whether the source contains rejected configurations.
/// @param limit Maximum number of records, returned in source order.
/// @param rng Generator used only for uniform record selection.
/// @param recordCount Optional total source population; also populated when limit is zero.
/// @return Selected trials; missing, empty or unreadable sources produce an empty result.
/// @throws std::runtime_error If the source cannot be opened or changes during selection.
////////////////////////////////////////////////////////////
std::vector<TrialData> SampleDiagramRecords(
    const std::filesystem::path& file,
    bool rejected,
    std::size_t limit,
    std::mt19937_64& rng,
    std::size_t* recordCount = nullptr);

////////////////////////////////////////////////////////////
/// @brief Extends the optional selection index after a successfully closed append.
///
/// A missing/stale previous index is left for the validating reader; no extra data scan occurs.
///
/// @param file Completed accepted/rejected record file.
/// @param rejected Record kind.
/// @param previousSize Byte offset of the newly appended frame.
/// @param previousTime Source timestamp before the append.
/// @param count Number of appended records; zero means no frame was appended.
////////////////////////////////////////////////////////////
void AppendDiagramRecordIndex(
    const std::filesystem::path& file,
    bool rejected,
    std::uint64_t previousSize,
    std::filesystem::file_time_type previousTime,
    std::size_t count);

////////////////////////////////////////////////////////////
/// @brief Retains six significant digits for trajectory deduplication and plot coordinates.
///
/// @param value Number to format.
/// @return Number formatted with six significant digits.
////////////////////////////////////////////////////////////
std::string VisibleNumber(double value);

////////////////////////////////////////////////////////////
/// @brief Formats a physical coordinate without using encoding-specific assumptions.
///
/// @param qubit Physical qubit coordinates.
/// @return Human-readable coordinate tuple.
////////////////////////////////////////////////////////////
std::string CoordinateText(const QubitCoordinates& qubit);

////////////////////////////////////////////////////////////
/// @brief Checks the required MP4 encoder once before starting animation bundle work.
///
/// @throws std::runtime_error If FFmpeg with the libx264 encoder is unavailable.
////////////////////////////////////////////////////////////
void RequireAnimationEncoder();

////////////////////////////////////////////////////////////
/// @brief Quotes a GNUplot string without allowing generated labels to become commands.
///
/// @param text Visible label to escape for GNUplot.
/// @return Quoted GNUplot string literal.
////////////////////////////////////////////////////////////
std::string PlotText(const std::string& text);

////////////////////////////////////////////////////////////
/// @brief Formats explicit measurement results with signed eigenvalues and two significant probability digits.
///
/// Decimal notation always retains a fractional digit, including for deterministic outcomes.
///
/// @param measurement Recorded outcome and its probability.
/// @return Signed measurement label with formatted probability.
////////////////////////////////////////////////////////////
std::string MeasurementText(const SimulatorBase::ExecutionMeasurement& measurement);

////////////////////////////////////////////////////////////
/// @brief Returns the target count of a supported atomic Greenberger-Horne-Zeilinger (GHZ) reset, or zero otherwise.
///
/// RGHZ2 through RGHZ9 use consecutive target groups, matching their execution templates.
///
/// @param label Recorded operation label.
/// @return GHZ reset arity, or zero when the operation is not a supported GHZ reset.
////////////////////////////////////////////////////////////
std::size_t GHZResetArity(const std::string& label);

////////////////////////////////////////////////////////////
/// @brief Expands a fault's execution template into primitive display layers on relative target indices.
///
/// Uses the simulator's stabilizer-channel templates and Clifford execution-order expansions.
/// Untouched targets receive an explicit identity inside the inset; unknown templates remain unexpanded.
/// Single-gate faults retain an inset, matching the enclosure used for multi-gate faults.
///
/// @param operation Recorded fault operation and its physical targets.
/// @return Primitive display layers using relative target indices.
////////////////////////////////////////////////////////////
CircuitLayout FaultInsetLayout(const SimulatorBase::ExecutionOperation& operation);

////////////////////////////////////////////////////////////
/// @brief Draws an execution-order fault subcircuit inside a pale-red, zigzag-outlined box without adding clock cycles.
///
/// Relative template targets map to the original physical target order, including identities and entangling gates.
/// The enclosure keeps approximately equal clearance around the outermost gate boxes.
///
/// @param out Destination stream for generated drawing commands.
/// @param layout Primitive fault layers using relative target indices.
/// @param operation Recorded fault operation providing physical targets.
/// @param rows Physical wire coordinates mapped to drawing rows.
/// @param glyph Measured gate geometry for the inset.
/// @param x Inset position in circuit drawing coordinates.
////////////////////////////////////////////////////////////
void WriteFaultInset(
    std::ostream& out,
    const CircuitLayout& layout,
    const SimulatorBase::ExecutionOperation& operation,
    const std::map<QubitCoordinates, std::size_t>& rows,
    const CircuitGlyph& glyph,
    double x);

////////////////////////////////////////////////////////////
/// @brief Writes packed clock cycles separated by dashed boundaries.
///
/// Fits gate text and separates overlapping spans without changing execution order.
/// Page breaks use occupied width; PDF forms share the widest page's width in one pass.
/// Explicit measurements end wires, while resets and swaps restore or transfer them.
///
/// @param description Encoding geometry and concrete circuit identity.
/// @param trace Recorded execution, measurements, and decoder diagnostics.
/// @param path Destination TeX source file.
/// @param caption Provenance text retained with the generated figure.
/// @param darkMode Whether to use the dark rendering theme.
/// @return The exported source, retained in memory for PDF composition.
/// @throws std::invalid_argument If a GHZ reset's target count is not a multiple of its arity.
/// @throws std::runtime_error If the TeX source cannot be written.
////////////////////////////////////////////////////////////
std::string WriteCircuitTex(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& path,
    const std::string& caption,
    bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Runs a renderer and requires successful exit and a nonempty output.
///
/// Assigns a private logging-directory TMPDIR to the child shell without changing the
/// parent environment; the scratch owner cleans it after the renderer exits.
///
/// @param command Complete renderer command to execute.
/// @param output Expected nonempty output file.
/// @throws std::runtime_error If the command exits with a nonzero status or @p output is missing or empty.
////////////////////////////////////////////////////////////
void RunRenderer(const std::string& command, const std::filesystem::path& output);

////////////////////////////////////////////////////////////
/// @brief Compiles matching vector pages once, then assembles each trace at its own common width.
///
/// Cache scope is one batch with a common preamble. Visible content is retained in full;
/// only generated gate-node names are normalized. Native composition shares one
/// symbol atlas across the batch; unsupported page syntax uses LaTeX fallback.
/// Independent contexts remain parallel.
///
/// @param directories Output directories in the same order as the source documents.
/// @param cache Directory for shared PDF compilation artifacts.
/// @param sources In-memory TeX sources corresponding to the output directories.
/// @param published Optional callback receiving the index of each completed document.
/// @throws std::invalid_argument If @p sources and @p directories differ in size, or a page has a coordinate that
///         matches the numeric syntax but is not a finite number (CircuitPdfComposePage()).
/// @throws std::runtime_error If a source has no page preamble, no pages or an unterminated page, if its preamble
///         differs from the first source's, if the preamble lacks the page border setting, or if the page-cache
///         summary, a page batch or a PDF assembly cannot be written.
////////////////////////////////////////////////////////////
void CompileCircuitPdfs(
    const std::vector<std::filesystem::path>& directories,
    const std::filesystem::path& cache,
    const std::vector<std::string>& sources,
    const std::function<void(std::size_t)>& published = {});

////////////////////////////////////////////////////////////
/// @brief Builds sparse display-position changes from atomic resets and their recorded data couplings.
///
/// Ancillas are inset toward the active face centroid; relocation never adds a simulated operation.
///
/// @param description Static positions and ordered stabilizer faces.
/// @param operations One preparation or execution timeline (with its own cycle numbering).
/// @return Full position snapshots keyed by each resolved ancilla-reset cycle.
////////////////////////////////////////////////////////////
std::map<std::uint64_t, std::map<QubitCoordinates, std::pair<double, double>>> TopologyPositionChanges(
    const CircuitDiagramDescription& description,
    const std::vector<SimulatorBase::ExecutionOperation>& operations);

////////////////////////////////////////////////////////////
/// @brief Emits a gate box with explicit dashed edges for ideal/virtual operations.
///
/// Explicitly separated line segments keep dashed edges consistent across plot terminals.
///
/// @param out GNUplot command stream.
/// @param object Next object identifier, incremented for the box fill.
/// @param arrow Next arrow identifier, incremented for dashed edges.
/// @param x0 Left edge.
/// @param y0 Bottom edge.
/// @param x1 Right edge.
/// @param y1 Top edge.
/// @param color Already-quoted outline color.
/// @param background Already-quoted fill color.
/// @param ideal Whether to draw a dashed border; false selects solid.
/// @param filled Whether to mask the box interior; group outlines leave their qubits visible.
////////////////////////////////////////////////////////////
void WriteTopologyBox(
    std::ostream& out,
    int& object,
    int& arrow,
    double x0,
    double y0,
    double x1,
    double y1,
    const std::string& color,
    const std::string& background,
    bool ideal,
    bool filled = true);

////////////////////////////////////////////////////////////
/// @brief Draws an operation connector using explicit gaps for ideal/virtual operations.
///
/// @param out GNUplot command stream.
/// @param arrow Next arrow identifier, incremented for each stroke.
/// @param start First endpoint in topology coordinates.
/// @param end Second endpoint in topology coordinates.
/// @param color Already-quoted stroke color.
/// @param ideal Whether to segment the connector; false selects a solid line.
/// @param width Stroke width, preserving the caller's physical-operation styling.
////////////////////////////////////////////////////////////
void WriteTopologyConnector(
    std::ostream& out,
    int& arrow,
    std::pair<double, double> start,
    std::pair<double, double> end,
    const std::string& color,
    bool ideal,
    double width = 1.3);

////////////////////////////////////////////////////////////
/// @brief Draws a visibly dashed controlled-NOT (CNOT) target circumference without relying on terminal dash support.
///
/// @param out GNUplot command stream.
/// @param arrow Next arrow identifier, incremented for each arc segment.
/// @param x Target center x coordinate.
/// @param y Target center y coordinate.
/// @param color Already-quoted stroke color.
////////////////////////////////////////////////////////////
void WriteTopologyDashedTarget(std::ostream& out, int& arrow, double x, double y, const std::string& color);

////////////////////////////////////////////////////////////
/// @brief Encodes exact visual inputs without ambiguous component boundaries.
///
/// Paths and provenance are excluded by the caller, never by rewriting
/// visible drawing text. Full string equality verifies hash matches.
///
/// @param kind Frame family discriminator.
/// @param preamble Exact rendering setup affecting the image.
/// @param drawing Exact visible drawing commands.
/// @return Unambiguous key retaining all three visual-input components.
////////////////////////////////////////////////////////////
std::string FrameKey(const std::string& kind, const std::string& preamble, const std::string& drawing);

////////////////////////////////////////////////////////////
/// @brief Encodes a PNG or packed red-green-blue-alpha (RGBA) producer with one-second frame timing.
///
/// A single input pass produces an MP4.
///
/// @param count Number of frames, each displayed for one second.
/// @param prefix Output path prefix, without the generated artifact extension.
/// @param produce Producer that writes ordered frame bytes to the supplied sink.
/// @param rawSize Packed-RGBA width and height; absent means a PNG input stream.
/// @throws std::invalid_argument If @p count is zero.
/// @throws std::runtime_error If FFmpeg exits with a nonzero status or leaves no nonempty MP4 file.
////////////////////////////////////////////////////////////
void EncodeAnimation(
    std::size_t count,
    const std::filesystem::path& prefix,
    const std::function<void(const std::function<void(const std::string&)>&)>& produce,
    std::optional<std::pair<int, int>> rawSize = std::nullopt);

////////////////////////////////////////////////////////////
/// @brief Loads registered layers on demand, otherwise streams complete PNGs one at a time.
///
/// Packed pixels live under LogsDirectory/Temporary only while active consumers need them.
/// Retained body/header PNGs and manifests remain available after the rendering invocation.
///
/// @param frames Frame identifiers in playback order; registered identifiers resolve to layer pairs.
/// @param prefix Output path prefix, without the generated artifact extension.
/// @param cache Optional layer registry and shared active-pixel cache.
/// @throws std::runtime_error If a frame file cannot be read completely or a composed frame's dimensions differ from
///         the first frame's.
////////////////////////////////////////////////////////////
void EncodeAnimation(
    const std::vector<std::filesystem::path>& frames,
    const std::filesystem::path& prefix,
    PlotFrameCache* cache);

////////////////////////////////////////////////////////////
/// @brief Registers decoder layer pairs without decoding or materializing complete animation PNGs.
///
/// Owned registrations are published before waiting on other records, preventing cache dependency
/// cycles. Actual pixel loading and composition are deferred until animation encoding.
///
/// @param layers Ordered body/header PNG pairs.
/// @param cache Shared frame cache for reuse during this rendering invocation.
/// @return Virtual frame identifiers in input order, resolved through the cache's layer registry.
////////////////////////////////////////////////////////////
std::vector<std::filesystem::path> ComposeSharedFrames(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& layers,
    PlotFrameCache& cache);

////////////////////////////////////////////////////////////
/// @brief Renders shared topology bodies and cycle labels without writing complete animation PNGs.
///
/// @param frames Ordered output paths and drawing bodies, resolved to shared frame paths.
/// @param preamble Rendering setup that affects the visible artwork.
/// @param overview Static topology overview drawing.
/// @param cache Shared frame cache for reuse during this rendering invocation.
/// @param directory Destination directory for generated artifacts.
/// @param extension Requested static image extension.
/// @throws std::runtime_error If a layer source cannot be written or retained.
////////////////////////////////////////////////////////////
void RenderTopologyLayers(
    std::vector<std::pair<std::filesystem::path, std::string>>& frames,
    const std::string& preamble,
    const std::string& overview,
    PlotFrameCache& cache,
    const std::filesystem::path& directory,
    const std::string& extension);

////////////////////////////////////////////////////////////
/// @brief Renders topology and its complete cycle/substep timeline.
///
/// @param description Encoding geometry and concrete circuit identity.
/// @param trace Recorded execution, measurements, and decoder diagnostics.
/// @param directory Destination directory for generated artifacts.
/// @param caption Provenance text retained with the generated figure.
/// @param extension Requested static image extension.
/// @param darkMode Whether to use the dark rendering theme.
/// @param cache Shared frame cache for reuse during this rendering invocation.
/// @throws std::runtime_error If the plot source, replay source, frame table or animation manifest cannot be written,
///         or a frame path contains a line break.
////////////////////////////////////////////////////////////
void RenderTopology(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension,
    bool darkMode,
    PlotFrameCache* cache = nullptr);

////////////////////////////////////////////////////////////
/// @brief Renders detector space-time, selected graph paths, and separately marked injected faults.
///
/// Detector positions are centroids of their measurement supports. Encoding-resolved execution
/// cycles are used when available; otherwise fault overlays are omitted.
/// Plot edge labels are edge identifiers (E1, E2, ...); each edge's possible physical causes are listed in the
/// `_edges.tsv` table written beside the figure, since the sampled fault need not be uniquely identifiable.
///
/// @param description Encoding geometry and concrete circuit identity.
/// @param trace Recorded execution, measurements, and decoder diagnostics.
/// @param directory Destination directory for generated artifacts.
/// @param caption Provenance text retained with the generated figure.
/// @param extension Requested static image extension.
/// @param darkMode Whether to use the dark rendering theme.
/// @param cache Shared frame cache for reuse during this rendering invocation.
/// @throws std::runtime_error If a node table, edge table, plot source or shared decoding source cannot be written or
///         retained, an edge names an invalid detector, a retained source lacks its decoder frame, or a frame path
///         contains a carriage return, line feed or tab.
////////////////////////////////////////////////////////////
void RenderDecodingGraph(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension,
    bool darkMode,
    PlotFrameCache* cache);

////////////////////////////////////////////////////////////
/// @brief Shows native check history beside physical recovery marginals without constructing a matching graph.
///
/// @param description Encoding geometry and concrete circuit identity.
/// @param diagnostic Recorded syndrome and recovery diagnostics.
/// @param prefix Output path prefix, without the generated artifact extension.
/// @param title Visible figure title.
/// @param extension Requested static image extension.
/// @param darkMode Whether to use the dark rendering theme.
/// @throws std::runtime_error If the diagnostic tables or plot source cannot be written.
////////////////////////////////////////////////////////////
void RenderNativeSyndromes(
    const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic,
    const std::filesystem::path& prefix,
    const std::string& title,
    const std::string& extension,
    bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Renders decoder-specific static figures and optional shared frame animations for one trace.
///
/// @param description Encoding geometry and concrete circuit identity.
/// @param trace Recorded execution, measurements, and decoder diagnostics.
/// @param directory Destination directory for generated artifacts.
/// @param caption Provenance text retained with the generated figure.
/// @param extension Requested static image extension.
/// @param darkMode Whether to use the dark rendering theme.
/// @param cache Shared frame cache for reuse during this rendering invocation.
/// @throws std::runtime_error If the prediction table or detector plot batch cannot be written, a decoder edge spans
///         different check families, or a batched detector plot is missing or empty.
////////////////////////////////////////////////////////////
void RenderDecoderDiagnosticsImpl(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::filesystem::path& directory,
    const std::string& caption,
    const std::string& extension,
    bool darkMode,
    PlotFrameCache* cache);

////////////////////////////////////////////////////////////
/// @brief Builds trace provenance shared by standalone and batched renderers.
///
/// @param description Encoding geometry and concrete circuit identity.
/// @param trace Recorded execution, measurements, and decoder diagnostics.
/// @param source Saved-record provenance label.
/// @param occurrences Number of records sharing this trajectory.
/// @param repetitions Total selected repetitions represented by the bundle.
/// @return Formatted trace provenance caption.
////////////////////////////////////////////////////////////
std::string TraceCaption(
    const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace,
    const std::string& source,
    std::size_t occurrences = 1,
    std::size_t repetitions = 1);

////////////////////////////////////////////////////////////
/// @brief Requires every non-generic detector of each rendered decoder to have a resolved execution cycle.
///
/// Called before PDF and animation generation. Decoders absent from a nonempty expectation map are skipped, and
/// detectors of the generic family need no cycle.
///
/// @param trace Recorded execution, measurements, and decoder diagnostics.
/// @throws std::runtime_error If a non-generic detector of a rendered decoder has no resolved measurement cycle; the
///         message names the first such detector row.
////////////////////////////////////////////////////////////
void ValidateDetectorCycles(const CircuitExecutionTrace& trace);

////////////////////////////////////////////////////////////
/// @brief Detects accidental index corruption independently of source-file freshness.
///
/// Applies one FNV-1a (Fowler-Noll-Vo) step, starting from FNV1A_64_OFFSET_BASIS, to each whole 64-bit offset and
/// count in order rather than to each byte.
///
/// @param frames Frame offsets and record counts to checksum.
/// @return Checksum covering the frame index contents.
////////////////////////////////////////////////////////////
std::uint64_t CircuitDiagramRecordsIndexChecksum(const CircuitDiagramRecordsFrameIndex& frames);

////////////////////////////////////////////////////////////
/// @brief Reads one fully validated frame, converting rejected attempts to replay records.
///
/// @param input Binary stream positioned at the frame.
/// @param rejected Whether the source contains rejected trial records.
/// @param selected Optional record indices within the frame; null selects all records.
/// @param recordCount Optional destination for the full frame record count.
/// @return Selected replay records decoded from the frame.
/// @throws std::runtime_error If the frame cannot be read from @p input.
////////////////////////////////////////////////////////////
std::vector<TrialData> CircuitDiagramRecordsReadFrame(
    std::istream& input,
    bool rejected,
    const std::vector<std::size_t>* selected = nullptr,
    std::size_t* recordCount = nullptr);

////////////////////////////////////////////////////////////
/// @brief Loads a matching, structurally consistent sidecar; invalid caches are ignored.
///
/// @param path Sidecar index to load.
/// @param size Current source-file size in bytes.
/// @param stamp Source modification timestamp used to validate the index.
/// @param rejected Whether the source contains rejected trial records.
/// @param frames Destination for the validated frame index.
/// @return True when the sidecar matches the source and passes structural checks.
////////////////////////////////////////////////////////////
bool CircuitDiagramRecordsLoadIndex(
    const std::filesystem::path& path,
    std::uint64_t size,
    std::int64_t stamp,
    bool rejected,
    CircuitDiagramRecordsFrameIndex& frames);

////////////////////////////////////////////////////////////
/// @brief Publishes a complete sidecar atomically; inability to cache never changes selection.
///
/// @param path Sidecar index destination.
/// @param size Source-file size in bytes.
/// @param stamp Source modification timestamp used to validate the index.
/// @param rejected Whether the source contains rejected trial records.
/// @param frames Complete frame index to serialize.
////////////////////////////////////////////////////////////
void CircuitDiagramRecordsSaveIndex(
    const std::filesystem::path& path,
    std::uint64_t size,
    std::int64_t stamp,
    bool rejected,
    const CircuitDiagramRecordsFrameIndex& frames);

////////////////////////////////////////////////////////////
/// @brief Creates each output ancestor once per context, avoiding repeated recursive status checks.
///
/// @param path Output directory whose missing ancestors are created.
/// @param created Context-local set of directories already created, updated on success.
////////////////////////////////////////////////////////////
void CreateOutputDirectory(const std::filesystem::path& path, std::set<std::filesystem::path>& created);

////////////////////////////////////////////////////////////
/// @brief Lists saved strengths and sampled strata, or the direct-backend record group.
///
/// A stratum is listed only when the committed part of its accepted-trial file, or for sampled strata of its
/// rejected-configuration file, is nonempty (GetCommittedStoredTrialLengths()); strata whose files cannot be read are
/// left out.
///
/// @param directory Saved experiment context directory.
/// @param backend Simulator identifier used to distinguish direct and sampled records.
/// @return Available fault-count strata grouped by saved noise strength.
////////////////////////////////////////////////////////////
std::map<double, std::set<std::size_t>> DiagramStrata(
    const std::filesystem::path& directory,
    const std::string& backend);

////////////////////////////////////////////////////////////
/// @brief Reports a rendering step and its wall time without interleaving parallel log lines.
///
/// @param directory Destination directory for generated artifacts.
/// @param step Human-readable rendering phase name.
/// @param action Operation to execute and time.
////////////////////////////////////////////////////////////
template <typename Action>
static void RenderTimedStep(const std::filesystem::path& directory, const char* step, Action action) {
  const auto start = std::chrono::steady_clock::now();
  if (!Quiet()) {
    std::osyncstream(std::cout) << "CircuitDiagrams: starting " << step << " | " << directory.string() << std::endl;
  }
  action();
  if (!Quiet()) {
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::osyncstream(std::cout) << "CircuitDiagrams: finished " << step << " in " << seconds << " s | "
                                << directory.string() << std::endl;
  }
}

////////////////////////////////////////////////////////////
/// @brief Executes independent rendering jobs in parallel and propagates errors after joining.
///
/// @param count Number of independent indexed jobs.
/// @param action Callable receiving each job index.
////////////////////////////////////////////////////////////
template <typename Action>
static void RenderParallel(std::size_t count, Action action) {
  std::vector<std::size_t> indices(count);
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  std::vector<std::exception_ptr> errors(count);
  // par, not par_unseq: workers catch and store exceptions, which unsequenced execution does not permit.
  std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t i) {
    try {
      action(i);
    } catch (...) {
      errors[i] = std::current_exception();
    }
  });
  for (const auto& error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

#endif  // CIRCUIT_TRACE_HPP
