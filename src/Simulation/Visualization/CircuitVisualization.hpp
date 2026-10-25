////////////////////////////////////////////////////////////
/// @file CircuitVisualization.hpp
/// @brief Circuit diagram layout, shared artwork, and spacetime figure/model export.
///
/// Lays out conceptual and recorded circuits, builds reusable vector artwork,
/// and assembles paginated PDFs. Native composition handles supported drawing
/// commands while LaTeX renders symbols and complete fallback pages when needed.
/// Compiled spacetime boundaries share one display mesh for PDF/PNG figures and
/// self-contained USDA models, including ideal experiment endpoints.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_VISUALIZATION_HPP
#define CIRCUIT_VISUALIZATION_HPP

#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cairo-pdf.h>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <execution>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iosfwd>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <poppler.h>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <syncstream>
#include <unordered_map>
#include <utility>
#include <vector>

class Noise;
struct CircuitDiagramDescription;

////////////////////////////////////////////////////////////
/// @brief One boundary surface or twist worldline of a compiled spacetime schedule.
///
/// Coordinates are physical layout x/y and physical circuit cycle. X/Z name the
/// detection-event parity absorbed by the boundary independently of neighboring checks.
/// H denotes a domain wall; Y is a twist or ideal temporal Y face. P denotes a
/// joint fidelity projector. Physical coordinates are
/// retained here and normalized only when building the display mesh.
////////////////////////////////////////////////////////////
struct CircuitSpacetimeDefect {
    ////////////////////////////////////////////////////////////
    /// @brief X/Z boundary, H wall, Y twist/temporal face, or P joint projector.
    ////////////////////////////////////////////////////////////
    char type = 'X';

    ////////////////////////////////////////////////////////////
    /// @brief Ordered polygon vertices for surfaces or polyline vertices for twists.
    ////////////////////////////////////////////////////////////
    std::vector<std::array<double, 3>> vertices;

    ////////////////////////////////////////////////////////////
    /// @brief True for a preparation or measurement boundary; false selects a spatial side.
    ////////////////////////////////////////////////////////////
    bool temporal = false;

    ////////////////////////////////////////////////////////////
    /// @brief Compiler-supplied patch or operation annotation retained for diagnostics.
    ///
    /// The spacetime renderer does not draw per-face annotation text.
    ////////////////////////////////////////////////////////////
    std::string label;

    ////////////////////////////////////////////////////////////
    /// @brief Whether this surface belongs to ideal preparation or observation.
    ///
    /// Ideal faces are translucent; twist tubes remain opaque for visibility.
    /// Display metadata never changes execution.
    ////////////////////////////////////////////////////////////
    bool ideal = false;
};

////////////////////////////////////////////////////////////
/// @brief Rebuilds twist segments from the junctions of uncut X/Z boundary sheets.
///
/// Includes spatial/temporal junctions, partial shared edges and sloped transfers.
/// Derived Y segments are replaced; explicit bulk twists labeled "Y transition"
/// and projector/domain-wall faces are retained. An H wall's termination on a
/// boundary is not another twist. Call after adding endpoints, before windows.
/// This display-only operation does not alter the compiled circuit.
///
/// @param defects Convex boundary polygons in physical space/time coordinates.
////////////////////////////////////////////////////////////
void RebuildCircuitSpacetimeTwists(std::vector<CircuitSpacetimeDefect>& defects);

////////////////////////////////////////////////////////////
/// @brief Renders compiled spacetime boundaries without compiling or simulating a circuit.
///
/// Creates a vector PDF, matching PNG and self-contained USDA with opaque boundary faces,
/// display-only cutaway windows and dimensions along the volume edges. Hidden
/// twist segments remain occluded behind opaque faces and are visible through
/// windows or translucent ideal faces. Physical timing is preserved in normalized display
/// units; empty input creates no files. Called by visualization only.
///
/// @param description Experiment boundaries, normalization, identifiers and endpoint policies.
/// @param prefix Output path without extension; parent directory must exist.
/// @param darkMode Whether PDF/PNG use a dark background; USDA has no page background.
/// @throws std::invalid_argument If a defect has an unsupported type or invalid vertices.
/// @throws std::runtime_error If rendering or artifact publication fails.
////////////////////////////////////////////////////////////
void RenderCircuitSpacetime(
    const CircuitDiagramDescription& description,
    const std::filesystem::path& prefix,
    bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Camera-independent triangle shared by static and interactive exports.
///
/// Coordinates are divided by code distance; time is additionally divided by
/// the reference syndrome-round duration. Windows are real holes in the mesh.
////////////////////////////////////////////////////////////
struct CircuitSpacetimeTriangle {
    ////////////////////////////////////////////////////////////
    /// @brief Three normalized spatial/spatial/time vertices in winding order.
    ////////////////////////////////////////////////////////////
    std::array<std::array<double, 3>, 3> vertices;

    ////////////////////////////////////////////////////////////
    /// @brief Straight red, green, blue and opacity components in [0,1].
    ////////////////////////////////////////////////////////////
    std::array<double, 4> color;

    ////////////////////////////////////////////////////////////
    /// @brief Optional smooth vertex normals; all-zero entries select flat shading.
    ////////////////////////////////////////////////////////////
    std::array<std::array<double, 3>, 3> normals{};
};

////////////////////////////////////////////////////////////
/// @brief Builds windowed faces, perimeter outlines and twist tubes without a camera.
///
/// Windows use equal perpendicular insets in distance-normalized model space,
/// including on sloped faces. Narrow faces remain solid. Purple twist tubes are
/// wider than ordinary perimeter outlines in both figure and native-model export.
/// Circular twist tubes meet at same-radius spherical joins, including across
/// separate defect records; native exports interpolate their radial normals.
/// Twist tubes stay opaque even in ideal intervals, so translucent faces can
/// reveal them without transparent-mesh sorting artifacts in native viewers.
///
/// @param description Physical boundaries and normalization metadata.
/// @return Shared normalized triangles, or an empty vector for empty geometry.
/// @throws std::invalid_argument If normalization, defect types or vertices are invalid.
////////////////////////////////////////////////////////////
std::vector<CircuitSpacetimeTriangle> BuildCircuitSpacetimeMesh(const CircuitDiagramDescription& description);

////////////////////////////////////////////////////////////
/// @brief Splits intersecting triangles and orders them back to front for vector drawing.
///
/// Binary space partitioning handles crossing faces that centroid sorting cannot.
/// Coplanar input order is retained and degenerate triangles are omitted.
///
/// @param mesh Camera-independent triangles.
/// @param viewDirection Direction toward the orthographic viewer.
/// @return Ordered and potentially split triangles, retaining their colors.
////////////////////////////////////////////////////////////
std::vector<CircuitSpacetimeTriangle> GetCircuitSpacetimeDrawOrder(
    const std::vector<CircuitSpacetimeTriangle>& mesh,
    const std::array<double, 3>& viewDirection);

////////////////////////////////////////////////////////////
/// @brief Publishes self-contained USDA with standard preview materials and ideal opacity.
///
/// No USD library, external textures or browser is required. X/Y are spatial;
/// Z is normalized time. Diagnostic notes are stored as metadata and omitted from model labels.
///
/// @param description Experiment identifiers, endpoint policies and diagnostic metadata.
/// @param mesh Shared camera-independent triangles.
/// @param path Destination USDA file.
////////////////////////////////////////////////////////////
void WriteCircuitSpacetimeUsd(
    const CircuitDiagramDescription& description,
    const std::vector<CircuitSpacetimeTriangle>& mesh,
    const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief One column of LaTeX cell strings in a Quantikz matrix; one entry per wire row.
////////////////////////////////////////////////////////////
using Column = std::vector<std::string>;

////////////////////////////////////////////////////////////
/// @brief Owns imported PDF documents for the duration of a rendering job.
////////////////////////////////////////////////////////////
using NativeCircuitPdfDocument = std::unique_ptr<PopplerDocument, decltype(&g_object_unref)>;

////////////////////////////////////////////////////////////
/// @brief Owns vector artwork and output surfaces without sharing mutable drawing state.
////////////////////////////////////////////////////////////
using NativeCircuitPdfSurface = std::unique_ptr<cairo_surface_t, decltype(&cairo_surface_destroy)>;

////////////////////////////////////////////////////////////
/// @brief Owns one drawing context.
////////////////////////////////////////////////////////////
using NativeCircuitPdfContext = std::unique_ptr<cairo_t, decltype(&cairo_destroy)>;

////////////////////////////////////////////////////////////
/// @brief Immutable atlas bytes and TeX measurements shared by cached artwork.
///
/// Sharing bytes keeps Cairo drawing state job-local.
////////////////////////////////////////////////////////////
struct NativeCircuitPdfAtlas {
    ////////////////////////////////////////////////////////////
    /// @brief Complete vector PDF, independent of temporary files.
    ////////////////////////////////////////////////////////////
    std::string pdf;

    ////////////////////////////////////////////////////////////
    /// @brief Measured TeX dimensions and anchors.
    ////////////////////////////////////////////////////////////
    std::map<std::string, double> metrics;
};

////////////////////////////////////////////////////////////
/// @brief Identifies a symbol or complete fallback page within a shared atlas.
////////////////////////////////////////////////////////////
struct NativeCircuitPdfCachedArtwork {
    ////////////////////////////////////////////////////////////
    /// @brief Owns the artwork until all users finish.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const NativeCircuitPdfAtlas> atlas;

    ////////////////////////////////////////////////////////////
    /// @brief Symbol identifier for metrics; unused for complete pages.
    ////////////////////////////////////////////////////////////
    std::size_t id;

    ////////////////////////////////////////////////////////////
    /// @brief Zero-based artwork page.
    ////////////////////////////////////////////////////////////
    std::size_t page;
};

////////////////////////////////////////////////////////////
/// @enum CircuitDiagramMode
/// @brief Diagram mode for ExportCircuitDiagram.
////////////////////////////////////////////////////////////
enum class CircuitDiagramMode {
  ////////////////////////////////////////////////////////////
  /// Draw the encoded circuit with optional conceptual noise-site annotations.
  ////////////////////////////////////////////////////////////
  Conceptual,

  ////////////////////////////////////////////////////////////
  /// Draw supplied circuit batches and inserted faults, without measurement outcomes or conditional recovery.
  ////////////////////////////////////////////////////////////
  FaultTrial
};

////////////////////////////////////////////////////////////
/// @struct ConceptualNoiseSite
/// @brief One placement-aware conceptual noise annotation.
////////////////////////////////////////////////////////////
struct ConceptualNoiseSite {
    ////////////////////////////////////////////////////////////
    /// @brief Localized circuit location.
    ////////////////////////////////////////////////////////////
    CircuitLocation location;

    ////////////////////////////////////////////////////////////
    /// @brief Label rendered inside the noise box.
    ////////////////////////////////////////////////////////////
    std::string label;

    ////////////////////////////////////////////////////////////
    /// @brief Resolved placement relative to the ideal operation.
    ////////////////////////////////////////////////////////////
    NoisePlacement placement = NoisePlacement::after;
};

////////////////////////////////////////////////////////////
/// @brief Parameters for ExportCircuitDiagram; callers supply output path(s).
///
/// Bundles the circuit data, export mode, optional fault sample, and conceptual
/// noise labels needed to render a standalone Quantikz diagram.
////////////////////////////////////////////////////////////
struct CircuitDiagramExportParams {
    ////////////////////////////////////////////////////////////
    /// @brief Destination `.tex` file.
    ////////////////////////////////////////////////////////////
    std::filesystem::path outputTex;

    ////////////////////////////////////////////////////////////
    /// @brief Diagram rendering mode.
    ////////////////////////////////////////////////////////////
    CircuitDiagramMode mode = CircuitDiagramMode::Conceptual;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to run `pdflatex` after writing the `.tex` file.
    ////////////////////////////////////////////////////////////
    bool tryCompilePdf = true;

    ////////////////////////////////////////////////////////////
    /// @brief Whether figures use black backgrounds and light neutral foregrounds.
    ///
    /// Colored series and highlights retain their colors; defaults to false.
    ////////////////////////////////////////////////////////////
    bool darkMode = false;

    ////////////////////////////////////////////////////////////
    /// @brief Encoded circuit batches, matching `EncodingBase::encodedCircuit`.
    ////////////////////////////////////////////////////////////
    const std::vector<std::vector<CircuitLayout>>* encodedCircuit = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered first arguments passed to successive simulator `Evolve` calls.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<CircuitLayout>> evolveBatches;

    ////////////////////////////////////////////////////////////
    /// @brief Fault map used when rendering one sampled trial.
    ////////////////////////////////////////////////////////////
    const SampledFaultConfiguration* faultConfiguration = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Encoded localization schedule used for fault-trial labels.
    ////////////////////////////////////////////////////////////
    const std::vector<std::pair<CircuitLocation, uint8_t>>* encodedLocalizedSchedule = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Optional conceptual noise labels keyed by circuit location.
    ////////////////////////////////////////////////////////////
    std::vector<ConceptualNoiseSite> conceptualNoiseSites;
};

////////////////////////////////////////////////////////////
/// @brief Strict weak ordering for diagram wire rows: higher-dimensional coordinates first,
///        then ascending coordinate values compared from the rightmost index to the leftmost.
///
/// Used as the ordering predicate for the wire map so diagram exports remain
/// deterministic across runs.
////////////////////////////////////////////////////////////
struct QubitWireOrderLess {
    ////////////////////////////////////////////////////////////
    /// @brief Compares two qubit coordinates for wire-row ordering.
    ///
    /// @param a Left-hand coordinate.
    /// @param b Right-hand coordinate.
    /// @return True if @p a should appear before @p b.
    ////////////////////////////////////////////////////////////
    bool operator()(const QubitCoordinates& a, const QubitCoordinates& b) const;
};

////////////////////////////////////////////////////////////
/// @brief Resolved placement of an ideal-circuit gate within one Quantikz matrix column.
///
/// Two-qubit gates record both wire rows in `rowA`/`rowB`; single-qubit gates set both to
/// the same wire. `spanMin`/`spanMax` capture the inclusive vertical span used during column
/// packing to detect crossing controls/targets.
////////////////////////////////////////////////////////////
struct IdealPlacedOperation {
    ////////////////////////////////////////////////////////////
    /// @brief Operation label to render in the cell.
    ////////////////////////////////////////////////////////////
    std::string op;

    ////////////////////////////////////////////////////////////
    /// @brief First wire row occupied by the operation.
    ////////////////////////////////////////////////////////////
    std::size_t rowA = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Second wire row for two-qubit operations, or `rowA` for one-qubit operations.
    ////////////////////////////////////////////////////////////
    std::size_t rowB = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum occupied wire row in the operation's vertical span.
    ////////////////////////////////////////////////////////////
    std::size_t spanMin = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum occupied wire row in the operation's vertical span.
    ////////////////////////////////////////////////////////////
    std::size_t spanMax = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the operation spans two qubits.
    ////////////////////////////////////////////////////////////
    bool isTwoQubit = false;
};

////////////////////////////////////////////////////////////
/// @brief Builds placement-aware conceptual noise annotations.
///
/// Channel indices are shown only when the localized circuit uses multiple
/// channels. Relative-strength annotations are shown only when localized
/// multipliers differ and the noise uses relative physical-metric values.
///
/// @param noise Initialized noise and localization metadata.
/// @return Conceptual noise sites ready for diagram export.
/// @throws std::runtime_error If localized schedule and multiplier metadata have different sizes.
////////////////////////////////////////////////////////////
std::vector<ConceptualNoiseSite> BuildConceptualNoiseSites(const Noise& noise);

////////////////////////////////////////////////////////////
/// @brief Builds ordered Evolve batch list for ErrorCorrectionCodeBase style runs.
///
/// @param encoded Full encoded circuit for one unique layout index.
/// @param noisyObservables Whether the last segment is observable-only Evolve.
/// @return All encoded segments in their original order, with parallel layouts retained.
////////////////////////////////////////////////////////////
std::vector<std::vector<CircuitLayout>> BuildEvolveBatchesErrorCorrectionCodeBase(
    const std::vector<std::vector<CircuitLayout>>& encoded,
    bool noisyObservables);

////////////////////////////////////////////////////////////
/// @brief Builds ordered Evolve batch list for None encoding (first parallel layout per segment).
///
/// @param encoded Full encoded circuit for one unique layout index.
/// @param noisyInitalization Whether the first segment is noisy initialization.
/// @param noisyObservables Whether the last segment is noisy observables.
/// @return Vector of single-layout batches as in None::Run.
////////////////////////////////////////////////////////////
std::vector<std::vector<CircuitLayout>> BuildEvolveBatchesNone(
    const std::vector<std::vector<CircuitLayout>>& encoded,
    bool noisyInitalization,
    bool noisyObservables);

////////////////////////////////////////////////////////////
/// @brief Nominal CliNR Evolve batches (init + per-round bell/clifford/stab/tele/swap), no correction replay.
///
/// Matches the main-line block order, omitting rejection retries, conditional corrections,
/// and trailing observable blocks. Each consumed segment must contain a layout.
///
/// @param encoded Full encoded circuit for one unique layout index.
/// @param noisyInitalization Whether the first block is initialization.
/// @param numSubcircuits Number of CliNR subcircuit rounds.
/// @param swapCircuit Swap circuit appended after each round (same as encodedSwapCircuits entry).
/// @return Ordered Evolve batch list.
////////////////////////////////////////////////////////////
std::vector<std::vector<CircuitLayout>> BuildEvolveBatchesCliNR(
    const std::vector<std::vector<CircuitLayout>>& encoded,
    bool noisyInitalization,
    std::size_t numSubcircuits,
    const CircuitLayout& swapCircuit);

////////////////////////////////////////////////////////////
/// @brief Writes a standalone Quantikz LaTeX file and optionally compiles to PDF.
///
/// Caller supplies outputTex; no RESULTS_PATH or LOGGING_PATH logic here.
/// FaultTrial mode exports whenever the caller supplies valid parameters (not gated on Verbose()).
/// Supplied layouts and faults contain no measurement outcomes; use RenderCircuitTrace() for recorded execution.
/// Returns without writing if the encoded-circuit pointer is null, no batches/wires are
/// available, or the output stream cannot be opened. Fault-trial mode requires explicit
/// evolve batches and a compatible localization schedule for any supplied faults.
///
/// @param params Export mode, paths, circuit data, fault map, and evolve batches.
////////////////////////////////////////////////////////////
void ExportCircuitDiagram(const CircuitDiagramExportParams& params);

////////////////////////////////////////////////////////////
/// @brief Escapes minimal LaTeX special characters in a label string.
///
/// @param s Raw label text (may contain LaTeX special characters).
/// @return Copy with a backslash prefixed to each recognized special character; this is
///         minimal label escaping with no general LaTeX sanitization.
////////////////////////////////////////////////////////////
std::string EscapeLatex(const std::string& s);

////////////////////////////////////////////////////////////
/// @brief Formats qubit coordinates as a parenthesized, comma-separated wire label.
///
/// @param q Coordinate tuple identifying a wire.
/// @return LaTeX math-mode string such as `$(1,2)$`.
////////////////////////////////////////////////////////////
std::string QubitLabel(const QubitCoordinates& q);

////////////////////////////////////////////////////////////
/// @brief Collects all qubit coordinates referenced in evolve batches, ordered for diagram rows.
///
/// @param batches Ordered list of Evolve argument batches.
/// @return Unique qubit coordinates ordered by `QubitWireOrderLess` (top-to-bottom in the diagram).
////////////////////////////////////////////////////////////
std::vector<QubitCoordinates> CollectSortedQubits(const std::vector<std::vector<CircuitLayout>>& batches);

////////////////////////////////////////////////////////////
/// @brief Maps qubit coordinates to row index in the diagram.
///
/// @param sorted Wires in display order.
/// @return Lookup from qubit coordinates to zero-based diagram row.
////////////////////////////////////////////////////////////
std::map<QubitCoordinates, std::size_t> WireRowMap(const std::vector<QubitCoordinates>& sorted);

////////////////////////////////////////////////////////////
/// @brief Merges instruction cycles at depth `depth` across parallel layouts in one batch.
///
/// @param batch Parallel layouts that share a single Evolve invocation.
/// @param depth Cycle index within each layout to merge.
/// @return Aggregated cycle whose qubit lists concatenate matching ops across layouts.
////////////////////////////////////////////////////////////
InstructionCycle MergeAtDepth(const std::vector<CircuitLayout>& batch, std::size_t depth);

////////////////////////////////////////////////////////////
/// @brief Maximum depth across layouts in a batch.
///
/// @param batch Parallel layouts in one Evolve invocation.
/// @return Largest `layout.size()` across `batch` (0 when empty).
////////////////////////////////////////////////////////////
std::size_t MaxDepth(const std::vector<CircuitLayout>& batch);

////////////////////////////////////////////////////////////
/// @brief Estimates visible label characters by stripping basic LaTeX command syntax.
///
/// Used to size Quantikz nodes proportionally to their rendered text width. LaTeX commands
/// (`\foo`), grouping braces, and sub/superscript markers do not count toward visible width.
///
/// @param s LaTeX label content (math-mode body).
/// @return Approximate count of visible characters (always at least 1).
////////////////////////////////////////////////////////////
int ApproximateVisibleLatexChars(const std::string& s);

////////////////////////////////////////////////////////////
/// @brief Builds Quantikz `\gate` prefix with data-driven width to prevent text overflow.
///
/// @param label Visible LaTeX label whose text width informs the cell width.
/// @param styleName Optional Quantikz style name (empty leaves the default style).
/// @param baseWidthEm Minimum cell width in `em` units.
/// @param heightEm Cell height in `em` units.
/// @return The opening `\gate[...][w em][h em]` token (caller appends the body).
////////////////////////////////////////////////////////////
std::string GatePrefixWithAdaptiveWidth(
    const std::string& label,
    const std::string& styleName,
    double baseWidthEm,
    double heightEm);

////////////////////////////////////////////////////////////
/// @brief Returns the math-mode body used to render an ideal gate name (escaped where needed).
///
/// @param op Operation name from the circuit cycle (e.g. `"H"`, `"CNOT"`, `"Mx"`).
/// @return LaTeX body suitable to wrap inside a Quantikz `\gate{...}`.
////////////////////////////////////////////////////////////
std::string IdealGateBody(const std::string& op);

////////////////////////////////////////////////////////////
/// @brief Builds one diagram column of fault operations for a given noisy index and slot.
///
/// @param noisyIdx Accumulated cycle index across the supplied evolve batches.
/// @param slot 0 for before-cycle faults; any other value selects after-cycle faults.
/// @param faults Sampled fault configuration to render.
/// @param encodedLocalizedSchedule Localization schedule used to recover operation locations;
///        stored schedule and label indices must be valid.
/// @param wireRow Lookup from qubit coordinates to diagram row.
/// @param numWires Number of wires in the diagram (column height).
/// @return One Quantikz column populated with fault gate cells; quiet wires elsewhere.
////////////////////////////////////////////////////////////
Column MakeFaultColumn(
    std::uint64_t noisyIdx,
    int slot,
    const SampledFaultConfiguration& faults,
    const std::vector<std::pair<CircuitLocation, uint8_t>>& encodedLocalizedSchedule,
    const std::map<QubitCoordinates, std::size_t>& wireRow,
    std::size_t numWires);

////////////////////////////////////////////////////////////
/// @brief Resolves an `InstructionCycle` into placement-ready `IdealPlacedOperation` records.
///
/// Two-qubit operations are split into pairs and skipped when either endpoint is missing
/// from `wireRow`. Operations are emitted in deterministic op-name order.
///
/// @param cycle Single circuit cycle (op -> qubit list).
/// @param wireRow Lookup from qubit coordinates to diagram row.
/// @return Flat list of placements; empty when the cycle is empty or all qubits are unmapped.
////////////////////////////////////////////////////////////
std::vector<IdealPlacedOperation> FlattenCycleOperations(
    const InstructionCycle& cycle,
    const std::map<QubitCoordinates, std::size_t>& wireRow);

////////////////////////////////////////////////////////////
/// @brief True when inclusive ranges `[loA,hiA]` and `[loB,hiB]` overlap.
///
/// @param loA Low bound of range A.
/// @param hiA High bound of range A.
/// @param loB Low bound of range B.
/// @param hiB High bound of range B.
/// @return True when the two inclusive integer ranges share at least one value.
////////////////////////////////////////////////////////////
bool OverlapsRange(std::size_t loA, std::size_t hiA, std::size_t loB, std::size_t hiB);

////////////////////////////////////////////////////////////
/// @brief Determines whether `gate` can be placed in a partially packed column without conflict.
///
/// Conflict rules: rows already occupied are unavailable; two-qubit spans must not overlap;
/// a single-qubit gate cannot land inside another two-qubit span (and vice versa).
///
/// @param gate Candidate placement.
/// @param columnOps Existing placements in the column under consideration.
/// @param occupiedRows Bitmap (size = numWires) of rows already used in this column.
/// @return True when `gate` may be added without disturbing existing entries.
////////////////////////////////////////////////////////////
bool CanPlaceWithoutConflict(
    const IdealPlacedOperation& gate,
    const std::vector<IdealPlacedOperation>& columnOps,
    const std::vector<char>& occupiedRows);

////////////////////////////////////////////////////////////
/// @brief Renders a packed list of placements into one Quantikz matrix column.
///
/// Recognises CNOT/CX, SWAP, CY, CZ as connector-bearing gates; falls back to labelled boxes
/// for other two-qubit ops. Single-qubit gates render as labelled boxes on `rowA`.
///
/// @param columnOps Placements to render in this column (pre-checked for conflicts).
/// @param numWires Number of wires (column height).
/// @return One column of Quantikz cell strings (`\qw ` on unused rows).
////////////////////////////////////////////////////////////
Column RenderIdealColumn(const std::vector<IdealPlacedOperation>& columnOps, std::size_t numWires);

////////////////////////////////////////////////////////////
/// @brief Greedy-packs the gates of one cycle into one or more matrix columns.
///
/// Each gate goes into the first existing column that has no conflict; otherwise a new column
/// opens. Empty cycles yield a single quiet-wire column so timeline indexing stays aligned.
///
/// @param cycle Single circuit cycle (op -> qubit list).
/// @param wireRow Lookup from qubit coordinates to diagram row.
/// @param numWires Number of wires (column height).
/// @return One or more rendered Quantikz columns covering the cycle.
////////////////////////////////////////////////////////////
std::vector<Column> MakeIdealColumns(
    const InstructionCycle& cycle,
    const std::map<QubitCoordinates, std::size_t>& wireRow,
    std::size_t numWires);

////////////////////////////////////////////////////////////
/// @brief Builds one column with conceptual noise as zig-zag-outlined operator gates,
///        filtered by resolved placement.
///
/// @param globalTime Diagram timestep being rendered (matches `CircuitLocation::cycleIndex`).
/// @param sites Conceptual noise sites accumulated across the run.
/// @param wireRow Lookup from qubit coordinates to diagram row.
/// @param numWires Number of wires (column height).
/// @param placement Placement to include in the generated column.
/// @return One Quantikz column with `fsnoisechannel` cells where matching sites apply.
////////////////////////////////////////////////////////////
Column MakeConceptualNoiseColumn(
    std::uint64_t globalTime,
    const std::vector<ConceptualNoiseSite>& sites,
    const std::map<QubitCoordinates, std::size_t>& wireRow,
    std::size_t numWires,
    NoisePlacement placement);

////////////////////////////////////////////////////////////
/// @brief True if the column places a conceptual noise (`fsnoisechannel`) gate; plain wire returns false.
///
/// @param col Column to inspect.
/// @return True when at least one cell embeds the `fsnoisechannel` style marker.
////////////////////////////////////////////////////////////
bool ColumnHasConceptualNoise(const Column& col);

////////////////////////////////////////////////////////////
/// @brief True when every cell is a plain quantum wire (no gates, faults, or noise).
///
/// @param col Column to inspect.
/// @return True iff every entry equals the literal `\qw ` cell.
////////////////////////////////////////////////////////////
bool ColumnIsQuietWireOnly(const Column& col);

////////////////////////////////////////////////////////////
/// @brief Appends official Quantikz `\slice` on the given column's top wire (must be followed by another matrix
/// column).
///
/// @param sliceColumn Nonempty column to mutate, typically the final ideal/noise/fault column of a timestep.
/// @param sliceLabelAfterTimestep Unused; the appended slice has no label.
////////////////////////////////////////////////////////////
void AppendSliceToColumn(Column& sliceColumn, std::uint64_t sliceLabelAfterTimestep);

////////////////////////////////////////////////////////////
/// @brief Compiles TeX in logging-directory scratch and publishes a successful PDF.
///
/// Invokes pdflatex twice, resolving input assets from the source directory.
/// Failed compilation retains its diagnostic log beside the source; scratch files are removed.
///
/// @param texPath Path to the standalone `.tex` file to compile.
/// @return 0 when a fresh PDF was successfully compiled and published; non-zero otherwise.
////////////////////////////////////////////////////////////
int TryPdflatex(const std::filesystem::path& texPath);

////////////////////////////////////////////////////////////
/// @brief Canonicalizes generated gate-node identifiers without changing page content or order.
///
/// Borrows page text only for this call, avoiding a copy of a slice in a larger batch.
///
/// @param page Complete generated TikZ page.
/// @return Source with matching (g<digits>q<digits>) names and anchor references renamed consistently.
////////////////////////////////////////////////////////////
std::string NormalizeCircuitPage(std::string_view page);

////////////////////////////////////////////////////////////
/// @brief Writes a standalone page batch, reusing TikZ artwork for repeated symbols.
///
/// Numeric circuit pages and generated classical-control routes use direct vector
/// placement. Pages containing scopes or unsupported syntax retain their TikZ source.
///
/// Page views borrow the caller's batch source, which must remain alive until this call returns.
///
/// @param out Destination TeX stream.
/// @param header Shared document preamble, including the document start.
/// @param pages Complete generated TikZ pictures in output order.
/// @return Number of pages using direct vector composition.
////////////////////////////////////////////////////////////
std::size_t WriteCircuitPdfBatch(
    std::ostream& out,
    const std::string& header,
    const std::vector<std::string_view>& pages);

////////////////////////////////////////////////////////////
/// @brief Compiles a symbol atlas and composes generated numeric pages natively.
///
/// Complex pages retain TikZ rendering. Renderer failures throw and prevent
/// publication of incomplete output. No simulation data is modified.
/// Outputs share a common width per diagram and a four-millimeter border.
/// With no outputs, writes the unbordered batch to pages.pdf instead.
///
/// @param directory Page batch directory containing pages.tex.
/// @param outputs Destination PDFs and zero-based batch page indices, in output order.
/// @param generated Optional in-memory copy of pages.tex, avoiding a filesystem round trip.
/// @param published Optional notification after each output PDF is atomically published.
/// @return False when the batch has no natively composable pages.
////////////////////////////////////////////////////////////
bool RenderNativeCircuitBatch(
    const std::filesystem::path& directory,
    const std::vector<std::pair<std::filesystem::path, std::vector<std::size_t>>>& outputs = {},
    const std::string& generated = {},
    const std::function<void(std::size_t)>& published = {});

////////////////////////////////////////////////////////////
/// @brief Matches PGF's fixed-point coordinate multiplication in TeX points.
///
/// These scaled-point basis lengths are TeX's 1.1cm and -0.95cm. A different
/// picture coordinate system is deliberately rejected by the fast path.
///
/// @param value Numeric coordinate in the generated TikZ coordinate system.
/// @param horizontal True selects the horizontal scale; false selects the vertical scale.
/// @return Converted coordinate in TeX points.
////////////////////////////////////////////////////////////
double CircuitPdfCoordinate(const std::string& value, bool horizontal);

////////////////////////////////////////////////////////////
/// @brief Emits PGF's fixed-step zigzag for the generated axis-aligned fault enclosure.
///
/// Integer scaled points preserve PGF's quarter/half-step positions and
/// continuous phase across corners, including the final center segment.
///
/// @param out Destination stream for generated drawing commands.
/// @param width Width in TeX points.
/// @param height Height in TeX points.
////////////////////////////////////////////////////////////
void CircuitPdfWriteFaultOutline(std::ostream& out, double width, double height);

////////////////////////////////////////////////////////////
/// @brief Translates generated numeric nodes, straight segments, and classical-control routes.
///
/// The original source remains the fallback for every unrecognized construct;
/// unknown scopes stay in TikZ. Named anchors and the recovery flowchart use exact TikZ artwork.
/// The source view borrows page text for this call without copying a batch slice.
///
/// @param source Borrowed generated TikZ page source.
/// @param symbols Shared symbol registry, extended for newly encountered artwork.
/// @return Native composition commands, or unchanged source for unsupported syntax.
////////////////////////////////////////////////////////////
std::string CircuitPdfComposePage(
    std::string_view source,
    std::map<std::pair<std::string, std::string>, std::size_t>& symbols);

////////////////////////////////////////////////////////////
/// @brief Quotes a renderer working directory for the shell.
///
/// @param path Working-directory path to quote.
/// @return Safely shell-quoted path.
////////////////////////////////////////////////////////////
std::string NativeCircuitPdfQuote(const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Reads generated artifacts in one request, avoiding many small external-drive reads.
///
/// @param path Artifact to read in full.
/// @return Complete file bytes.
////////////////////////////////////////////////////////////
std::string NativeCircuitPdfReadFile(const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Imports immutable atlas bytes into job-local PDF state.
///
/// @param contents Complete PDF document bytes.
/// @return Owned job-local Poppler document.
////////////////////////////////////////////////////////////
NativeCircuitPdfDocument NativeCircuitPdfOpenPdf(const std::string& contents);

////////////////////////////////////////////////////////////
/// @brief Imports one page as reusable vector drawing operations, preserving vector output.
///
/// @param document Source Poppler document.
/// @param index Zero-based page index.
/// @return Owned Cairo recording surface containing vector page artwork.
////////////////////////////////////////////////////////////
NativeCircuitPdfSurface NativeCircuitPdfArtwork(PopplerDocument* document, std::size_t index);

////////////////////////////////////////////////////////////
/// @brief Obtains a recording surface's logical page dimensions.
///
/// @param surface Cairo surface being inspected or written.
/// @return Recording-surface bounds in PDF points.
////////////////////////////////////////////////////////////
cairo_rectangle_t NativeCircuitPdfBounds(cairo_surface_t* surface);

////////////////////////////////////////////////////////////
/// @brief Draws the background and starts a correctly sized PDF page.
///
/// @param surface Cairo surface being inspected or written.
/// @param context Job-local Cairo drawing context.
/// @param width Width in TeX points.
/// @param height Height in TeX points.
/// @param dark Whether to use dark-theme colors.
////////////////////////////////////////////////////////////
void NativeCircuitPdfBeginPage(cairo_surface_t* surface, cairo_t* context, double width, double height, bool dark);

////////////////////////////////////////////////////////////
/// @brief Places transparent vector artwork without changing its scale.
///
/// @param context Job-local Cairo drawing context.
/// @param artwork Reusable transparent vector recording.
/// @param x Horizontal translation in PDF points.
/// @param y Vertical translation in PDF points.
////////////////////////////////////////////////////////////
void NativeCircuitPdfPaint(cairo_t* context, cairo_surface_t* artwork, double x, double y);

////////////////////////////////////////////////////////////
/// @brief Finalizes output and rejects write failures.
///
/// @param surface Cairo surface being inspected or written.
////////////////////////////////////////////////////////////
void NativeCircuitPdfFinish(cairo_surface_t* surface);

////////////////////////////////////////////////////////////
/// @brief Splits balanced arguments in the compositor's generated command syntax.
///
/// @param command Generated command with balanced brace-delimited arguments.
/// @return Arguments in source order, without their enclosing braces.
////////////////////////////////////////////////////////////
std::vector<std::string> NativeCircuitPdfArguments(const std::string& command);

////////////////////////////////////////////////////////////
/// @brief Evaluates the generated sums of TeX dimensions and measured symbol anchors.
///
/// This is deliberately not a general TeX evaluator. Unknown syntax is an error.
///
/// @param expression Generated dimension expression to evaluate.
/// @param metrics Measured symbol anchors and dimensions in TeX points.
/// @return Resolved dimension in TeX points.
////////////////////////////////////////////////////////////
double NativeCircuitPdfDimension(const std::string& expression, const std::map<std::string, double>& metrics);

////////////////////////////////////////////////////////////
/// @brief Resolves generated PDF coordinate expressions using the symbol atlas metrics.
///
/// @param text Generated path expression to resolve.
/// @param metrics Measured symbol anchors and dimensions in TeX points.
/// @return Path with measured dimension expressions replaced by numeric coordinates.
////////////////////////////////////////////////////////////
std::string NativeCircuitPdfResolvePath(std::string text, const std::map<std::string, double>& metrics);

////////////////////////////////////////////////////////////
/// @brief Strokes the restricted straight-line PDF paths emitted by the compositor.
///
/// @param context Job-local Cairo drawing context.
/// @param color Generated stroke-color identifier.
/// @param path Restricted straight-line PDF path commands.
/// @param dark Whether to use dark-theme colors.
////////////////////////////////////////////////////////////
void NativeCircuitPdfStroke(cairo_t* context, const std::string& color, std::string path, bool dark);

#endif  // CIRCUIT_VISUALIZATION_HPP
