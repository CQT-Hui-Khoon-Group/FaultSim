////////////////////////////////////////////////////////////
/// @file CircuitVisualization.hpp
/// @brief Circuit page composition, shared artwork, and spacetime figure/model export.
///
/// Builds conceptual noise labels and reusable vector artwork, and assembles
/// generated circuit pages into paginated Portable Document Format (PDF) files. Native composition handles
/// supported drawing commands while LaTeX renders symbols and complete fallback pages when needed.
/// Compiled spacetime boundaries share one display mesh for PDF and Portable Network Graphics (PNG) figures and
/// self-contained Universal Scene Description (USD) models in its text format (USDA),
/// including ideal experiment endpoints.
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
/// @brief Opening line of every generated circuit picture, without its line feed.
///
/// The direct compositor accepts only pages that start with this coordinate system.
////////////////////////////////////////////////////////////
inline const std::string CIRCUIT_PICTURE_START =
    "\\begin{tikzpicture}[x=1.1cm,y=-0.95cm,every node/.style={font=\\scriptsize,text=fsForeground},draw=fsForeground]";

////////////////////////////////////////////////////////////
/// @struct CircuitSpacetimeDefect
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
/// Red X and blue Z sheets mark the detection-event parity each boundary absorbs, independently of the adjacent
/// check's Pauli letter; magenta tubes follow twists and X/Z sheet junctions; yellow sheets mark H domain walls; a
/// gray cap is a joint fidelity projector with mixed local axes. Ideal preparation and readout faces are
/// translucent, while the memory body stays solid even under code-capacity noise. Ideal Y endpoints use diagonal
/// twist pairing, a half domain wall and a mixed X/Z cap within the recorded ideal interval. Edges are measured in
/// units of d spatially and d reference rounds temporally, one reference round being eight physical cycles. The
/// view summarizes compiled stages, not individual detector trajectories. Supported macOS versions open the USDA
/// model in Preview.
///
/// @param description Experiment boundaries, normalization, identifiers and endpoint policies.
/// @param prefix Output path without extension; missing parent directories are created.
/// @param darkMode Whether PDF/PNG use a dark background; USDA has no page background.
/// @throws std::invalid_argument If a defect has an unsupported type or invalid vertices.
/// @throws std::runtime_error If rendering or artifact publication fails.
////////////////////////////////////////////////////////////
void RenderCircuitSpacetime(
    const CircuitDiagramDescription& description,
    const std::filesystem::path& prefix,
    bool darkMode);

////////////////////////////////////////////////////////////
/// @struct CircuitSpacetimeTriangle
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
/// including on sloped faces. Narrow faces remain solid. Magenta twist tubes are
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
/// Binary space partitioning splits crossing faces so every fragment has a consistent back-to-front order.
/// Coplanar input order is retained and degenerate triangles are omitted.
///
/// @param mesh Camera-independent triangles.
/// @param viewDirection Direction toward the orthographic viewer.
/// @return Ordered and potentially split triangles, retaining their colors.
/// @throws std::invalid_argument If @p viewDirection is not finite or is zero, or a triangle is not finite.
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
/// @struct NativeCircuitPdfAtlas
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
/// @struct NativeCircuitPdfCachedArtwork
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
    NoisePlacement placement = NoisePlacement::AFTER;
};

////////////////////////////////////////////////////////////
/// @struct QubitWireOrderLess
/// @brief Strict weak ordering for diagram wire rows: higher-dimensional coordinates first,
///        then ascending coordinate values compared from the rightmost index to the leftmost.
///
/// Used as the ordering predicate for diagram wire sets so circuit pages remain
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
/// @brief Escapes minimal LaTeX special characters in a label string.
///
/// @param s Raw label text (may contain LaTeX special characters).
/// @return Copy with a backslash prefixed to each recognized special character; this is
///         minimal label escaping with no general LaTeX sanitization.
////////////////////////////////////////////////////////////
std::string EscapeLatex(const std::string& s);

////////////////////////////////////////////////////////////
/// @brief Maximum depth across layouts in a batch.
///
/// @param batch Parallel layouts in one Evolve invocation.
/// @return Largest `layout.size()` across `batch` (0 when empty).
////////////////////////////////////////////////////////////
std::size_t MaxDepth(const std::vector<CircuitLayout>& batch);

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
/// placement. Pages containing unknown scopes or unsupported syntax retain their TikZ source.
///
/// Page views borrow the caller's batch source, which must remain alive until this call returns.
///
/// @param out Destination TeX stream.
/// @param header Shared document preamble, including the document start.
/// @param pages Complete generated TikZ pictures in output order.
/// @return Number of pages using direct vector composition.
/// @throws std::invalid_argument If a page has a coordinate that matches the numeric syntax but is not a finite number.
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
/// @throws std::invalid_argument If an output lists no pages.
/// @throws std::runtime_error If pages.tex cannot be read, a symbol definition is incomplete or lacks its identifier,
///         a page uses an unknown symbol, an output names a missing page, the symbol atlas cannot be written or
///         compiled, an atlas measurement is not a number followed by pt, an output PDF cannot be published, or the
///         resolved measurements cannot be written.
////////////////////////////////////////////////////////////
bool RenderNativeCircuitBatch(
    const std::filesystem::path& directory,
    const std::vector<std::pair<std::filesystem::path, std::vector<std::size_t>>>& outputs = {},
    const std::string& generated = {},
    const std::function<void(std::size_t)>& published = {});

////////////////////////////////////////////////////////////
/// @brief Matches the fixed-point coordinate multiplication of the Portable Graphics Format (PGF) layer beneath TikZ
///        in TeX points.
///
/// These scaled-point basis lengths are TeX's 1.1cm and -0.95cm. A different
/// picture coordinate system is deliberately rejected by the fast path.
///
/// @param value Numeric coordinate in the generated TikZ coordinate system.
/// @param horizontal True selects the horizontal scale; false selects the vertical scale.
/// @return Converted coordinate in TeX points.
/// @throws std::invalid_argument If @p value is not a finite floating-point number.
////////////////////////////////////////////////////////////
double CircuitPdfCoordinate(const std::string& value, bool horizontal);

////////////////////////////////////////////////////////////
/// @brief Emits the PGF fixed-step zigzag for the generated axis-aligned fault enclosure.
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
/// A coordinate made of digits, minus signs and decimal points that is not a number, such as `1.2.3`, throws instead.
/// The source view borrows page text for this call without copying a batch slice.
///
/// @param source Borrowed generated TikZ page source.
/// @param symbols Shared symbol registry, extended for newly encountered artwork.
/// @return Native composition commands, or an empty string when the page keeps its TikZ source.
/// @throws std::invalid_argument If a coordinate matches the numeric syntax but is not a finite number.
////////////////////////////////////////////////////////////
std::string CircuitPdfComposePage(
    std::string_view source,
    std::map<std::pair<std::string, std::string>, std::size_t>& symbols);

////////////////////////////////////////////////////////////
/// @brief Reads generated artifacts in one request, avoiding many small external-drive reads.
///
/// @param path Artifact to read in full.
/// @return Complete file bytes.
/// @throws std::runtime_error If @p path cannot be opened or read.
////////////////////////////////////////////////////////////
std::string NativeCircuitPdfReadFile(const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Imports immutable atlas bytes into job-local PDF state.
///
/// @param contents Complete PDF document bytes.
/// @return Owned job-local Poppler document.
/// @throws std::runtime_error If Poppler cannot import @p contents.
////////////////////////////////////////////////////////////
NativeCircuitPdfDocument NativeCircuitPdfOpenPdf(const std::string& contents);

////////////////////////////////////////////////////////////
/// @brief Imports one page as reusable vector drawing operations, preserving vector output.
///
/// @param document Source Poppler document.
/// @param index Zero-based page index.
/// @return Owned Cairo recording surface containing vector page artwork.
/// @throws std::runtime_error If @p index is not a page of @p document or the page cannot be rendered.
////////////////////////////////////////////////////////////
NativeCircuitPdfSurface NativeCircuitPdfArtwork(PopplerDocument* document, std::size_t index);

////////////////////////////////////////////////////////////
/// @brief Obtains a recording surface's logical page dimensions.
///
/// @param surface Cairo surface being inspected or written.
/// @return Recording-surface bounds in PDF points.
/// @throws std::runtime_error If @p surface has no recorded bounds.
////////////////////////////////////////////////////////////
cairo_rectangle_t NativeCircuitPdfBounds(cairo_surface_t* surface);

////////////////////////////////////////////////////////////
/// @brief Draws the background and starts a correctly sized PDF page.
///
/// @param surface Cairo surface being inspected or written.
/// @param context Job-local Cairo drawing context.
/// @param width Width in PDF points.
/// @param height Height in PDF points.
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
/// @throws std::runtime_error If @p surface reports an error after finishing.
////////////////////////////////////////////////////////////
void NativeCircuitPdfFinish(cairo_surface_t* surface);

////////////////////////////////////////////////////////////
/// @brief Splits balanced arguments in the compositor's generated command syntax.
///
/// @param command Generated command with balanced brace-delimited arguments.
/// @return Arguments in source order, without their enclosing braces.
/// @throws std::runtime_error If an argument's braces are unbalanced.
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
/// @throws std::runtime_error If an anchor name is unterminated or a term is not a number followed by pt.
////////////////////////////////////////////////////////////
double NativeCircuitPdfDimension(const std::string& expression, const std::map<std::string, double>& metrics);

////////////////////////////////////////////////////////////
/// @brief Resolves generated PDF coordinate expressions using the symbol atlas metrics.
///
/// @param text Generated path expression to resolve.
/// @param metrics Measured symbol anchors and dimensions in TeX points.
/// @return Path with measured dimension expressions replaced by numeric coordinates.
/// @throws std::runtime_error If a coordinate expression has no closing brace.
////////////////////////////////////////////////////////////
std::string NativeCircuitPdfResolvePath(std::string text, const std::map<std::string, double>& metrics);

////////////////////////////////////////////////////////////
/// @brief Strokes the restricted straight-line PDF paths emitted by the compositor.
///
/// @param context Job-local Cairo drawing context.
/// @param color Generated stroke-color identifier.
/// @param path Restricted straight-line PDF path commands.
/// @param dark Whether to use dark-theme colors.
/// @throws std::runtime_error If a path token is neither a supported operator nor a finite number.
////////////////////////////////////////////////////////////
void NativeCircuitPdfStroke(cairo_t* context, const std::string& color, std::string path, bool dark);

#endif  // CIRCUIT_VISUALIZATION_HPP
