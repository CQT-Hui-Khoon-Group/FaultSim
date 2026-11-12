////////////////////////////////////////////////////////////
/// @file VisualizationHelpers.hpp
/// @brief Internal plotting helpers for visualization implementations and focused tests.
///
/// These declarations are not part of the main visualization interface. They are kept
/// separate from Visualization.hpp so ordinary call sites only include the public
/// plotting entry points.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef VISUALIZATION_HELPERS_HPP
#define VISUALIZATION_HELPERS_HPP

#include <Simulation/Collation/FaultCountData.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Types.hpp>
#include <Simulation/Visualization/Visualization.hpp>

#include <algorithm>
#include <atomic>
#include <cairo.h>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <execution>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <syncstream>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Synchronously consumes consecutive byte spans from one frame.
////////////////////////////////////////////////////////////
using PlotFrameWriter = std::function<void(const std::string&)>;

////////////////////////////////////////////////////////////
/// @brief Owns immutable layers and emits one complete packed red-green-blue-alpha (RGBA) frame on demand.
////////////////////////////////////////////////////////////
using PlotFrameProducer = std::function<void(const PlotFrameWriter&)>;

////////////////////////////////////////////////////////////
/// @struct MetricSeriesStyle
/// @brief Noise color, comparison line pattern, and encoding marker for a metric series.
///
/// Resolved plotting attributes shared by metric curves and fault-count plots.
////////////////////////////////////////////////////////////
struct MetricSeriesStyle {
    ////////////////////////////////////////////////////////////
    /// @brief Hexadecimal red-green-blue (RGB) channel/backend color with distance-dependent shade.
    ////////////////////////////////////////////////////////////
    std::string color;

    ////////////////////////////////////////////////////////////
    /// @brief GNUplot pattern distinguishing encoding, localization, decoder, and estimator.
    ////////////////////////////////////////////////////////////
    int dashType;

    ////////////////////////////////////////////////////////////
    /// @brief Encoding-specific GNUplot marker; direct backends use the open counterpart.
    ///
    /// Markers are drawn only at collated evaluation points or measured fault strata, never along the dense fitted
    /// curve, whose legend entry shows the line and marker together.
    ////////////////////////////////////////////////////////////
    int pointType;
};

////////////////////////////////////////////////////////////
/// @class MetricSeriesStyles
/// @brief Shared metric styling: channel/backend hue, distance shade, and encoding marker.
///
/// Register all contexts before querying. Sorted keys make configuration order irrelevant.
/// Only RotatedSurfaceCode has a variable distance; other encoding arguments retain identity.
////////////////////////////////////////////////////////////
class MetricSeriesStyles {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes semantic styles with optional additional decoder distinctions.
    ///
    /// @param compareDecoders Whether multiple decoders are configured.
    ////////////////////////////////////////////////////////////
    explicit MetricSeriesStyles(bool compareDecoders = false);

    ////////////////////////////////////////////////////////////
    /// @brief Registers one circuit/noise/encoding/backend context before rendering.
    ///
    /// @param circuit Circuit configuration identifier.
    /// @param noise Noise scheme identifier.
    /// @param encoding Encoding identifier, including any distance.
    /// @param simulator Simulation backend identifier.
    ////////////////////////////////////////////////////////////
    void Register(
        const std::string& circuit,
        const std::string& noise,
        const std::string& encoding,
        const std::string& simulator);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a registered context, decoder, and estimator for the chosen theme.
    ///
    /// Distance variants share marker shapes and line patterns. Localization,
    /// decoder, and estimator comparisons receive additional line-pattern distinctions.
    /// Backends have distinct base colors without changing line patterns.
    /// Direct backends use open markers without changing the encoding's shape.
    ///
    /// @param circuit Registered circuit configuration.
    /// @param noise Registered noise scheme.
    /// @param encoding Registered encoding and distance.
    /// @param simulator Registered simulation backend.
    /// @param decoder NATIVE or minimum-weight perfect matching (MWPM) decoder identifier.
    /// @param estimator Normalized importance sampling (NIS), importance sampling (IS), regression importance
    ///        sampling (RIS), or empty for direct results.
    /// @param darkMode Whether to use shades suitable for a dark background.
    /// @return Channel/backend color, comparison dash type, and encoding point type.
    /// @throws std::invalid_argument If the context was not registered or @p decoder is neither NATIVE nor an MWPM
    ///         decoder.
    ////////////////////////////////////////////////////////////
    MetricSeriesStyle Get(
        const std::string& circuit,
        const std::string& noise,
        const std::string& encoding,
        const std::string& simulator,
        const std::string& decoder,
        const std::string& estimator,
        bool darkMode) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Whether the configured comparison distinguishes multiple decoders.
    ////////////////////////////////////////////////////////////
    bool compareDecoders;

    ////////////////////////////////////////////////////////////
    /// @brief Context key ordered as circuit, noise, encoding family, and simulator.
    ///
    /// Surface-code distance is stored separately; other encoding parameters remain in the key.
    ////////////////////////////////////////////////////////////
    using Key = std::tuple<std::string, std::string, std::string, std::string>;

    ////////////////////////////////////////////////////////////
    /// @brief Sorted distances per context; zero denotes an encoding without a distance parameter.
    ////////////////////////////////////////////////////////////
    std::map<Key, std::set<std::size_t>> groups;

    ////////////////////////////////////////////////////////////
    /// @brief Sorted channel/backend pairs, excluding localization, used to assign base hues.
    ////////////////////////////////////////////////////////////
    std::set<std::pair<std::string, std::string>> channels;

    ////////////////////////////////////////////////////////////
    /// @brief Encoding strategies and all configured distances, shared across noise and backend.
    ////////////////////////////////////////////////////////////
    std::map<std::string, std::set<std::size_t>> encodings;

    ////////////////////////////////////////////////////////////
    /// @brief Sorted encoding/localization pairs used to assign backend-independent line patterns.
    ////////////////////////////////////////////////////////////
    std::set<std::pair<std::string, std::string>> patterns;
};

////////////////////////////////////////////////////////////
/// @struct LogTic
/// @brief Intermediate GNUplot log-scale tic description.
///
/// Represents one generated tic value, optional label, and major/minor level
/// before it is formatted into a GNUplot `set tics` command.
////////////////////////////////////////////////////////////
struct LogTic {
    ////////////////////////////////////////////////////////////
    /// @brief Numeric tic value.
    ////////////////////////////////////////////////////////////
    double value;

    ////////////////////////////////////////////////////////////
    /// @brief Optional tic label.
    ////////////////////////////////////////////////////////////
    std::string label;

    ////////////////////////////////////////////////////////////
    /// @brief GNUplot tic level, where 0 is a major tic.
    ////////////////////////////////////////////////////////////
    int level;
};

////////////////////////////////////////////////////////////
/// @class PlotHeaderCache
/// @brief Shared immutable layer pixels; mutable drawing surfaces remain job-local.
///
/// Active consumers share mappings; completed consumers leave only weak references.
/// A later animation can reload its layers without retaining an entire run's pixels.
////////////////////////////////////////////////////////////
class PlotHeaderCache {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Creates an empty cache of shared immutable layers.
    ////////////////////////////////////////////////////////////
    PlotHeaderCache();

    ////////////////////////////////////////////////////////////
    /// @brief Reports pixel-cache usage and releases the registry.
    ///
    /// Outstanding consumers keep their mappings and scratch owner alive until their last use.
    ////////////////////////////////////////////////////////////
    ~PlotHeaderCache();

    ////////////////////////////////////////////////////////////
    /// @brief Private implementation, independent of public Cairo headers.
    ////////////////////////////////////////////////////////////
    struct Storage;

    ////////////////////////////////////////////////////////////
    /// @brief Decoded layers and synchronized publication.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Storage> storage;
};

////////////////////////////////////////////////////////////
/// @class RenderScratch
/// @brief Owns disposable renderer intermediates, never raw or collated simulation data.
///
/// Each instance owns one unique directory, under LogsDirectory/Temporary by default or beside a publication
/// target, and removes only that directory.
/// Same-filesystem publication renames completed scratch files directly. Byte writes and
/// cross-filesystem copies use destination-side partial files before atomic rename.
/// Cleanup never removes another owner's directory or retained visualization artifacts.
////////////////////////////////////////////////////////////
class RenderScratch {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Creates a unique directory for temporary renderer files.
    ///
    /// Uses the configured logging path even when ordinary logging is disabled.
    /// Failure to create scratch is reported without falling back to system temporary storage.
    ////////////////////////////////////////////////////////////
    RenderScratch();

    ////////////////////////////////////////////////////////////
    /// @brief Removes this instance's temporary renderer directory.
    ///
    /// Cleanup failures never throw during stack unwinding; they print a warning to standard error only when
    /// Verbose() holds.
    ////////////////////////////////////////////////////////////
    ~RenderScratch();

    ////////////////////////////////////////////////////////////
    /// @brief Disallows copying ownership of temporary renderer files.
    ///
    /// @param other Scratch owner that must not be copied.
    ////////////////////////////////////////////////////////////
    RenderScratch(const RenderScratch& other) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Disallows assigning ownership of temporary renderer files.
    ///
    /// @param other Scratch owner that must not be copied.
    ////////////////////////////////////////////////////////////
    RenderScratch& operator=(const RenderScratch& other) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Unique scratch directory owned by this scope.
    ////////////////////////////////////////////////////////////
    std::filesystem::path directory;

    ////////////////////////////////////////////////////////////
    /// @brief Publishes serialized bytes through a uniquely owned destination-side file.
    ///
    /// Callers need not create a source file. Each writer owns a staging directory,
    /// so concurrent writers cannot truncate each other's payload. The last
    /// successful rename wins.
    /// Runs requiring stable ownership must use distinct final destinations.
    /// Missing destination parents are created; unrelated temporary files are preserved.
    ///
    /// @param bytes Complete immutable artifact contents.
    /// @param target Destination published atomically.
    /// @throws std::runtime_error If the staged bytes cannot be written.
    ////////////////////////////////////////////////////////////
    static void PublishBytes(const std::string& bytes, const std::filesystem::path& target);

    ////////////////////////////////////////////////////////////
    /// @brief Publishes an artifact without exposing a partially copied destination.
    ///
    /// Renames within a filesystem, otherwise copies through a uniquely owned destination-side file.
    /// The source is removed only after successful publication; identical paths are a no-op.
    /// A failure to remove a copied source is reported even though the target was published.
    ///
    /// @param source Completed scratch artifact, removed after successful publication.
    /// @param target Destination published atomically.
    /// @throws std::filesystem::filesystem_error If renaming @p source fails for a reason other than a move across
    ///         filesystems.
    ////////////////////////////////////////////////////////////
    static void Publish(const std::filesystem::path& source, const std::filesystem::path& target);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Creates an exclusive temporary directory on a selected filesystem.
    ///
    /// Destination-side staging permits atomic publication across filesystems.
    ///
    /// @param root Parent directory for this scope's temporary directory.
    /// @throws std::filesystem::filesystem_error If a candidate directory cannot be created for a reason other than
    ///         an existing name, or its owner-only permissions cannot be set.
    /// @throws std::runtime_error If every candidate name tried already exists.
    ////////////////////////////////////////////////////////////
    explicit RenderScratch(const std::filesystem::path& root);
};

////////////////////////////////////////////////////////////
/// @struct PlotHeaderCache::Storage
/// @brief Weak layer registry and in-progress loads shared by active consumers.
////////////////////////////////////////////////////////////
struct PlotHeaderCache::Storage {
    ////////////////////////////////////////////////////////////
    /// @struct Pixels
    /// @brief One mapped native raster, without shared mutable Cairo state.
    ////////////////////////////////////////////////////////////
    struct Pixels {
        ////////////////////////////////////////////////////////////
        /// @brief Canvas width in pixels.
        ////////////////////////////////////////////////////////////
        int width;

        ////////////////////////////////////////////////////////////
        /// @brief Canvas height in pixels.
        ////////////////////////////////////////////////////////////
        int height;

        ////////////////////////////////////////////////////////////
        /// @brief Validated blank top margin in rows.
        ////////////////////////////////////////////////////////////
        int blankRows;

        ////////////////////////////////////////////////////////////
        /// @brief Last row with a nonopaque native alpha byte, regardless of format.
        ////////////////////////////////////////////////////////////
        int lastNonopaqueRow = -1;

        ////////////////////////////////////////////////////////////
        /// @brief Native Cairo pixel format.
        ////////////////////////////////////////////////////////////
        cairo_format_t format;

        ////////////////////////////////////////////////////////////
        /// @brief Immutable packed native pixels.
        ///
        /// The last owner unmaps the raster and removes its backing file. Captured scratch
        /// ownership permits a retained frame producer to outlive the cache itself.
        ////////////////////////////////////////////////////////////
        std::shared_ptr<const char> bytes;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Backing directory kept alive by any outstanding pixel consumer.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<RenderScratch> scratch = std::make_shared<RenderScratch>();

    ////////////////////////////////////////////////////////////
    /// @brief Protects load registration, weak entries, identifiers and peak accounting.
    ///
    /// Never held during image decoding, pixel streaming or waits on another load.
    ////////////////////////////////////////////////////////////
    std::mutex mutex;

    ////////////////////////////////////////////////////////////
    /// @brief Active loads only; completed futures must not retain pixels.
    ////////////////////////////////////////////////////////////
    std::map<std::filesystem::path, std::shared_future<std::shared_ptr<const Pixels>>> headers;

    ////////////////////////////////////////////////////////////
    /// @brief Non-owning registry for reuse between simultaneous animations.
    ////////////////////////////////////////////////////////////
    std::map<std::filesystem::path, std::weak_ptr<const Pixels>> loaded;

    ////////////////////////////////////////////////////////////
    /// @brief Monotonic load-attempt identifier, protected by mutex.
    ///
    /// Failed attempts and reloads consume identifiers too, preventing backing-file collisions.
    ////////////////////////////////////////////////////////////
    std::size_t generation = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Live mapped bytes; shared with consumers that outlive this registry.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<std::atomic<std::size_t>> liveBytes = std::make_shared<std::atomic<std::size_t>>(0);

    ////////////////////////////////////////////////////////////
    /// @brief Largest observed live-byte count at load publication, protected by mutex.
    ////////////////////////////////////////////////////////////
    std::size_t peakBytes = 0;
};

////////////////////////////////////////////////////////////
/// @brief Owns one job-local Cairo image; decoded images are not shared across workers.
////////////////////////////////////////////////////////////
using PlotFramesImage = std::unique_ptr<cairo_surface_t, decltype(&cairo_surface_destroy)>;

////////////////////////////////////////////////////////////
/// @brief Significant digits that write a double so that it reads back exactly.
////////////////////////////////////////////////////////////
inline constexpr int VISUALIZATION_ROUND_TRIP_DIGITS = 17;

////////////////////////////////////////////////////////////
/// @brief Factor applied to the largest plotted value to set the y-range maximum of channel diagnostic and
///        fault-count variance plots.
////////////////////////////////////////////////////////////
inline constexpr double VISUALIZATION_Y_RANGE_UPPER_FACTOR = 1.1;

////////////////////////////////////////////////////////////
/// @brief Maps file-extension to GNUplot terminal keyword.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, std::string> PLOT_EXTENSIONS{
    {"png", "pngcairo"},
    {"pdf", "pdfcairo"},
    {"svg", "svg"}};

////////////////////////////////////////////////////////////
/// @brief Default color palette cycled across generated plot series.
////////////////////////////////////////////////////////////
inline const std::vector<std::string> COLORS =
    {"#FF0000", "#0000FF", "#FFA500", "#FF00FF", "#00FFFF", "#00FFA5", "#A500FF", "#00FF00", "#00A5FF"};

////////////////////////////////////////////////////////////
/// @brief Dash-pattern codes cycled when extra line styles are required.
////////////////////////////////////////////////////////////
inline const std::vector<int> DASH_TYPES = {1, 2, 3, 4, 5, 6};

////////////////////////////////////////////////////////////
/// @brief Registers configured metric contexts and component circuits for shared plot styling.
///
/// @param cfg Visualization configuration defining the compared contexts.
/// @return Style registry populated for the configured comparison.
////////////////////////////////////////////////////////////
MetricSeriesStyles BuildMetricSeriesStyles(const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Resolves black/white names and six-digit grayscale RGB colors for the selected theme.
///
/// Dark mode reverses these neutral intensities; all other color strings pass through unchanged.
///
/// @param color GNUplot color name or hexadecimal RGB color.
/// @param darkMode Whether to use a dark background.
/// @return Resolved color string.
////////////////////////////////////////////////////////////
std::string ThemePlotColor(const std::string& color, bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Writes neutral colors for GNUplot borders, ticks, titles, and axis labels.
///
/// Call after terminal selection. Callers set the background, legend, grid, and series styles.
///
/// @param out Destination script stream.
/// @param darkMode Whether to use white foregrounds on black.
////////////////////////////////////////////////////////////
void WriteGnuplotTheme(std::ostream& out, bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Defines semantic circuit colors and sets an opaque LaTeX page background.
///
/// Requires xcolor, directly or through TikZ.
///
/// @param out Destination LaTeX stream.
/// @param darkMode Whether to use a black page and light neutral elements.
////////////////////////////////////////////////////////////
void WriteLatexTheme(std::ostream& out, bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Validates fault-count expectation plot columns and confidence bands.
///
/// @param plotSeries Columns `{faultCount, mean, lowerCI, upperCI}`.
/// @param context Caller label used in error messages.
/// @throws std::invalid_argument If fewer than four columns are given or their lengths differ.
/// @throws std::runtime_error If a row holds a nonfinite value or its mean and bounds are out of order by more than
///         the tolerance.
////////////////////////////////////////////////////////////
void ValidateFaultCountExpectationPlotSeries(
    const std::vector<std::vector<double>>& plotSeries,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Formats a numeric value for a GNUplot command.
///
/// @param value Numeric value to format.
/// @return String formatted with enough precision for plotting.
////////////////////////////////////////////////////////////
std::string FormatGnuplotValue(double value);

////////////////////////////////////////////////////////////
/// @brief Formats a log-scale tic label using a printf-style format.
///
/// @param value Numeric tic value.
/// @param labelFormat printf-style format, or empty for `%g`.
/// @return Formatted tic label.
////////////////////////////////////////////////////////////
std::string FormatTicLabel(double value, const std::string& labelFormat);

////////////////////////////////////////////////////////////
/// @brief Adds or merges a log-scale tic into a tic collection.
///
/// Uses relative tolerances so distinct small probabilities retain distinct ticks.
///
/// @param tics Tic collection to update.
/// @param value Numeric tic value.
/// @param label Optional tic label.
/// @param level GNUplot tic level, where 0 is major.
/// @param axisMin Lower axis bound.
/// @param axisMax Upper axis bound.
////////////////////////////////////////////////////////////
void AddLogTic(
    std::vector<LogTic>& tics,
    double value,
    const std::string& label,
    int level,
    double axisMin,
    double axisMax);

////////////////////////////////////////////////////////////
/// @brief Builds an explicit GNUplot tic list for a bounded log-scale axis.
///
/// Wide ranges label spaced decades across the full axis while retaining unlabeled
/// decade and minor ticks, avoiding crowded labels for very small probabilities.
///
/// @param axisMin Positive finite lower axis bound.
/// @param axisMax Positive finite upper axis bound.
/// @param labelFormat printf-style format used for labeled major tics.
/// @return Parenthesized GNUplot tic specification, or empty when bounds are invalid.
////////////////////////////////////////////////////////////
std::string BuildLogScaleTics(double axisMin, double axisMax, const std::string& labelFormat);

////////////////////////////////////////////////////////////
/// @brief Wraps and quotes a GNUplot heading using approximate available text width.
///
/// @param text Heading with actual or escaped newlines; existing breaks are retained.
/// @param plotSize Terminal width,height; defaults are used for unrecognized sizes.
/// @param plotFont Terminal font name,size; defaults are used for unrecognized fonts.
/// @return Quoted GNUplot string, split preferably between pipe-separated fields.
////////////////////////////////////////////////////////////
std::string FormatGnuplotHeading(
    const std::string& text,
    const std::string& plotSize = "3240,1440",
    const std::string& plotFont = "Arial,32");

////////////////////////////////////////////////////////////
/// @brief Writes text as a GNUplot single-quoted string literal.
///
/// GNUplot reads two adjacent single quotes inside such a literal as one quote and applies no other escapes,
/// so each quote in @p text is doubled and every other character is kept as is.
///
/// @param text Path, label or other string to embed in a GNUplot script.
/// @return The literal, including its enclosing single quotes.
/// @throws std::invalid_argument If @p text contains a line break, which a single-quoted literal cannot hold.
////////////////////////////////////////////////////////////
std::string GnuplotSingleQuoted(const std::string& text);

////////////////////////////////////////////////////////////
/// @brief Builds the collation settings record for a visualization configuration and simulator.
///
/// @param cfg Configuration whose collation settings the plots must match.
/// @param simulatorIdentifier Simulation backend of the plotted outputs.
/// @return The record BuildCollationSettings() gives for the same settings.
////////////////////////////////////////////////////////////
std::string ConfiguredCollationSettings(const Configurator& cfg, const std::string& simulatorIdentifier);

////////////////////////////////////////////////////////////
/// @brief Checks that a collated output folder was completed with the current collation settings.
///
/// A folder whose COLLATION_SETTINGS_FILE is missing, damaged or differs from @p settings holds outputs from other
/// settings or from a collation that did not finish, and views skip it. The first failed check of each folder prints
/// one warning to standard error when Verbose() holds.
///
/// @param folder Collated output folder.
/// @param settings Current settings record from ConfiguredCollationSettings().
/// @param warnedFolders Folders already reported; updated in place.
/// @return True when the folder's saved settings equal @p settings.
////////////////////////////////////////////////////////////
bool CollatedFolderIsCurrent(
    const std::filesystem::path& folder,
    const std::string& settings,
    std::set<std::filesystem::path>& warnedFolders);

////////////////////////////////////////////////////////////
/// @brief Reads a collated text data file, treating a missing or unreadable one as absent.
///
/// @param file Collated data file.
/// @return Column-major data, or no value when the file is missing or cannot be parsed by ReadData().
////////////////////////////////////////////////////////////
std::optional<std::vector<std::vector<double>>> ReadCollatedDataIfReadable(const std::filesystem::path& file);

////////////////////////////////////////////////////////////
/// @brief Interpolates collated statistics at a target x-coordinate from columns already read from a file.
///
/// Follows InterpolateFromFile(): rows are examined in order, a row in the QuantizeDouble lane of @p targetX is
/// returned unchanged, and otherwise the first consecutive pair of rows bracketing @p targetX is interpolated
/// linearly, column by column. Not-a-number (NaN) and infinite statistics pass through to the result, so callers can
/// test it and skip the term. A row whose x value is not finite neither matches nor bounds a bracket.
///
/// @param columns Column-major collated data whose first COLLATED_SERIES_COLUMNS columns are x, mean, variance,
///                lower and upper confidence bounds.
/// @param targetX Target x-coordinate.
/// @return Matched or interpolated estimator statistics.
/// @throws std::invalid_argument If @p columns has fewer than COLLATED_SERIES_COLUMNS columns, those columns differ
///         in length, or @p targetX is not finite.
/// @throws std::out_of_range If @p targetX or a finite x value is too large for QuantizeDouble().
/// @throws std::runtime_error If no row matches @p targetX and no consecutive pair of rows brackets it.
////////////////////////////////////////////////////////////
EstimatorStats InterpolateCollatedColumns(const std::vector<std::vector<double>>& columns, double targetX);

////////////////////////////////////////////////////////////
/// @brief Maps collated infidelity statistics to sweep-plot fidelity or infidelity axes.
///
/// @param plotInfidelity If true, infidelity is kept; if false, it is converted to fidelity.
/// @param[in,out] mean Point estimate.
/// @param[in,out] lowerCi Lower confidence bound.
/// @param[in,out] upperCi Upper confidence bound.
////////////////////////////////////////////////////////////
void MapCollatedInfidelityToSweepPlotMetric(bool plotInfidelity, double& mean, double& lowerCi, double& upperCi);

////////////////////////////////////////////////////////////
/// @brief Writes plot data and prepares expectation and variance scripts for one circuit target.
///
/// Does not start a renderer. Data files are closed before the scripts are returned.
///
/// @param cfg Full visualization configuration.
/// @param targetCircuit Circuit key to plot.
/// @param encodingScheme Encoding represented by the plotted data.
/// @param noiseScheme Noise configuration represented by the plotted data.
/// @param decoderScheme Decoder represented by the plotted data.
/// @param targetChannelDir Output directory for channel-specific data.
/// @param expectationImageStem Filename stem for expectation plot.
/// @param varianceImageStem Filename stem for variance plot.
/// @param probabilitySeries Fault-count probability series.
/// @param exactByEstimator Exact collated data.
/// @param fitByEstimator Fit collated data.
/// @param trialCountSourceCircuits Circuits supplying trial-count labels.
/// @param trialCountLookupEstimator Estimator used to read the shared trial-count metadata.
/// @param referenceNoiseParameter Reference noise parameter.
/// @param coverageTarget Target cumulative mass coverage.
/// @param sweepFactorAttribute Optional `FaultCount(...)` sweep attribute.
/// @param probabilitySeriesLabel Label for the probability series.
/// @param sharedStyles Optional immutable style registry prepared for the whole sweep.
/// @return Expectation script followed by a variance script when variance data are present.
////////////////////////////////////////////////////////////
std::vector<std::string> PrepareFaultCountPlotsForTarget(
    const Configurator& cfg,
    const std::string& targetCircuit,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& decoderScheme,
    const std::filesystem::path& targetChannelDir,
    const std::string& expectationImageStem,
    const std::string& varianceImageStem,
    const std::vector<std::vector<double>>& probabilitySeries,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        exactByEstimator,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        fitByEstimator,
    const std::vector<std::string>& trialCountSourceCircuits,
    const std::string& trialCountLookupEstimator,
    double referenceNoiseParameter,
    double coverageTarget,
    const std::string& sweepFactorAttribute,
    const std::string& probabilitySeriesLabel = "P(k)",
    const MetricSeriesStyles* sharedStyles = nullptr);

////////////////////////////////////////////////////////////
/// @brief Prepares a two-panel unconditional-probability and acceptance diagnostic.
///
/// The figure, which VisualizeFaultCountInternal() names `<circuit>_AcceptanceProbability` or
/// `Combined_AcceptanceProbability`, has separate P(k) and predicted P(A|k) bar panels with the sampled acceptance
/// points.
///
/// Uses collation products only; never refits acceptance. Averaged component
/// probabilities are labeled as independent means; they cannot define a joint conditioning identity.
/// Full-support tables are saved even when the display clips negligible tails.
///
/// @param cfg Plot format, theme, and confidence coverage configuration.
/// @param data Collated probabilities and observed accepted/attempted counts.
/// @param directory Original fault-count visualization destination.
/// @param stem Output filename stem without extension.
/// @param caption Concrete circuit, encoding, noise, and physical-metric provenance.
/// @return Gnuplot command, or empty when no acceptance diagnostics exist.
////////////////////////////////////////////////////////////
std::string PrepareAcceptanceProbabilityPlot(
    const Configurator& cfg,
    const FaultCountData& data,
    const std::filesystem::path& directory,
    const std::string& stem,
    const std::string& caption);

////////////////////////////////////////////////////////////
/// @brief Builds gnuplot labels for exact-estimator sample counts by fault count.
///
/// @param exactByEstimator Collated exact series keyed by estimator then circuit.
/// @param estimator Estimator whose trial-count column is used.
/// @param sourceCircuits Component circuits to include.
/// @param xMin Lower gnuplot x bound.
/// @param xMax Upper gnuplot x bound.
/// @return `(k, label)` pairs with the rounded average of available positive component
///         sample counts; counts are not summed.
////////////////////////////////////////////////////////////
std::vector<std::pair<std::size_t, std::string>> BuildFaultCountTrialCountLabels(
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        exactByEstimator,
    const std::string& estimator,
    const std::vector<std::string>& sourceCircuits,
    double xMin,
    double xMax);

////////////////////////////////////////////////////////////
/// @brief Removes entries whose x-value is negative from all aligned columns.
///
/// @param inSeries Input aligned columnar series.
/// @return Filtered series containing only rows with `x >= 0`.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> FilterNonNegativeXSeries(const std::vector<std::vector<double>>& inSeries);

////////////////////////////////////////////////////////////
/// @brief Keeps visible fit rows and adjacent segments needed for exact clipping.
///
/// Does not resample the fit or alter scientific collation data.
///
/// @param series Equal-length columns with x coordinates in column zero.
/// @param xMin Lower visible coordinate.
/// @param xMax Upper visible coordinate.
/// @return Original-order rows, including nonfinite gap markers and crossing endpoints.
/// @throws std::invalid_argument If @p xMin exceeds @p xMax or the columns differ in length.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> FilterPlotRange(
    const std::vector<std::vector<double>>& series,
    double xMin,
    double xMax);

////////////////////////////////////////////////////////////
/// @brief Sorts `{k, P(k)}` columns by integer fault count and merges duplicate `k`.
///
/// @param probabilitySeries Input aligned columns `{k, P(k)}`.
/// @return Sorted series with one row per integer `k`.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> SortProbabilitySeriesByFaultCount(
    const std::vector<std::vector<double>>& probabilitySeries);

////////////////////////////////////////////////////////////
/// @brief Restricts `{k, P(k)}` to an x-range for fault-count bar plots.
///
/// @param probabilitySeries Input aligned columns `{k, P(k)}`.
/// @param xMin Lower gnuplot x bound.
/// @param xMax Upper gnuplot x bound.
/// @return Filtered series sorted by `k`.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> FilterProbabilitySeriesToXRange(
    const std::vector<std::vector<double>>& probabilitySeries,
    double xMin,
    double xMax);

////////////////////////////////////////////////////////////
/// @brief Restricts collated fault-count columns to the plotted x-range.
///
/// @param collatedSeries Collated columns with fault count in column 0.
/// @param xMin Lower gnuplot x bound.
/// @param xMax Upper gnuplot x bound.
/// @return Filtered columns in original row order, selected using rounded fault counts.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> FilterCollatedSeriesToFaultCountRange(
    const std::vector<std::vector<double>>& collatedSeries,
    double xMin,
    double xMax);

////////////////////////////////////////////////////////////
/// @brief Computes fault-count x-axis bounds for gnuplot.
///
/// Automatic mode covers the requested fraction of the full probability mass, including
/// ideal and unsampled strata. An a:b interval is expanded to include that coverage.
/// Automatic coverage includes at least the three most probable counts when available.
/// Integer N selects the N most probable counts; a decimal selects P(k) above its threshold.
/// All ranges include intermediate counts and half-bin padding.
///
/// @param probabilitySeries Probability columns `{k, P(k)}`.
/// @param coverageTarget Target mass coverage in `(0, 1]` for automatic and a:b ranges.
/// @param faultCountRangeAttribute Optional `FaultCount(...)` sweep attribute.
/// @return Inclusive plotting range with half-step padding.
/// @throws std::invalid_argument If @p faultCountRangeAttribute is malformed, its a:b range is reversed, or its
///         probability threshold lies outside (0, 1] or selects no fault count.
////////////////////////////////////////////////////////////
std::pair<double, double> ComputeSignificantFaultCountRange(
    const std::vector<std::vector<double>>& probabilitySeries,
    double coverageTarget,
    const std::string& faultCountRangeAttribute = "");

////////////////////////////////////////////////////////////
/// @brief Builds a pipe-separated subtitle listing the active mono factors.
///
/// @param monoCircuit Whether to include the circuit.
/// @param circuit Circuit layout name.
/// @param monoDecoder Whether to include the decoder.
/// @param decoder Decoder name.
/// @param monoNoise Whether to include the noise family.
/// @param noise Noise family name.
/// @param monoEncoding Whether to include the encoding.
/// @param encoding Encoding scheme name.
/// @return Formatted subtitle string.
////////////////////////////////////////////////////////////
std::string MakeMonoSubtitle(
    bool monoCircuit,
    const std::string& circuit,
    bool monoDecoder,
    const std::string& decoder,
    bool monoNoise,
    const std::string& noise,
    bool monoEncoding,
    const std::string& encoding);

////////////////////////////////////////////////////////////
/// @brief Builds a GNUplot command for rejection ranges bar chart visualization.
///
/// @param filename Output plot filename.
/// @param dataFile Data file path for single scheme plot.
/// @param title Plot title.
/// @param schemeLabels Y-axis position and label for each scheme.
/// @param plotExtension File format extension.
/// @param xAxisLabel X-axis label.
/// @param minNoiseParameter Minimum displayed noise parameter.
/// @param maxNoiseParameter Maximum displayed noise parameter.
/// @param darkMode Whether to use a dark figure background.
/// @return GNUplot command string ready for execution.
////////////////////////////////////////////////////////////
std::string BuildRejectionRangesGnuplotCommand(
    const std::string& filename,
    const std::string& dataFile,
    const std::string& title,
    std::unordered_map<int, std::string> schemeLabels,
    const std::string& plotExtension,
    const std::string& xAxisLabel,
    double minNoiseParameter,
    double maxNoiseParameter,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Returns a timestamp string suitable for filenames.
///
/// @return Local-time string in `MM-DD-YYYY-HH-MM-SS-uuuuuu` form with six microsecond digits.
////////////////////////////////////////////////////////////
std::string GetTimestamp();

////////////////////////////////////////////////////////////
/// @brief Converts a hexadecimal color string to an RGB tuple.
///
/// @param hexColor Nonempty valid `#RRGGBB` string; input syntax is not validated.
/// @return RGB tuple of integer values.
////////////////////////////////////////////////////////////
std::tuple<int, int, int> HEXtoRGB(const std::string& hexColor);

////////////////////////////////////////////////////////////
/// @brief Converts an RGB tuple to a hexadecimal string.
///
/// @param rgb Tuple of integer components in [0,255]; values are not clamped.
/// @return Uppercase `#RRGGBB` string for valid component values.
////////////////////////////////////////////////////////////
std::string RGBtoHEX(const std::tuple<int, int, int>& rgb);

////////////////////////////////////////////////////////////
/// @brief Converts RGB to the hue-saturation-value (HSV) color space.
///
/// @param rgb Tuple of integer components in [0,255].
/// @return HSV tuple with hue in degrees [0,360) and saturation/value in [0,1].
////////////////////////////////////////////////////////////
std::tuple<double, double, double> RGBtoHSV(const std::tuple<int, int, int>& rgb);

////////////////////////////////////////////////////////////
/// @brief Converts HSV to RGB color space.
///
/// @param hsv Hue in degrees [0,360), saturation/value in [0,1]; inputs are not normalized.
/// @return Rounded integer RGB components in [0,255] for valid input.
////////////////////////////////////////////////////////////
std::tuple<int, int, int> HSVtoRGB(const std::tuple<double, double, double>& hsv);

////////////////////////////////////////////////////////////
/// @brief Generates hue-preserving saturation/value variants around a base hexadecimal color.
///
/// Inserts the original color between variants using saturation from 0.5 toward 1 and
/// variants using value from 1 toward 0.5. Relative to an arbitrary base color,
/// these variants have no guaranteed lightness ordering.
///
/// @param hexColor Base hexadecimal color.
/// @param numShades Total number of shades to generate.
/// @return Vector of hexadecimal color strings.
/// @throws std::invalid_argument If @p numShades is zero.
////////////////////////////////////////////////////////////
std::vector<std::string> GetColorShades(const std::string& hexColor, std::size_t numShades);

////////////////////////////////////////////////////////////
/// @brief Returns gnuplot x bounds spanning all fault counts in a probability series.
///
/// @param probabilitySeries Probability columns `{k, P(k)}`.
/// @return `{min(k) - 0.5, max(k) + 0.5}`, or `{0, 0}` when empty.
////////////////////////////////////////////////////////////
std::pair<double, double> ProbabilitySeriesFullBounds(const std::vector<std::vector<double>>& probabilitySeries);

////////////////////////////////////////////////////////////
/// @brief Retains the top rows of an independently rendered label canvas.
///
/// @param path Portable Network Graphics (PNG) canvas replaced atomically by its cropped label strip.
/// @param requestedHeight Number of rows to retain; omitted trims below the last non-background pixel.
/// @throws std::runtime_error If the image cannot be read, cropped or written.
////////////////////////////////////////////////////////////
void CropPlotHeader(const std::filesystem::path& path, std::optional<unsigned> requestedHeight = std::nullopt);

////////////////////////////////////////////////////////////
/// @brief Copies exact label pixels onto cached graph bodies, without rerasterizing either.
///
/// Layers are loaded on first use and retained until their last occurrence in this sequence.
/// Simultaneous animations share active mappings; a retained pixel producer extends its layer
/// lifetimes. Each header replaces its body's top rows: it must have the body's width, be shorter than the body,
/// and fit within the body's leading rows that match the body's top-left background pixel, or an error is raised.
/// Headers of different heights are allowed when each fits its own body.
///
/// @param layers Body and cropped header PNGs in presentation order.
/// @param outputs Destination PNGs; empty prepares pixels without PNG encoding or publication.
/// @param write Per-frame consumer of encoded PNG bytes, or empty bytes when outputs is empty.
/// @param cache Optional shared cache of immutable decoded layer pixels.
/// @param consumePixels Optional consumer of a reusable packed-RGBA producer, after any requested PNG publication.
/// @throws std::invalid_argument If @p outputs is nonempty and its size differs from that of @p layers.
/// @throws std::runtime_error If a header's width differs from its body's, it is not shorter than its body or it
///         covers rows of the body's artwork, or a layer cannot be read or an output written.
////////////////////////////////////////////////////////////
void ComposePlotFrames(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& layers,
    const std::vector<std::filesystem::path>& outputs,
    const std::function<void(const std::string&)>& write = {},
    PlotHeaderCache* cache = nullptr,
    const std::function<void(int, int, const PlotFrameProducer&)>& consumePixels = {});

////////////////////////////////////////////////////////////
/// @brief Separates the surface distance without discarding other encoding parameters.
///
/// @param encoding Encoding identifier to classify.
/// @return Encoding family and distance; unchanged identifier and zero for other encodings.
////////////////////////////////////////////////////////////
std::pair<std::string, std::size_t> MetricEncodingGroup(const std::string& encoding);

////////////////////////////////////////////////////////////
/// @brief Extends the base palette with new colors at hue-gap midpoints.
///
/// @param index Zero-based color-group index.
/// @return Hexadecimal RGB base color.
////////////////////////////////////////////////////////////
std::string MetricBaseColor(std::size_t index);

////////////////////////////////////////////////////////////
/// @brief Loads and validates an opaque or premultiplied four-byte PNG image.
///
/// @param path PNG file to decode.
/// @return Owned Cairo image surface.
/// @throws std::runtime_error If @p path cannot be decoded or its pixels are neither opaque nor premultiplied four-byte
///         color.
////////////////////////////////////////////////////////////
PlotFramesImage PlotFramesReadImage(const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Shares active decoded layers; expired layers are reloaded on demand.
///
/// Concurrent requests share one in-progress load. Completed registry entries are weak;
/// callers own the mapped pixels and their backing file until the last consumer releases them.
///
/// @param cache Registry coordinating active loads and weak references to mapped pixels.
/// @param path PNG layer to load.
/// @param stagedBytes Accumulator updated with newly staged pixel bytes.
/// @return Shared immutable layer pixels whose last release removes their backing file.
/// @throws std::runtime_error If the staged pixel file cannot be opened or mapped into memory.
////////////////////////////////////////////////////////////
std::shared_ptr<const PlotHeaderCache::Storage::Pixels> PlotFramesLoadLayer(
    PlotHeaderCache::Storage& cache,
    const std::filesystem::path& path,
    std::size_t& stagedBytes);

////////////////////////////////////////////////////////////
/// @brief Publishes a complete lossless PNG only after serialization succeeds.
///
/// @param image Complete image surface to encode.
/// @param path PNG destination.
/// @return Encoded PNG bytes.
/// @throws std::runtime_error If PNG encoding fails.
////////////////////////////////////////////////////////////
std::string PlotFramesWriteImage(cairo_surface_t* image, const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Converts a native row using the destination body's interpretation of alpha.
///
/// @param source Source native Cairo pixels.
/// @param target Destination packed RGB or RGBA row.
/// @param width Number of pixels in the row.
/// @param format Source Cairo pixel format.
/// @param channels Destination channel count.
/// @param clamp Whether to clamp color channels during alpha conversion.
////////////////////////////////////////////////////////////
void PlotFramesConvertRow(
    const std::uint32_t* source,
    unsigned char* target,
    int width,
    cairo_format_t format,
    int channels,
    bool clamp);

////////////////////////////////////////////////////////////
/// @brief Encodes immutable layer rows directly, without a mutable composition canvas.
///
/// @param body Immutable graph-body pixels.
/// @param header Immutable title-strip pixels.
/// @param path Composed PNG destination.
/// @param encoding Accumulator for encoding seconds.
/// @param publication Accumulator for publication seconds.
/// @return Encoded composite PNG bytes.
/// @throws std::runtime_error If the PNG writer cannot be allocated or encoding fails.
////////////////////////////////////////////////////////////
std::string PlotFramesWriteLayers(
    const PlotHeaderCache::Storage::Pixels& body,
    const PlotHeaderCache::Storage::Pixels& header,
    const std::filesystem::path& path,
    double& encoding,
    double& publication);

#endif  // VISUALIZATION_HELPERS_HPP
