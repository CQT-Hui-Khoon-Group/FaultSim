////////////////////////////////////////////////////////////
/// @file Visualization.hpp
/// @brief Public plotting interface for circuit simulations and noise diagnostics.
///
/// This header declares the public visualization entry points used to generate
/// GNUplot-backed reports from simulation results.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef VISUALIZATION_HPP
#define VISUALIZATION_HPP

#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

class Configurator;

class Noise;

////////////////////////////////////////////////////////////
/// @struct PlotCommandConfig
/// @brief Configuration structure for GNUplot command generation.
////////////////////////////////////////////////////////////
struct PlotCommandConfig {
    ////////////////////////////////////////////////////////////
    /// @brief Output format key; determines GNUplot terminal.
    ////////////////////////////////////////////////////////////
    std::string plotExtension = "png";

    ////////////////////////////////////////////////////////////
    /// @brief Whether figures use black backgrounds and light neutral foregrounds.
    ///
    /// Colored series and highlights retain their colors; defaults to false.
    ////////////////////////////////////////////////////////////
    bool darkMode = false;

    ////////////////////////////////////////////////////////////
    /// @brief Font spec "Family,Size" passed to GNUplot's enhanced terminal.
    ////////////////////////////////////////////////////////////
    std::string plotFont = "Arial,32";

    ////////////////////////////////////////////////////////////
    /// @brief Canvas size "W,H" for the selected terminal; units depend on the terminal.
    ///
    /// Portable Network Graphics (PNG) and Scalable Vector Graphics (SVG) heights grow to fit legends with more than
    /// 12 entries.
    ////////////////////////////////////////////////////////////
    std::string plotSize = "3240,1440";

    ////////////////////////////////////////////////////////////
    /// @brief Destination filename, including extension.
    ////////////////////////////////////////////////////////////
    std::string imageFilename;

    ////////////////////////////////////////////////////////////
    /// @brief Title first half and y-axis label.
    ////////////////////////////////////////////////////////////
    std::string dependentVariable = "Logical Fidelity";

    ////////////////////////////////////////////////////////////
    /// @brief Title second half and x-axis label.
    ////////////////////////////////////////////////////////////
    std::string independentVariable;

    ////////////////////////////////////////////////////////////
    /// @brief Optional second-line title.
    ////////////////////////////////////////////////////////////
    std::string subtitle;

    ////////////////////////////////////////////////////////////
    /// @brief `printf`-style y-axis tic label format; empty uses the GNUplot default.
    ////////////////////////////////////////////////////////////
    std::string yLabelFormat = "%1.1e";

    ////////////////////////////////////////////////////////////
    /// @brief `printf`-style x-axis tic label format.
    ////////////////////////////////////////////////////////////
    std::string xLabelFormat = "%1.1e";

    ////////////////////////////////////////////////////////////
    /// @brief Explicit x-tics; empty uses generated logarithmic tics when possible, otherwise automatic tics.
    ////////////////////////////////////////////////////////////
    std::string xTics;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit y-tics; empty uses generated logarithmic tics when possible, otherwise automatic tics.
    ////////////////////////////////////////////////////////////
    std::string yTics;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit minor x-tics; empty leaves minor-tic placement to generated tics or GNUplot.
    ////////////////////////////////////////////////////////////
    std::string xMinorTics;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit minor y-tics; empty leaves minor-tic placement to generated tics or GNUplot.
    ////////////////////////////////////////////////////////////
    std::string yMinorTics;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to enable log scale on the y-axis.
    ////////////////////////////////////////////////////////////
    bool yLogScale = true;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to enable log scale on the x-axis.
    ////////////////////////////////////////////////////////////
    bool xLogScale = true;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit x-range minimum; not-a-number (NaN) means automatic.
    ///
    /// Equal finite limits are padded for singleton plots: five percent on linear axes
    /// (half a unit at zero), or a factor of two on positive logarithmic axes.
    ////////////////////////////////////////////////////////////
    double xMin = std::numeric_limits<double>::quiet_NaN();

    ////////////////////////////////////////////////////////////
    /// @brief Explicit x-range maximum.
    ////////////////////////////////////////////////////////////
    double xMax = std::numeric_limits<double>::quiet_NaN();

    ////////////////////////////////////////////////////////////
    /// @brief Explicit y-range minimum.
    ////////////////////////////////////////////////////////////
    double yMin = std::numeric_limits<double>::quiet_NaN();

    ////////////////////////////////////////////////////////////
    /// @brief Explicit y-range maximum.
    ////////////////////////////////////////////////////////////
    double yMax = std::numeric_limits<double>::quiet_NaN();

    ////////////////////////////////////////////////////////////
    /// @brief Font for the legend/key.
    ////////////////////////////////////////////////////////////
    std::string keyFont = "Arial,20";

    ////////////////////////////////////////////////////////////
    /// @brief Whether confidence intervals render as y-error bars; applies only to four-column (x:y:low:high)
    ///        series.
    ////////////////////////////////////////////////////////////
    bool useErrorBarsForUncertainty = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to draw an unlabeled neutral dashed y=x reference line.
    ////////////////////////////////////////////////////////////
    bool displayLinearReference = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to enable a secondary y-axis for mixed-scale overlays.
    ////////////////////////////////////////////////////////////
    bool enableY2Axis = false;

    ////////////////////////////////////////////////////////////
    /// @brief Label for the secondary y-axis.
    ////////////////////////////////////////////////////////////
    std::string y2Label = "Fault Probability";

    ////////////////////////////////////////////////////////////
    /// @brief Whether to enable log scale on the y2-axis.
    ////////////////////////////////////////////////////////////
    bool y2LogScale = false;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit y2-range minimum; NaN means automatic.
    ////////////////////////////////////////////////////////////
    double y2Min = std::numeric_limits<double>::quiet_NaN();

    ////////////////////////////////////////////////////////////
    /// @brief Explicit y2-range maximum.
    ////////////////////////////////////////////////////////////
    double y2Max = std::numeric_limits<double>::quiet_NaN();

    ////////////////////////////////////////////////////////////
    /// @brief Fill pattern index for bar-based uncertainty or probability overlays.
    ////////////////////////////////////////////////////////////
    int barFillPattern = 6;

    ////////////////////////////////////////////////////////////
    /// @brief Width for box/bar plots. When @ref barBoxWidthIsRelative is true, width is a
    /// fraction of adjacent x spacing; otherwise width is in x-axis data units.
    ////////////////////////////////////////////////////////////
    double barBoxWidth = 0.8;

    ////////////////////////////////////////////////////////////
    /// @brief Whether @ref barBoxWidth is interpreted as relative gnuplot box width.
    ////////////////////////////////////////////////////////////
    bool barBoxWidthIsRelative = true;

    ////////////////////////////////////////////////////////////
    /// @brief Per-series style override map keyed by series index.
    ///
    /// Recognized overrides: points, linespoints, yerrorbars, boxes, filledcurves,
    /// linespoints-key (plain curve with a combined line/marker legend sample).
    /// Other values use the column-count-based default style.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::string> dataSeriesStyles;

    ////////////////////////////////////////////////////////////
    /// @brief Optional GNUplot marker type per series; defaults to a filled circle; zero hides markers.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, int> dataSeriesPointTypes;

    ////////////////////////////////////////////////////////////
    /// @brief Per-series axis override map keyed by series index.
    ///
    /// Supported values: x1y1, x1y2.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::string> dataSeriesAxes;

    ////////////////////////////////////////////////////////////
    /// @brief Optional sample-count labels above fault-count columns.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::size_t, std::string>> faultCountTrialCountLabels;

    ////////////////////////////////////////////////////////////
    /// @brief Data series descriptors to add to the visualization.
    ////////////////////////////////////////////////////////////
    std::vector<std::tuple<
        std::string,  // data file path
        std::string,  // column specification (e.g. "1:2" for columns 1 and 2)
        std::string,  // legend label (empty means notitle)
        std::string,  // hexadecimal color code
        int  // gnuplot dashtype (non-negative; -1 means omit `dt`, solid line)
        >>
        dataFileInfo;
};

////////////////////////////////////////////////////////////
/// @brief Handles the full visualization pipeline for a simulation run.
///
/// Dispatches each configured sweep factor to its figure family. FaultCount figures are produced only when
/// StabilizerState is among the configured simulators, since only that backend records fault-count strata.
///
/// `SweepFactors` entries and the figures they produce:
/// - `ChannelInfidelity`, `ChannelInfidelity(WRST)` (worst-case) or `ChannelInfidelity(AVG)` (average): the logical
///   metric against physical channel infidelity in that metric, worst-case when none is given
///   (VisualizeChannelInfidelitySweepCurves()).
/// - `FaultCount`: the logical fidelity F(k) given k faults against k, whatever `LogicalMetric` is, with fault-count
///   probability bars on a second axis, read from the collated fault-count products (FaultCountData).
///   `FaultCount(a:b)` shows at least counts a to b, `FaultCount(N)` the N most probable counts and a decimal such as
///   `FaultCount(0.001)` the counts whose probability exceeds it (ComputeSignificantFaultCountRange()). Rejecting
///   encodings also get acceptance figures (VisualizeFaultCountInternal()).
/// - `Encoding(Distance)`: the logical metric against code distance at each physical-metric value, one curve per
///   code family (Encoding::GetRelevantEncodingInfo()); encodings without a code distance, such as None and CliNR,
///   are rejected.
/// - `Circuit(QubitCount)` or `Circuit(Depth)`: the logical metric against circuit width or depth
///   (VisualizeSweepFactorCurves()).
/// - `CircuitDiagrams` or `CircuitDiagrams(N)`: diagrams of up to N (default 10) replayed saved trials per context
///   and source; `CircuitDiagrams(0)` draws none (VisualizeCircuitDiagrams()).
/// - `QuasiDistribution` and `SamplingDistribution`: each channel's signed decomposition or its sampling distribution,
///   both in full and renormalized without the identity term (VisualizeDistributions()).
/// - `ChannelStrength`, `FaultProbability`, `Negativity`, `ProxyNegativity`, `StratifiedTrialWeight` and
///   `RejectionRanges`: channel and sampling diagnostics (the matching Visualize functions below).
///
/// The channel diagnostics also accept a `(WRST)` or `(AVG)` metric; without one they use worst-case infidelity.
///
/// @param cfg Configuration object containing parameters and paths for visualization.
////////////////////////////////////////////////////////////
void Visualization(const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Returns the canonical physical metric identifier for channel plots.
///
/// @param attribute Optional physical metric attribute from a parameterized identifier.
/// @param context Caller label used in error messages.
/// @return Canonical physical metric identifier.
/// @throws std::invalid_argument If the attribute is unsupported.
////////////////////////////////////////////////////////////
std::string CanonicalChannelPhysicalMetric(const std::string& attribute, const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Validates that a physical sweep factor exactly matches its parsed form.
///
/// @param sweepFactor Original sweep-factor string.
/// @param sweepFactorRoot Parsed sweep-factor root.
/// @param sweepFactorAttribute Parsed sweep-factor attribute.
/// @throws std::invalid_argument If the original factor contains unsupported syntax.
////////////////////////////////////////////////////////////
void RequireExactPhysicalSweepFactor(
    const std::string& sweepFactor,
    const std::string& sweepFactorRoot,
    const std::string& sweepFactorAttribute);

////////////////////////////////////////////////////////////
/// @brief Converts stored channel metric values to the requested display metric.
///
/// @param noise Noise family used to resolve channel conversions.
/// @param value Stored physical metric value.
/// @param storedPhysicalMetric Metric represented by `value`.
/// @param requestedPhysicalMetric Metric requested for plotting.
/// @return Converted value, or NaN for absolute metric values, an empty localized schedule, a nonfinite
///         conversion, or disagreeing active mappings.
/// @throws std::invalid_argument If the metric conversion is unsupported.
/// @throws std::runtime_error If the initialized localized schedule is inconsistent.
////////////////////////////////////////////////////////////
double ConvertChannelPhysicalMetricValue(
    const Noise& noise,
    double value,
    const std::string& storedPhysicalMetric,
    const std::string& requestedPhysicalMetric);

////////////////////////////////////////////////////////////
/// @brief Produces logical metric plots against a requested physical channel metric.
///
/// Missing, unreadable or malformed fitted series are skipped, as are series in a collated folder whose saved
/// collation settings are missing or differ from @p cfg (CollatedFolderIsCurrent()); an unreadable series counts as
/// missing. The skip summary prints only when Verbose() holds. Each estimator remains a separate series.
///
/// @param cfg Fully-initialized Configurator.
/// @param requestedPhysicalMetric Physical metric to display on the x-axis.
////////////////////////////////////////////////////////////
void VisualizeChannelInfidelitySweepCurves(const Configurator& cfg, const std::string& requestedPhysicalMetric);

////////////////////////////////////////////////////////////
/// @brief Produces plots that sweep over specified parameters at fixed noise parameters.
///
/// Reads fitted component statistics and averages components sharing a sweep value,
/// propagating their uncertainty. Missing or unreadable files, NaN statistics and collated folders whose saved
/// collation settings are missing or differ from @p cfg (CollatedFolderIsCurrent()) are skipped; the skip count
/// prints only when Verbose() holds.
///
/// @param cfg Configurator with experiment grid.
/// @param sweepFactorRoot Sweep factor type (e.g. "Encoding", "Circuit").
/// @param sweepFactorAttribute Attribute to sweep over: "QubitCount" or "Depth" for "Circuit", "Distance" for
///        "Encoding".
/// @throws std::invalid_argument If @p sweepFactorAttribute is not supported for @p sweepFactorRoot.
////////////////////////////////////////////////////////////
void VisualizeSweepFactorCurves(
    const Configurator& cfg,
    const std::string& sweepFactorRoot,
    const std::string& sweepFactorAttribute);

////////////////////////////////////////////////////////////
/// @brief Plots physical metric values against their resolved channel strengths for each active arity.
///
/// The vertical axis uses achieved channel infidelity in the selected metric.
/// For ScaledComposition this is the composite infidelity, while strength is the
/// reference child infidelity. Sweep bounds are resolved separately for each arity.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound of the physical-metric sweep.
/// @param maxNoiseParameter Upper bound of the physical-metric sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param decompositionApproximationTolerance Relative Pauli-transfer-matrix (PTM) allowance used by
///        quasi-distribution diagnostics and cache paths.
/// @param darkMode Whether to use a dark background and light neutral foregrounds.
////////////////////////////////////////////////////////////
void VisualizeChannelStrength(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    double decompositionApproximationTolerance = 0.0,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Plots total nonidentity sampling probability for each channel and active arity.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param decompositionApproximationTolerance Relative PTM allowance used by
///        quasi-distribution diagnostics and cache paths.
/// @param darkMode Whether to use a dark background and light neutral foregrounds.
////////////////////////////////////////////////////////////
void VisualizeFaultProbability(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    double decompositionApproximationTolerance = 0.0,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Plots the sum of absolute negative quasi-probabilities for each channel and active arity.
///
/// Points with failed metric conversion/decomposition or zero negativity are omitted.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param decompositionApproximationTolerance Relative PTM allowance used by
///        quasi-distribution diagnostics and cache paths.
/// @param darkMode Whether to use a dark background and light neutral foregrounds.
////////////////////////////////////////////////////////////
void VisualizeNegativity(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    double decompositionApproximationTolerance = 0.0,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Plots negativity divided by one minus the identity quasi-probability.
///
/// Points with failed metric conversion/decomposition or zero proxy negativity are omitted.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param verbose True to print per-channel maximum proxy-negativity.
/// @param decompositionApproximationTolerance Relative PTM allowance used by
///        quasi-distribution diagnostics and cache paths.
/// @param darkMode Whether to use a dark background and light neutral foregrounds.
////////////////////////////////////////////////////////////
void VisualizeProxyNegativity(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    bool verbose = false,
    double decompositionApproximationTolerance = 0.0,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Plots the weight magnitude (1 + 2 proxy negativity)^k at physical metric 1e-5.
///
/// Each series stops at the first weight at least 1e6 or at k=999.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound used to construct the noise family.
/// @param maxNoiseParameter Upper bound used to construct the noise family.
/// @param resolution Resolution used to construct the noise family; no physical-metric sweep is plotted.
/// @param physicalMetric Metric used to interpret the fixed reference value 1e-5.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param decompositionApproximationTolerance Relative PTM allowance used by
///        quasi-distribution diagnostics and cache paths.
/// @param darkMode Whether to use a dark background and light neutral foregrounds.
////////////////////////////////////////////////////////////
void VisualizeStratifiedTrialWeight(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    double decompositionApproximationTolerance = 0.0,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Produces RejectionRanges visualization plots.
///
/// Initializes relative-metric configurations and displays their reference coverage.
/// Disabled rejection sampling, absolute metrics, and failed configurations are skipped; their counts and each
/// failure print only when Verbose() holds.
///
/// @param cfg Complete configuration used to initialize each circuit-specific localization.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @throws std::runtime_error If the combined data output cannot be opened.
////////////////////////////////////////////////////////////
void VisualizeRejectionRanges(const Configurator& cfg, const std::string& physicalMetric);

////////////////////////////////////////////////////////////
/// @brief Visualizes sampling or quasi-distributions for quantum noise channels.
///
/// @param noises Noise schemes used to discover unique channel identifiers.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param distributionType Distribution type ("SamplingDistribution" or "QuasiDistribution").
/// @param normalize Whether to remove identity and divide remaining weights by one minus its weight.
/// @param decompositionApproximationTolerance Relative PTM allowance used by
///        the selected distribution and its cache path.
/// @param darkMode Whether to use a dark background and light neutral foregrounds.
////////////////////////////////////////////////////////////
void VisualizeDistributions(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const std::string& distributionType,
    bool normalize = true,
    double decompositionApproximationTolerance = 0.0,
    bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Builds a fully-formed GNUplot script string.
///
/// Resets session state and closes the output, so returned scripts may be
/// concatenated to render independent plots in one process. A legend with more than 12 labeled series moves below
/// the plot in two columns, and PNG and SVG canvases grow taller so the graph keeps its size.
///
/// @param cfg Plot configuration containing output filename, axis labels, tic settings, log-scale flags,
///            range limits, legend font, and data-series tuples.
/// @param withBoxes Flag to indicate whether to use boxes for the plot.
/// @return GNUplot command string ready for execution.
/// @throws std::invalid_argument If a series without a points, linespoints, yerrorbars, boxes or filledcurves style
///         override has a column specification other than 2 or 3 columns, or 4 columns with
///         PlotCommandConfig::useErrorBarsForUncertainty set, or if a quoted file name, label or font contains a
///         line break.
////////////////////////////////////////////////////////////
std::string BuildGnuplotCommand(const PlotCommandConfig& cfg, bool withBoxes = false);

////////////////////////////////////////////////////////////
/// @brief Executes GNUplot commands from a C++ string.
///
/// Serializes pipe creation and marks each input stream close-on-exec so concurrent
/// renderers do not retain one another's input pipes. Rendering proceeds independently.
/// Each child receives its own TMPDIR under LogsDirectory/Temporary without changing
/// the parent environment; that scratch directory is removed when the child finishes.
///
/// @param gnuplotCommands Full GNUplot command string.
/// @note Runs the GNUplot renderer that FaultSim builds in its build tree.
/// @throws std::runtime_error If pipe setup, writing, or the renderer exit status indicates failure.
////////////////////////////////////////////////////////////
void ExecuteGnuplotCommand(const std::string& gnuplotCommands);

////////////////////////////////////////////////////////////
/// @brief Executes independent gnuplot scripts after their input files have been closed.
///
/// Uses parallel execution, waits for all scripts, and reports
/// the first captured failure in input order. Scripts must write distinct outputs.
/// An empty queue renders nothing; a captured failure does not cancel other scripts.
/// Uses @c par because renderer launch locks a mutex
/// and process I/O blocks.
/// Plotting inputs and generated outputs are staged under LogsDirectory/Temporary.
/// Completed outputs are published atomically to their original destinations.
///
/// @param commands Complete scripts referencing immutable input files.
///                 Each script may concatenate multiple self-contained plots.
/// @throws std::runtime_error If any renderer fails.
////////////////////////////////////////////////////////////
void ExecuteGnuplotCommands(const std::vector<std::string>& commands);

////////////////////////////////////////////////////////////
/// @brief Produces fault-count expectation, variance and acceptance plots per component and composite lane.
///
/// Acceptance plots are written only when acceptance diagnostics exist. Shares styles across reference
/// groups, prepares distinct strength directories in parallel, then renders their scripts with the
/// parallel execution policy. When a composite or other non-leaf target has no fault-count product at a strength,
/// its existing expectation, variance and acceptance figures (and the acceptance script) there are deleted; a
/// missing product of a concrete leaf whose strength directory exists is an error. A target whose collated folder
/// exists but whose saved collation settings are missing or differ from @p cfg (CollatedFolderIsCurrent()), and a
/// product that cannot be read, are treated as having no products: a concrete leaf is skipped, and a composite or
/// other non-leaf target's figures are deleted as above. The skip count prints only when Verbose() holds.
///
/// @param cfg Fully-initialized configurator.
/// @param sweepFactorAttribute Optional `FaultCount(...)` sweep attribute.
/// @throws std::invalid_argument If @p cfg names no estimator.
/// @throws std::runtime_error If a concrete leaf's strength directory exists but its fault-count product does not.
////////////////////////////////////////////////////////////
void VisualizeFaultCountInternal(const Configurator& cfg, const std::string& sweepFactorAttribute = "");

////////////////////////////////////////////////////////////
/// @brief Reuses decoder selections supported by every concrete component of a plot target.
///
/// @param cfg Configuration providing requested decoders and the physical-metric range.
/// @param encoding Encoding identifier, possibly a composite parent.
/// @param circuit Circuit identifier, possibly a composite parent.
/// @param selections Selection cache owned by the current visualization invocation, keyed by (encoding, circuit).
/// @return Supported requested entries, without warning output.
////////////////////////////////////////////////////////////
const std::vector<std::string>& GetVisualizationDecoders(
    const Configurator& cfg,
    const std::string& encoding,
    const std::string& circuit,
    std::map<std::pair<std::string, std::string>, std::vector<std::string>>& selections);

#endif  // VISUALIZATION_HPP
