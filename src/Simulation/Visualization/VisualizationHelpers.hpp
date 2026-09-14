////////////////////////////////////////////////////////////
/// @file VisualizationHelpers.hpp
/// @brief Internal plotting helpers for visualization implementations and focused tests.
///
/// These declarations are not part of the main visualization API. They are kept
/// separate from Visualization.hpp so ordinary call sites only include the public
/// plotting entry points.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef VISUALIZATION_HELPERS_HPP
#define VISUALIZATION_HELPERS_HPP

#include <Simulation/Visualization/Visualization.hpp>
#include <Simulation/Utility/Types.hpp>

#include <cstddef>
#include <filesystem>
#include <ostream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Resolves black/white names and six-digit grayscale RGB colors for the selected theme.
///
/// Dark mode reverses these neutral intensities; all other color strings pass through unchanged.
/// @param color GNUplot color name or hexadecimal RGB color.
/// @param darkMode Whether to use a dark background.
/// @return Resolved color string.
////////////////////////////////////////////////////////////
std::string ThemePlotColor(const std::string& color, bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Writes neutral colors for GNUplot borders, ticks, titles, and axis labels.
///
/// Call after terminal selection. Callers set the background, legend, grid, and series styles.
/// @param out Destination script stream.
/// @param darkMode Whether to use white foregrounds on black.
////////////////////////////////////////////////////////////
void WriteGnuplotTheme(std::ostream& out, bool darkMode);

////////////////////////////////////////////////////////////
/// @brief Defines semantic circuit colors and sets an opaque LaTeX page background.
///
/// Requires xcolor, directly or through TikZ.
/// @param out Destination LaTeX stream.
/// @param darkMode Whether to use a black page and light neutral elements.
////////////////////////////////////////////////////////////
void WriteLatexTheme(std::ostream& out, bool darkMode);

////////////////////////////////////////////
/// Maps file-extension to GNUplot terminal keyword.
////////////////////////////////////////////
inline const std::unordered_map<std::string, std::string> PLOT_EXTENSIONS{
    {"png", "pngcairo"},
    {"pdf", "pdfcairo"},
    {"svg", "svg"}};

////////////////////////////////////////////
/// @brief Default color palette cycled across generated plot series.
////////////////////////////////////////////
inline const std::vector<std::string> COLORS = {
    "#FF0000", "#0000FF", "#FFA500", "#FF00FF", "#00FFFF", "#00FFA5", "#A500FF", "#00FF00", "#00A5FF"};

////////////////////////////////////////////
/// @brief Dash-pattern codes cycled when extra line styles are required.
////////////////////////////////////////////
inline const std::vector<int> DASH_TYPES = {1, 2, 3, 4, 5, 6};

////////////////////////////////////////////
/// @brief Default number of histogram bins.
////////////////////////////////////////////
constexpr int BINS = 50;

////////////////////////////////////////////////////////////
/// @struct LogTic
/// @brief Intermediate GNUplot log-scale tic description.
///
/// Represents one generated tic value, optional label, and major/minor level
/// before it is formatted into a GNUplot `set tics` command.
////////////////////////////////////////////////////////////
struct LogTic {
    ///////////////////////////////////////////
    /// @brief Numeric tic value.
    ///////////////////////////////////////////
    double value;

    ///////////////////////////////////////////
    /// @brief Optional tic label.
    ///////////////////////////////////////////
    std::string label;

    ///////////////////////////////////////////
    /// @brief GNUplot tic level, where 0 is a major tic.
    ///////////////////////////////////////////
    int level;
};

////////////////////////////////////////////////////////////
/// @brief Complements a fault-count expectation series in place.
///
/// This maps the mean column to `1 - mean` and, when present, flips the
/// lower/upper confidence interval columns consistently, clamping transformed values
/// to [0,1]. Expects mean in column 1 and bounds in columns 3 and 4; variance is unchanged.
///
/// @param[in,out] series Columnar fault-count series to complement.
////////////////////////////////////////////////////////////
void ComplementFaultCountExpectationSpace(
    std::vector<std::vector<double>>& series);

////////////////////////////////////////////////////////////
/// @brief Validates fault-count expectation plot columns and confidence bands.
///
/// @param plotSeries Columns `{faultCount, mean, lowerCI, upperCI}`.
/// @param context Caller label used in error messages.
/// @throws std::invalid_argument if column shape is invalid.
/// @throws std::runtime_error if a confidence band is malformed.
////////////////////////////////////////////////////////////
void ValidateFaultCountExpectationPlotSeries(
    const std::vector<std::vector<double>>& plotSeries,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Extracts integer fault-count coordinates from a collated series.
///
/// @param collatedSeries Collated columns with fault count in column 0.
/// @return Rounded integer fault-count grid in input order, or empty if any rounded value is negative.
////////////////////////////////////////////////////////////
std::vector<std::size_t> FaultCountGrid(
    const std::vector<std::vector<double>>& collatedSeries);

////////////////////////////////////////////////////////////
/// @brief Returns whether all component plot series share the same fault-count grid.
///
/// @param seriesByComponent Plot series keyed by component circuit.
/// @param componentsWithData Components expected to provide data.
/// @return True when at least one listed component is present and all present components
///         have the same nonempty grid. Missing components are skipped.
////////////////////////////////////////////////////////////
bool ComponentFaultCountGridsAlign(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& seriesByComponent,
    const std::vector<std::string>& componentsWithData);

////////////////////////////////////////////////////////////
/// @brief Returns whether two floating-point values are equal at plotting tolerance.
///
/// @param lhs Left-hand value.
/// @param rhs Right-hand value.
/// @return True when the difference is at most 1e-10 times max(1, abs(lhs), abs(rhs)).
////////////////////////////////////////////////////////////
bool ApproximatelyEqual(
    double lhs,
    double rhs);

////////////////////////////////////////////////////////////
/// @brief Returns whether a value falls within a bounded axis range at plotting tolerance.
///
/// @param value Candidate axis value.
/// @param axisMin Lower axis bound.
/// @param axisMax Upper axis bound.
/// @return True when the value is inside the tolerated range.
////////////////////////////////////////////////////////////
bool InRange(
    double value,
    double axisMin,
    double axisMax);

////////////////////////////////////////////////////////////
/// @brief Formats a numeric value for a GNUplot command.
///
/// @param value Numeric value to format.
/// @return String formatted with enough precision for plotting.
////////////////////////////////////////////////////////////
std::string FormatGnuplotValue(
    double value);

////////////////////////////////////////////////////////////
/// @brief Formats a log-scale tic label using a printf-style format.
///
/// @param value Numeric tic value.
/// @param labelFormat printf-style format, or empty for `%g`.
/// @return Formatted tic label.
////////////////////////////////////////////////////////////
std::string FormatTicLabel(
    double value,
    const std::string& labelFormat);

////////////////////////////////////////////////////////////
/// @brief Adds or merges a log-scale tic into a tic collection.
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
/// @param axisMin Positive finite lower axis bound.
/// @param axisMax Positive finite upper axis bound.
/// @param labelFormat printf-style format used for labeled major tics.
/// @return Parenthesized GNUplot tic specification, or empty when bounds are invalid.
////////////////////////////////////////////////////////////
std::string BuildLogScaleTics(
    double axisMin,
    double axisMax,
    const std::string& labelFormat);

////////////////////////////////////////////////////////////
/// @brief Maps collated infidelity statistics to sweep-plot fidelity or infidelity axes.
///
/// @param plotInfidelity If true, leave infidelity unchanged; if false, convert to fidelity.
/// @param[in,out] mean Point estimate.
/// @param[in,out] lowerCi Lower confidence bound.
/// @param[in,out] upperCi Upper confidence bound.
////////////////////////////////////////////////////////////
void MapCollatedInfidelityToSweepPlotMetric(
    bool plotInfidelity,
    double& mean,
    double& lowerCi,
    double& upperCi);

////////////////////////////////////////////////////////////
/// @brief Produces fault-count expectation and variance plots per component and composite lane.
/// @details Prepares data sequentially, then renders independent scripts for each reference
///          group using the configured parallel-execution setting.
///
/// @param cfg Fully-initialized configurator.
/// @param sweepFactorAttribute Optional `FaultCount(...)` sweep attribute.
////////////////////////////////////////////////////////////
void VisualizeFaultCountInternal(
    const Configurator& cfg,
    const std::string& sweepFactorAttribute = "");

////////////////////////////////////////////////////////////
/// @brief Loads collated fault-count series for all components at one reference noise parameter.
///
/// @param inputDir Directory containing collated data files.
/// @param componentCircuitConfigs Component circuit names to inspect.
/// @param encoding Encoding name.
/// @param noise Noise name.
/// @param physicalMetric Physical metric used by the stored run.
/// @param decoder Decoder name.
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative PTM allowance encoded
///        in the experiment path.
/// @param referenceNoiseParameter Reference noise parameter.
/// @param estimators Estimators to load.
/// @param exactByEstimator Output exact series keyed by estimator and circuit.
/// @param fitByEstimator Output fit series keyed by estimator and circuit.
////////////////////////////////////////////////////////////
void LoadFaultCountCollatedMaps(
    const std::filesystem::path& inputDir,
    const std::vector<std::string>& componentCircuitConfigs,
    const std::string& encoding,
    const std::string& noise,
    const std::string& physicalMetric,
    const std::string& decoder,
    NoisePlacement noisePlacement,
    double decompositionApproximationTolerance,
    double referenceNoiseParameter,
    const std::vector<std::string>& estimators,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator);

////////////////////////////////////////////////////////////
/// @brief Appends per-stratum trial counts to exact collated series when missing from disk.
///
/// @param componentCircuit Component circuit name.
/// @param componentEncoding Component encoding name.
/// @param noise Noise name.
/// @param physicalMetric Physical metric used by the stored run.
/// @param decoder Decoder name.
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative PTM allowance encoded
///        in the experiment path.
/// @param referenceNoiseParameter Reference noise parameter.
/// @param exactByEstimator Exact collated series to augment.
////////////////////////////////////////////////////////////
void AugmentFaultCountCollatedMapsWithTrialCounts(
    const std::string& componentCircuit,
    const std::string& componentEncoding,
    const std::string& noise,
    const std::string& physicalMetric,
    const std::string& decoder,
    NoisePlacement noisePlacement,
    double decompositionApproximationTolerance,
    double referenceNoiseParameter,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator);

////////////////////////////////////////////////////////////
/// @brief Returns whether composite fault-count plots may be averaged across components.
///
/// @param exactByEstimator Collated exact series keyed by estimator then circuit.
/// @param fitByEstimator Collated fit series keyed by estimator then circuit.
/// @param componentsWithData Component circuits that have exact collated data.
/// @param estimators Estimators to inspect.
/// @return True when more than one component is listed and each nonempty estimator map
///         has aligned full grids among its available components. Missing entries are skipped;
///         at least one usable estimator map is required.
////////////////////////////////////////////////////////////
bool CanAggregateFaultCountAcrossComponents(
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator,
    const std::vector<std::string>& componentsWithData,
    const std::vector<std::string>& estimators);

////////////////////////////////////////////////////////////
/// @brief Aggregates component fault-count maps into the parent composite circuit key.
///
/// @param circuitConfig Parent circuit key.
/// @param estimators Estimators to aggregate.
/// @param confidenceLevel Confidence level used to reconstruct aggregate CIs.
/// @param exactByEstimator Exact maps to update.
/// @param fitByEstimator Fit maps to update.
////////////////////////////////////////////////////////////
void AggregateCompositeFaultCountMaps(
    const std::string& circuitConfig,
    const std::vector<std::string>& estimators,
    double confidenceLevel,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator);

////////////////////////////////////////////////////////////
/// @brief Writes plot data and prepares expectation and variance scripts for one circuit target.
/// @details Does not start a renderer. Data files are closed before the scripts are returned.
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
/// @param probabilityDataFile Unused; filtered probability data use a generated path under targetChannelDir.
/// @param exactByEstimator Exact collated data.
/// @param fitByEstimator Fit collated data.
/// @param trialCountSourceCircuits Circuits supplying trial-count labels.
/// @param trialCountLookupEstimator Estimator used to read the shared trial-count metadata.
/// @param referenceNoiseParameter Reference noise parameter.
/// @param coverageTarget Target cumulative mass coverage.
/// @param sweepFactorAttribute Optional `FaultCount(...)` sweep attribute.
/// @param zeroVarianceTolerance Variance threshold for assumed strata.
/// @param probabilitySeriesLabel Label for the probability series.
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
    const std::filesystem::path& probabilityDataFile,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator,
    const std::vector<std::string>& trialCountSourceCircuits,
    const std::string& trialCountLookupEstimator,
    double referenceNoiseParameter,
    double coverageTarget,
    const std::string& sweepFactorAttribute,
    double zeroVarianceTolerance,
    const std::string& probabilitySeriesLabel = "P(k)");

////////////////////////////////////////////////////////////
/// @brief Builds gnuplot labels for exact-estimator sample counts by fault count.
///
/// @param exactByEstimator Collated exact series keyed by estimator then circuit.
/// @param estimator Estimator whose trial-count column is used.
/// @param sourceCircuits Component circuits to include.
/// @param xMin Lower gnuplot x bound.
/// @param xMax Upper gnuplot x bound.
/// @return `(k, label)` pairs with the rounded average of available positive component
///         sample counts, not their sum.
////////////////////////////////////////////////////////////
std::vector<std::pair<std::size_t, std::string>> BuildFaultCountTrialCountLabels(
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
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
std::vector<std::vector<double>> FilterNonNegativeXSeries(
    const std::vector<std::vector<double>>& inSeries);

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
/// Explicit attributes select a fixed a:b interval, the N most probable counts, or counts
/// exceeding a probability threshold. Automatic mode covers the requested fraction of
/// non-excluded mass and always includes up to three most probable counts.
///
/// @param probabilitySeries Probability columns `{k, P(k)}`.
/// @param varianceByFaultCount Exact variance indexed by fault count.
/// @param expectationByFaultCount Exact mean indexed by fault count (ideal-stratum detection).
/// @param coverageTarget Target mass coverage in `(0, 1]` for auto mode.
/// @param faultCountRangeAttribute Optional `FaultCount(...)` sweep attribute.
/// @param zeroVarianceTolerance Strata at or below this variance are excluded.
/// @return Inclusive plotting range with half-step padding.
/// @throws std::invalid_argument if `faultCountRangeAttribute` is malformed.
////////////////////////////////////////////////////////////
std::pair<double, double> ComputeSignificantFaultCountRange(
    const std::vector<std::vector<double>>& probabilitySeries,
    const std::unordered_map<std::size_t, double>& varianceByFaultCount,
    const std::unordered_map<std::size_t, double>& expectationByFaultCount,
    double coverageTarget,
    const std::string& faultCountRangeAttribute = "",
    double zeroVarianceTolerance = 1e-12);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Build a pipe-separated subtitle listing the active mono factors.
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
//////////////////////////////////////////////////////////////////////////////////////////////////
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
/// @brief Converts a HEX color string to an RGB tuple.
///
/// @param hexColor Nonempty valid `#RRGGBB` string; input syntax is not validated.
/// @return RGB tuple of integer values.
////////////////////////////////////////////////////////////
std::tuple<int, int, int> HEXtoRGB(
    const std::string& hexColor);

////////////////////////////////////////////////////////////
/// @brief Converts an RGB tuple to HEX string.
///
/// @param rgb Tuple of integer components in [0,255]; values are not clamped.
/// @return Uppercase `#RRGGBB` string for valid component values.
////////////////////////////////////////////////////////////
std::string RGBtoHEX(
    const std::tuple<int, int, int>& rgb);

////////////////////////////////////////////////////////////
/// @brief Converts RGB to HSV color space.
///
/// @param rgb Tuple of integer components in [0,255].
/// @return HSV tuple with hue in degrees [0,360) and saturation/value in [0,1].
////////////////////////////////////////////////////////////
std::tuple<double, double, double> RGBtoHSV(
    const std::tuple<int, int, int>& rgb);

////////////////////////////////////////////////////////////
/// @brief Converts HSV to RGB color space.
///
/// @param hsv Hue in degrees [0,360), saturation/value in [0,1]; inputs are not normalized.
/// @return Rounded integer RGB components in [0,255] for valid input.
////////////////////////////////////////////////////////////
std::tuple<int, int, int> HSVtoRGB(
    const std::tuple<double, double, double>& hsv);

////////////////////////////////////////////////////////////
/// @brief Generates hue-preserving saturation/value variants around a base HEX color.
///
/// Inserts the original color between variants using saturation from 0.5 toward 1 and
/// variants using value from 1 toward 0.5. These are not guaranteed to be lighter/darker
/// than an arbitrary base color.
///
/// @param hexColor Base color in HEX.
/// @param numShades Total number of shades to generate.
/// @return Vector of HEX color strings.
/// @throws std::invalid_argument If @p numShades is zero.
////////////////////////////////////////////////////////////
std::vector<std::string> GetColorShades(
    const std::string& hexColor,
    std::size_t numShades);

////////////////////////////////////////////////////////////
/// @brief Builds a fault-count-to-variance map from collated columns.
///
/// @param collatedSeries Columnar collated data.
/// @return Variance indexed by integer fault count.
////////////////////////////////////////////////////////////
std::unordered_map<std::size_t, double> BuildVarianceByFaultCountFromCollatedData(
    const std::vector<std::vector<double>>& collatedSeries);

////////////////////////////////////////////////////////////
/// @brief Returns whether a fault-count stratum has zero or negligible variance.
///
/// @param faultCount Integer fault count.
/// @param varianceByFaultCount Variance by fault count.
/// @param zeroVarianceTolerance Variance threshold.
/// @return True when variance is known and at or below the tolerance.
////////////////////////////////////////////////////////////
bool IsZeroVarianceStratum(
    std::size_t faultCount,
    const std::unordered_map<std::size_t, double>& varianceByFaultCount,
    double zeroVarianceTolerance);

////////////////////////////////////////////////////////////
/// @brief Returns gnuplot x bounds spanning all fault counts in a probability series.
///
/// @param probabilitySeries Probability columns `{k, P(k)}`.
/// @return `{min(k) - 0.5, max(k) + 0.5}`, or `{0, 0}` when empty.
////////////////////////////////////////////////////////////
std::pair<double, double> ProbabilitySeriesFullBounds(
    const std::vector<std::vector<double>>& probabilitySeries);

////////////////////////////////////////////////////////////
/// @brief Splits P(k) mass into eligible strata and excluded zero-variance mass.
///
/// Excludes k=0, means matching the k=0 mean within tolerance, and known variances at
/// or below tolerance. The mean-match exclusion does not require a small variance.
///
/// @param probabilitySeries Probability columns `{k, P(k)}`.
/// @param varianceByFaultCount Exact variance by fault count.
/// @param expectationByFaultCount Exact mean by fault count for ideal-stratum detection.
/// @param zeroVarianceTolerance Variance exclusion threshold.
/// @param excludedMassOut Sum of P(k) over excluded ideal / zero-variance strata.
/// @return Pairs `(k, P(k))` for non-excluded positive probability strata.
////////////////////////////////////////////////////////////
std::vector<std::pair<std::size_t, double>> CollectNonExcludedProbabilityMass(
    const std::vector<std::vector<double>>& probabilitySeries,
    const std::unordered_map<std::size_t, double>& varianceByFaultCount,
    const std::unordered_map<std::size_t, double>& expectationByFaultCount,
    double zeroVarianceTolerance,
    double& excludedMassOut);

#endif  // VISUALIZATION_HELPERS_HPP
