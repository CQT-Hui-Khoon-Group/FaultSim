////////////////////////////////////////////////////////////
/// @file Visualization.hpp
/// @brief Public plotting API for quantum error correction analysis.
///
/// This header declares the public visualization entry points used to generate
/// GNUplot-backed reports from simulation results.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef VISUALIZATION_HPP
#define VISUALIZATION_HPP

#include <cstddef>
#include <limits>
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
///
/// This structure contains all the parameters needed to generate a complete
/// GNUplot script, including terminal settings, axis configuration, data
/// series information, and output formatting options.
////////////////////////////////////////////////////////////
struct PlotCommandConfig {
    ///////////////////////////////////////////
    /// Output format key; determines GNUplot terminal.
    ///////////////////////////////////////////
    std::string plotExtension = "png";

    ///////////////////////////////////////////
    /// Font spec "Family,Size" passed to GNUplot's *enhanced* terminal.
    ///////////////////////////////////////////
    std::string plotFont = "Arial,32";

    ///////////////////////////////////////////
    /// Canvas size in pixels "W,H" (accepted by most Cairo terminals).
    ///////////////////////////////////////////
    std::string plotSize = "3240,1440";

    ///////////////////////////////////////////
    /// Destination filename, including extension.
    ///////////////////////////////////////////
    std::string imageFilename;

    ///////////////////////////////////////////
    /// Title first half + y-axis label.
    ///////////////////////////////////////////
    std::string dependentVariable = "Logical Fidelity";

    ///////////////////////////////////////////
    /// Title second half + x-axis label.
    ///////////////////////////////////////////
    std::string independentVariable;

    ///////////////////////////////////////////
    /// Optional second-line title ("Encoding: … | Noise: …" etc.).
    ///////////////////////////////////////////
    std::string subtitle;

    ///////////////////////////////////////////
    /// *printf*-style y-axis tic label format; empty → GNUplot default.
    ///////////////////////////////////////////
    std::string yLabelFormat = "%1.1e";

    ///////////////////////////////////////////
    /// *printf*-style x-axis tic label format.
    ///////////////////////////////////////////
    std::string xLabelFormat = "%1.1e";

    ///////////////////////////////////////////
    /// Explicit x-tic specification; empty ⇒ *set xtics auto*.
    ///////////////////////////////////////////
    std::string xTics;

    ///////////////////////////////////////////
    /// Explicit y-tic specification; empty ⇒ *set ytics auto*.
    ///////////////////////////////////////////
    std::string yTics;

    ///////////////////////////////////////////
    /// Minor x-tics definition; empty ⇒ none.
    ///////////////////////////////////////////
    std::string xMinorTics;

    ///////////////////////////////////////////
    /// Minor y-tics definition; empty ⇒ none.
    ///////////////////////////////////////////
    std::string yMinorTics;

    ///////////////////////////////////////////
    /// Enable log-scale on y axis.
    ///////////////////////////////////////////
    bool yLogScale = true;

    ///////////////////////////////////////////
    /// Enable log-scale on x axis.
    ///////////////////////////////////////////
    bool xLogScale = true;

    ///////////////////////////////////////////
    /// Explicit x-range minimum (NaN ⇒ automatic).
    ///////////////////////////////////////////
    double xMin = std::numeric_limits<double>::quiet_NaN();

    ///////////////////////////////////////////
    /// Explicit x-range maximum.
    ///////////////////////////////////////////
    double xMax = std::numeric_limits<double>::quiet_NaN();

    ///////////////////////////////////////////
    /// Explicit y-range minimum.
    ///////////////////////////////////////////
    double yMin = std::numeric_limits<double>::quiet_NaN();

    ///////////////////////////////////////////
    /// Explicit y-range maximum.
    ///////////////////////////////////////////
    double yMax = std::numeric_limits<double>::quiet_NaN();

    ///////////////////////////////////////////
    /// Font for the legend/key (outside right by default).
    ///////////////////////////////////////////
    std::string keyFont = "Arial,20";

    ///////////////////////////////////////////
    /// Render confidence intervals as y-error bars instead of filled regions.
    ///////////////////////////////////////////
    bool useErrorBarsForUncertainty = false;

    ///////////////////////////////////////////
    /// Draw an unlabeled black dashed y=x reference line.
    ///////////////////////////////////////////
    bool displayLinearReference = false;

    ///////////////////////////////////////////
    /// Enables a secondary y-axis (y2) for mixed-scale overlays.
    ///////////////////////////////////////////
    bool enableY2Axis = false;

    ///////////////////////////////////////////
    /// Label for the secondary y-axis.
    ///////////////////////////////////////////
    std::string y2Label = "Fault Probability";

    ///////////////////////////////////////////
    /// *printf*-style y2-axis tic label format.
    ///////////////////////////////////////////
    std::string y2LabelFormat = "%1.1e";

    ///////////////////////////////////////////
    /// Explicit y2-tics specification; empty => auto.
    ///////////////////////////////////////////
    std::string y2Tics;

    ///////////////////////////////////////////
    /// Enable log-scale on y2 axis.
    ///////////////////////////////////////////
    bool y2LogScale = false;

    ///////////////////////////////////////////
    /// Explicit y2-range minimum (NaN => automatic).
    ///////////////////////////////////////////
    double y2Min = std::numeric_limits<double>::quiet_NaN();

    ///////////////////////////////////////////
    /// Explicit y2-range maximum.
    ///////////////////////////////////////////
    double y2Max = std::numeric_limits<double>::quiet_NaN();

    ///////////////////////////////////////////
    /// Fill pattern index for bar-based uncertainty/probability overlays.
    ///////////////////////////////////////////
    int barFillPattern = 6;

    ///////////////////////////////////////////
    /// Width for box/bar plots. When @ref barBoxWidthIsRelative is true, width is a
    /// fraction of adjacent x spacing; otherwise width is in x-axis data units.
    ///////////////////////////////////////////
    double barBoxWidth = 0.8;

    ///////////////////////////////////////////
    /// If true, @ref barBoxWidth is interpreted as gnuplot `boxwidth … relative`.
    ///////////////////////////////////////////
    bool barBoxWidthIsRelative = true;

    ///////////////////////////////////////////
    /// Per-series style override map keyed by series index.
    /// Supported values: lines, points, linespoints, yerrorbars, boxes, filledcurves.
    ///////////////////////////////////////////
    std::unordered_map<std::size_t, std::string> dataSeriesStyles;

    ///////////////////////////////////////////
    /// Per-series axis override map keyed by series index.
    /// Supported values: x1y1, x1y2.
    ///////////////////////////////////////////
    std::unordered_map<std::size_t, std::string> dataSeriesAxes;

    ///////////////////////////////////////////
    /// Optional sample-count labels above fault-count columns `(k, text)`.
    ///////////////////////////////////////////
    std::vector<std::pair<int, std::string>> faultCountTrialCountLabels;

    ///////////////////////////////////////////
    /// Data for each plot to add to the visualization.
    ///////////////////////////////////////////
    std::vector<std::tuple<
        std::string,  // data file path
        std::string,  // column specification (e.g. "1:2" for columns 1 and 2)
        std::string,  // legend label (empty ⇒ notitle)
        std::string,  // color HEX
        int  // gnuplot dashtype (non-negative; -1 ⇒ omit `dt`, solid line)
        >>
        dataFileInfo;
};

////////////////////////////////////////////////////////////
/// @brief Handles the full visualization pipeline for a simulation run.
///
/// @param cfg Configuration object containing parameters and paths for visualization.
////////////////////////////////////////////////////////////
void Visualization(
    const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Returns the canonical physical metric identifier for channel plots.
///
/// @param attribute Optional physical metric attribute from a parameterized identifier.
/// @param context Caller label used in error messages.
/// @return Canonical physical metric identifier.
/// @throws std::invalid_argument if the attribute is unsupported.
////////////////////////////////////////////////////////////
std::string CanonicalChannelPhysicalMetric(
    const std::string& attribute,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Validates that a physical sweep factor exactly matches its parsed form.
///
/// @param sweepFactor Original sweep-factor string.
/// @param sweepFactorRoot Parsed sweep-factor root.
/// @param sweepFactorAttribute Parsed sweep-factor attribute.
/// @throws std::invalid_argument if the original factor contains unsupported syntax.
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
/// @return Converted physical metric value.
/// @throws std::invalid_argument if conversion is unsupported or channel mappings differ.
////////////////////////////////////////////////////////////
double ConvertChannelPhysicalMetricValue(
    const Noise& noise,
    double value,
    const std::string& storedPhysicalMetric,
    const std::string& requestedPhysicalMetric);

////////////////////////////////////////////////////////////
/// @brief Produces logical metric plots against a requested physical channel metric.
///
/// @param cfg Fully-initialized Configurator.
/// @param requestedPhysicalMetric Physical metric to display on the x-axis.
/// @throws std::runtime_error if required data files are missing or GNUplot fails.
////////////////////////////////////////////////////////////
void VisualizeChannelInfidelitySweepCurves(
    const Configurator& cfg,
    const std::string& requestedPhysicalMetric);

////////////////////////////////////////////////////////////
/// @brief Produces plots that sweep over specified parameters at fixed noise parameters.
///
/// @param cfg Configurator with experiment grid.
/// @param sweepFactorRoot Sweep factor type (e.g. "Encoding", "Circuit").
/// @param sweepFactorAttribute Attribute to sweep over (e.g. "QubitCount").
/// @throws std::runtime_error on I/O or plotting errors.
////////////////////////////////////////////////////////////
void VisualizeSweepFactorCurves(
    const Configurator& cfg,
    const std::string& sweepFactorRoot,
    const std::string& sweepFactorAttribute);

////////////////////////////////////////////////////////////
/// @brief Produces ChannelStrength visualization plots.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound retained for channel construction context.
/// @param maxNoiseParameter Upper bound retained for channel construction context.
/// @param resolution Number of range samples retained for channel construction context.
/// @param physicalMetric Physical metric used to interpret the weak reference noise parameter.
/// @param plotExtension Output extension (png/pdf/svg).
/// @throws std::runtime_error if required data files are missing or GNUplot fails.
////////////////////////////////////////////////////////////
void VisualizeChannelStrength(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    int resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension);

////////////////////////////////////////////////////////////
/// @brief Produces FaultProbability visualization plots.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @throws std::runtime_error if required data files are missing or GNUplot fails.
////////////////////////////////////////////////////////////
void VisualizeFaultProbability(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    int resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension);

////////////////////////////////////////////////////////////
/// @brief Produces Negativity visualization plots.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @throws std::runtime_error if required data files are missing or GNUplot fails.
////////////////////////////////////////////////////////////
void VisualizeNegativity(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    int resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension);

////////////////////////////////////////////////////////////
/// @brief Produces ProxyNegativity visualization plots.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param verbose True to print per-channel maximum proxy-negativity.
/// @throws std::runtime_error if required data files are missing or GNUplot fails.
////////////////////////////////////////////////////////////
void VisualizeProxyNegativity(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    int resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    bool verbose = false);

////////////////////////////////////////////////////////////
/// @brief Produces StratifiedTrialWeight visualization plots.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @throws std::runtime_error if required data files are missing or GNUplot fails.
////////////////////////////////////////////////////////////
void VisualizeStratifiedTrialWeight(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    int resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension);

////////////////////////////////////////////////////////////
/// @brief Produces RejectionRanges visualization plots.
///
/// @param noises Noise schemes to visualize.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @throws std::runtime_error if required data files are missing or GNUplot fails.
////////////////////////////////////////////////////////////
void VisualizeRejectionRanges(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    int resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension);

////////////////////////////////////////////////////////////
/// @brief Visualizes sampling or exact distributions for quantum noise channels.
///
/// @param noises Noise schemes used to discover unique channel identifiers.
/// @param minNoiseParameter Lower bound for the displayed physical noise-parameter sweep.
/// @param maxNoiseParameter Upper bound for the displayed physical noise-parameter sweep.
/// @param resolution Number of sweep samples.
/// @param physicalMetric Physical metric represented by the sweep values.
/// @param plotExtension Output extension (png/pdf/svg).
/// @param distributionType Distribution type ("SamplingDistribution" or "ExactDistribution").
/// @param normalize Whether normalized plots should be generated.
////////////////////////////////////////////////////////////
void VisualizeDistributions(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    int resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const std::string& distributionType,
    bool normalize = true);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Builds a fully-formed GNUplot script string.
///
/// @param cfg Plot configuration containing output filename, axis labels, tic settings, log-scale flags,
///            range limits, legend font, and data-series tuples.
/// @param withBoxes Flag to indicate whether to use boxes for the plot.
/// @return GNUplot command string ready for execution.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::string BuildGnuplotCommand(
    const PlotCommandConfig& cfg,
    bool withBoxes = false);

////////////////////////////////////////////////////////////
/// @brief Executes GNUplot commands from a C++ string.
///
/// @param gnuplotCommands Full GNUplot command string.
/// @note GNUplot must be installed and accessible on system PATH.
////////////////////////////////////////////////////////////
void ExecuteGnuplotCommand(
    const std::string& gnuplotCommands);

#endif  // VISUALIZATION_HPP
