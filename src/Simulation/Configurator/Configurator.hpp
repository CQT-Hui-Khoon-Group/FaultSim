////////////////////////////////////////////////////////////
/// @file Configurator.hpp
/// @brief Parameter management and configuration interface for FaultSim simulations.
///
/// This file defines the Configurator class and related utilities for FaultSim simulation
/// parameter management. The class handles command-line argument parsing,
/// INI configuration file processing, runtime parameter validation, and unified access to all
/// simulation configuration settings including circuit parameters, noise models, and execution options.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CONFIGURATOR_HPP
#define CONFIGURATOR_HPP

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Utility/Types.hpp>

#include <algorithm>
#include <argparse/argparse.hpp>
#include <cstddef>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <inipp.h>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

////////////////////////////////////////////
/// Default configuration file path.
////////////////////////////////////////////
const std::string DEFAULT_CONFIG_FILE = "Configs/Default.ini";

////////////////////////////////////////////
/// Current version of the FaultSim program.
////////////////////////////////////////////
const std::string VERSION = "0.1";

////////////////////////////////////////////
/// Program name for command-line interface.
////////////////////////////////////////////
const std::string PROGRAM_NAME = "FaultSim";

////////////////////////////////////////////
/// Global path for data output directory.
////////////////////////////////////////////
extern std::filesystem::path DATA_PATH;

////////////////////////////////////////////
/// Global path for results output directory.
////////////////////////////////////////////
extern std::filesystem::path RESULTS_PATH;

////////////////////////////////////////////
/// Global switch requesting removal when each eligible cache path is first accessed.
////////////////////////////////////////////
extern bool RESET_CACHE;

////////////////////////////////////////////
/// INI file section name for general settings.
////////////////////////////////////////////
const std::string SECTION_GENERAL = "General";

////////////////////////////////////////////
/// INI file section name for data processing settings.
////////////////////////////////////////////
const std::string SECTION_DATA_PROCESSING = "DataProcessing";

////////////////////////////////////////////
/// INI file section name for code simulation settings.
////////////////////////////////////////////
const std::string SECTION_CODE_SIM = "CodeSim";

////////////////////////////////////////////
/// INI file section name for code initialization settings.
////////////////////////////////////////////
const std::string SECTION_CODE_INIT = "CodeInit";

////////////////////////////////////////////////////////////
/// @class Configurator
/// @brief Manages simulation parameters and runtime configuration for FaultSim.
///
/// This class handles all runtime configuration, including parsing INI files,
/// processing command-line arguments, and managing internal program parameters
/// used during simulation, collation, and visualization stages.
////////////////////////////////////////////////////////////
class Configurator {
  public:
    ///////////////////////////////////////////
    /// @brief Path to the configuration file.
    ///////////////////////////////////////////
    std::string configFile;

    ///////////////////////////////////////////
    /// @brief Whether simulation is enabled.
    ///////////////////////////////////////////
    bool simulate;

    ///////////////////////////////////////////
    /// @brief Whether collation of results is enabled.
    ///////////////////////////////////////////
    bool collate;

    ///////////////////////////////////////////
    /// @brief Whether to force regeneration of concrete collated data.
    /// Fresh results already processed in the same collation run can be reused across parents.
    ///////////////////////////////////////////
    bool forceCollation;

    ///////////////////////////////////////////
    /// @brief Whether graphing of results is enabled.
    ///////////////////////////////////////////
    bool visualize;

    ///////////////////////////////////////////
    /// @brief Whether quiet mode is enabled.
    ///////////////////////////////////////////
    bool quiet;

    ///////////////////////////////////////////
    /// @brief Whether verbose mode is enabled.
    ///////////////////////////////////////////
    bool verbose;

    ///////////////////////////////////////////
    /// @brief Whether quick simulation mode is enabled.
    ///////////////////////////////////////////
    bool quickSimulation;

    ///////////////////////////////////////////
    /// @brief Whether simulation batches use parallel workers.
    /// @details Does not control collation's bounded bootstrap-fit concurrency.
    ///////////////////////////////////////////
    bool parallel;

    ///////////////////////////////////////////
    /// @brief Batch size for simulation.
    ///////////////////////////////////////////
    std::size_t batchSize;

    ///////////////////////////////////////////
    /// @brief Relative PTM tolerance used for approximate stabilizer-channel decompositions.
    ///
    /// Zero selects the exact quasi-distribution workflow. Positive values
    /// enable certified approximate decompositions without changing Kraus-map
    /// evolution in state-vector or density-matrix simulators.
    ///////////////////////////////////////////
    double decompositionApproximationTolerance = 0.0;

    ///////////////////////////////////////////
    /// @brief Maximum configured physical-metric value to simulate.
    ///////////////////////////////////////////
    double maxPhysicalMetric;

    ///////////////////////////////////////////
    /// @brief Minimum configured physical-metric value to simulate.
    ///////////////////////////////////////////
    double minPhysicalMetric;

    ///////////////////////////////////////////
    /// @brief Number of points to sample within the physical-metric range.
    ///////////////////////////////////////////
    std::size_t resolution;
    ////////////////////////////////////////////////////////////
    /// @brief Maximum CircuitDiagrams records per accepted/rejected source, strength, and stratum.
    ///
    /// Direct backends have one record group per strength. Defaults to 10; zero disables the sweep.
    ////////////////////////////////////////////////////////////
    std::size_t circuitVisualizationLimit = 10;

    ///////////////////////////////////////////
    /// @brief Whether to reuse reference-parameter samples through rejection sampling during import.
    /// If false, collect samples separately at each configured physical-metric point.
    ///////////////////////////////////////////
    bool useRejectionSampling;

    ///////////////////////////////////////////
    /// @brief Minimum full-envelope acceptance required for rejection-reference coverage.
    ///////////////////////////////////////////
    double minimumRejectionAcceptance = 0.85;

    ///////////////////////////////////////////
    /// @brief If true, endpoint/bisection adaptive fault-count search (@c InterpolateFaultCounts);
    /// if false, seed fault counts from @c P(k) mass at @c ConfidenceLevel / 100.
    ///////////////////////////////////////////
    bool interpolateFaultCounts;

    ///////////////////////////////////////////
    /// @brief If true (@c UseFaultCountRange), bound fault counts to @c [minFaultCount, maxFaultCount]:
    /// full grid when @c interpolateFaultCounts is false; clamped adaptive search when true.
    ///////////////////////////////////////////
    bool useFaultCountRange;

    ///////////////////////////////////////////
    /// @brief Inclusive minimum fault count when @c useFaultCountRange is true.
    ///////////////////////////////////////////
    std::size_t minFaultCount;

    ///////////////////////////////////////////
    /// @brief Inclusive maximum fault count when @c useFaultCountRange is true.
    ///////////////////////////////////////////
    std::size_t maxFaultCount;

    ///////////////////////////////////////////
    /// @brief Convergence threshold for simulation.
    ///////////////////////////////////////////
    double convergenceThreshold;

    ///////////////////////////////////////////
    /// @brief Two-sided confidence level expressed as a percentage.
    ///////////////////////////////////////////
    double confidenceLevel;

    ///////////////////////////////////////////
    /// @brief Maximum logical metric value to visualize.
    ///////////////////////////////////////////
    double maxLogicalView;

    ///////////////////////////////////////////
    /// @brief Minimum logical metric value to visualize.
    ///////////////////////////////////////////
    double minLogicalView;

    ///////////////////////////////////////////
    /// @brief Maximum physical/swept-axis metric value to visualize.
    ///////////////////////////////////////////
    double maxPhysicalView;

    ///////////////////////////////////////////
    /// @brief Minimum physical/swept-axis metric value to visualize.
    ///////////////////////////////////////////
    double minPhysicalView;

    ///////////////////////////////////////////
    /// @brief Whether GNUplot uses log scale for the metric axis.
    ///////////////////////////////////////////
    bool metricAxisLogScale;

    ///////////////////////////////////////////
    /// @brief If true, GNUplot uses log scale for the swept quantity on the other axis
    /// (e.g. physical metric, qubit count, encoding size), for any sweep
    /// listed in SweepFactors.
    ///////////////////////////////////////////
    bool sweptAxisLogScale;

    ///////////////////////////////////////////
    /// @brief Whether uncertainty is shown as a shaded region instead of error bars.
    ///////////////////////////////////////////
    bool displayShadedUncertainty;

    ///////////////////////////////////////////
    /// @brief Whether ChannelInfidelity plots include a y=x reference line.
    ///////////////////////////////////////////
    bool displayLinearReference;

    ///////////////////////////////////////////
    /// @brief Encoding identifiers to simulate.
    ///////////////////////////////////////////
    std::vector<std::string> encodings;

    ///////////////////////////////////////////
    /// @brief Noise model identifiers for the simulations.
    ///////////////////////////////////////////
    std::vector<std::string> noises;

    ///////////////////////////////////////////
    /// @brief Placement of noise relative to ordinary ideal operations.
    ///
    /// For locations selected as noisy, resets receive noise after the ideal reset
    /// and measurements receive noise before the ideal measurement.
    ///////////////////////////////////////////
    NoisePlacement noisePlacement;

    ///////////////////////////////////////////
    /// @brief Circuit configuration identifiers to simulate.
    ///////////////////////////////////////////
    std::vector<std::string> circuitConfigs;

    ///////////////////////////////////////////
    /// @brief Logical quantity for sweep-factor curves (CodeInit LogicalMetric): "Fidelity" or "Infidelity".
    /// Collated Fit_Data stores logical infidelity; Fidelity plots use 1 - I with swapped CIs.
    ///////////////////////////////////////////
    std::string logicalMetric;

    ///////////////////////////////////////////
    /// @brief Configured physical sweep metric identifier.
    ///////////////////////////////////////////
    std::string physicalMetric;

    ///////////////////////////////////////////
    /// @brief Decoder identifiers to use during simulation.
    ///////////////////////////////////////////
    std::vector<std::string> decoders;

    ///////////////////////////////////////////
    /// @brief Quantum simulator backends to use.
    ///////////////////////////////////////////
    std::vector<std::string> simulators;

    ///////////////////////////////////////////
    /// @brief Factors to sweep over for visualization.
    ///////////////////////////////////////////
    std::vector<std::string> sweepFactors;

    ///////////////////////////////////////////
    /// @brief Directory path for data files.
    ///////////////////////////////////////////
    std::string dataDir;

    ///////////////////////////////////////////
    /// @brief Directory path for results output.
    ///////////////////////////////////////////
    std::string resultsDir;

    ///////////////////////////////////////////
    /// @brief Directory path for logging output.
    ///////////////////////////////////////////
    std::string loggingDir;

    ///////////////////////////////////////////
    /// @brief Plot file extension; defaults to png when omitted from the INI file.
    /// The command-line -pe option takes precedence over PlotExtension.
    ///////////////////////////////////////////
    std::string plotExtension;

    ////////////////////////////////////////////////////////////
    /// @brief Whether figures use black backgrounds and light neutral foregrounds.
    ///
    /// Colored series and highlights retain their colors; defaults to false.
    ////////////////////////////////////////////////////////////
    bool darkMode = false;

    ///////////////////////////////////////////
    /// @brief Curve fitting mode for collated physical-metric output.
    /// Supported values: "Hill", "None".
    ///////////////////////////////////////////
    std::string curveFittingMode;

    ///////////////////////////////////////////
    /// @brief Estimators to compute/visualize for fault-count analysis.
    /// Supported values: "IS", "NIS", "RIS" (one or more).
    ///////////////////////////////////////////
    std::vector<std::string> estimators;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs and initializes the configuration object.
    ///
    /// This constructor parses command-line arguments and loads configuration
    /// files to populate simulation parameters for FaultSim.
    /// It also updates global data/results/logging paths, cache-clear settings, and logging mode.
    ///
    /// Command-line parse errors are printed with usage text and terminate the process
    /// with exit status 1. Configuration-file errors are reported as exceptions.
    ///
    /// @param argc Number of command-line arguments.
    /// @param argv Array of command-line argument strings.
    /// @throws std::runtime_error If the configuration file cannot be opened.
    /// @throws std::invalid_argument If a checked configuration value is missing or invalid.
    ////////////////////////////////////////////////////////////
    Configurator(
        int argc,
        char** argv);
};

////////////////////////////////////////////////////////////
/// @brief Parses a comma-separated string into a vector.
///
/// Clears the output, splits on commas, removes whitespace from each token, and extracts
/// each value through a string stream (or stringToBool for bool). Extraction success and
/// trailing characters are not checked; callers must supply valid tokens.
///
/// @tparam T Type of vector elements.
/// @param input Input string containing comma-separated values.
/// @param output Output vector to store the parsed values.
////////////////////////////////////////////////////////////
template <typename T>
void stringToVector(
    const std::string& input,
    std::vector<T>& output);

////////////////////////////////////////////////////////////
/// @brief Converts a string to a boolean value.
///
/// Returns true only for the exact strings "true", "True", "yes", and "Yes".
/// All other strings, including "1", return false; no normalization is performed here.
///
/// @param input Input string representing a boolean value.
/// @return Converted boolean value.
////////////////////////////////////////////////////////////
bool stringToBool(
    const std::string& input);

////////////////////////////////////////////////////////////
/// @brief Removes all whitespace characters from a string.
///
/// This utility removes spaces, tabs, and other whitespace
/// so config tokens can be compared consistently.
///
/// @param input Input string to sanitize.
/// @return A copy of @p input with all whitespace removed.
////////////////////////////////////////////////////////////
std::string RemoveAllWhitespace(
    const std::string& input);

////////////////////////////////////////////////////////////
/// @brief Converts all characters in a string to uppercase.
///
/// This utility is used for case-insensitive matching of
/// config tokens after whitespace normalization.
///
/// @param input Input string to uppercase.
/// @return A copy of @p input with uppercase characters.
////////////////////////////////////////////////////////////
std::string ConvertStringToUppercase(
    const std::string& input);

#endif  // CONFIGURATOR_HPP
