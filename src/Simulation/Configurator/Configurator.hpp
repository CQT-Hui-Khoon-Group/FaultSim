////////////////////////////////////////////////////////////
/// @file Configurator.hpp
/// @brief Parameter management and configuration interface for FaultSim simulations.
///
/// This file defines the Configurator class and related utilities, which provide comprehensive
/// parameter management for FaultSim simulations. The class handles command-line argument parsing,
/// INI configuration file processing, runtime parameter validation, and unified access to all
/// simulation configuration settings including circuit parameters, noise models, and execution options.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CONFIGURATOR_HPP
#define CONFIGURATOR_HPP

#include <Simulation/Logging/Logging.hpp>

#include <algorithm>
#include <argparse/argparse.hpp>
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
/// Global switch to clear cached artifacts at startup.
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
    /// Path to the configuration file.
    ///////////////////////////////////////////
    std::string configFile;

    ///////////////////////////////////////////
    /// Flag indicating if simulation is enabled.
    ///////////////////////////////////////////
    bool simulate;

    ///////////////////////////////////////////
    /// Flag indicating if collation of results is enabled.
    ///////////////////////////////////////////
    bool collate;

    ///////////////////////////////////////////
    /// Flag indicating if collation freshness timestamps should be ignored.
    ///////////////////////////////////////////
    bool forceCollation;

    ///////////////////////////////////////////
    /// Flag indicating if graphing of results is enabled.
    ///////////////////////////////////////////
    bool visualize;

    ///////////////////////////////////////////
    /// Flag indicating if quiet mode is enabled.
    ///////////////////////////////////////////
    bool quiet;

    ///////////////////////////////////////////
    /// Flag indicating if verbose mode is enabled.
    ///////////////////////////////////////////
    bool verbose;

    ///////////////////////////////////////////
    /// Flag indicating if averaging of data states is enabled.
    ///////////////////////////////////////////
    bool avgDataStates;

    ///////////////////////////////////////////
    /// Flag indicating if worst-case state simulation is enabled.
    ///////////////////////////////////////////
    bool worstCaseState;

    ///////////////////////////////////////////
    /// Flag indicating if quick simulation mode is enabled.
    ///////////////////////////////////////////
    bool quickSimulation;

    ///////////////////////////////////////////
    /// Flag indicating if parallel processing is enabled.
    ///////////////////////////////////////////
    bool parallel;

    ///////////////////////////////////////////
    /// Batch size for simulation.
    ///////////////////////////////////////////
    int batchSize;

    ///////////////////////////////////////////
    /// Maximum configured physical noise parameter to simulate.
    ///////////////////////////////////////////
    double maxPhysicalMetric;

    ///////////////////////////////////////////
    /// Minimum configured physical noise parameter to simulate.
    ///////////////////////////////////////////
    double minPhysicalMetric;

    ///////////////////////////////////////////
    /// Number of points to sample within min to max physical metric.
    ///////////////////////////////////////////
    int resolution;

    ///////////////////////////////////////////
    /// If true, sparse reference noise parameters plus Import rejection sampling
    /// (see @c UseRejectionSampling in @c [CodeSim]); if false, simulate each grid point.
    ///////////////////////////////////////////
    bool useRejectionSampling;

    ///////////////////////////////////////////
    /// If true, endpoint/bisection adaptive fault-count search (@c InterpolateFaultCounts);
    /// if false, seed fault counts from @c P(k) mass at @c ConfidenceLevel / 100.
    ///////////////////////////////////////////
    bool interpolateFaultCounts;

    ///////////////////////////////////////////
    /// If true (@c UseFaultCountRange), bound fault counts to @c [minFaultCount, maxFaultCount]:
    /// full grid when @c interpolateFaultCounts is false; clamped adaptive search when true.
    ///////////////////////////////////////////
    bool useFaultCountRange;

    ///////////////////////////////////////////
    /// Inclusive minimum fault count when @c useFaultCountRange is true (@c MinFaultCount).
    ///////////////////////////////////////////
    int minFaultCount;

    ///////////////////////////////////////////
    /// Inclusive maximum fault count when @c useFaultCountRange is true (@c MaxFaultCount).
    ///////////////////////////////////////////
    int maxFaultCount;

    ///////////////////////////////////////////
    /// Convergence threshold for simulation.
    ///////////////////////////////////////////
    double convergenceThreshold;

    ///////////////////////////////////////////
    /// Confidence level for simulation.
    ///////////////////////////////////////////
    double confidenceLevel;

    ///////////////////////////////////////////
    /// Maximum logical metric value to visualize.
    ///////////////////////////////////////////
    double maxLogicalView;

    ///////////////////////////////////////////
    /// Minimum logical metric value to visualize.
    ///////////////////////////////////////////
    double minLogicalView;

    ///////////////////////////////////////////
    /// Maximum physical/swept-axis metric value to visualize.
    ///////////////////////////////////////////
    double maxPhysicalView;

    ///////////////////////////////////////////
    /// Minimum physical/swept-axis metric value to visualize.
    ///////////////////////////////////////////
    double minPhysicalView;

    ///////////////////////////////////////////
    /// If true, GNUplot uses log scale for the metric axis (logical infidelity or fidelity).
    ///////////////////////////////////////////
    bool metricAxisLogScale;

    ///////////////////////////////////////////
    /// If true, GNUplot uses log scale for the swept quantity on the other axis
    /// (e.g. physical metric, qubit count, encoding size), for any sweep
    /// listed in SweepFactors.
    ///////////////////////////////////////////
    bool sweptAxisLogScale;

    ///////////////////////////////////////////
    /// If true, visualize uncertainty as a shaded filled region; otherwise use error bars.
    ///////////////////////////////////////////
    bool displayShadedUncertainty;

    ///////////////////////////////////////////
    /// If true, ChannelInfidelity plots include an unlabeled black dashed y=x reference line.
    ///////////////////////////////////////////
    bool displayLinearReference;

    ///////////////////////////////////////////
    /// Vector containing error correction codes to simulate.
    ///////////////////////////////////////////
    std::vector<std::string> encodings;

    ///////////////////////////////////////////
    /// Vector containing the noise information for the simulations.
    ///////////////////////////////////////////
    std::vector<std::string> noises;

    ///////////////////////////////////////////
    /// Vector containing circuit configurations to simulate.
    ///////////////////////////////////////////
    std::vector<std::string> circuitConfigs;

    ///////////////////////////////////////////
    /// Logical quantity for sweep-factor curves (CodeInit LogicalMetric): "Fidelity" or "Infidelity".
    /// Collated Fit_Data stores logical infidelity; Fidelity plots use 1 − I with swapped CIs.
    ///////////////////////////////////////////
    std::string logicalMetric;

    ///////////////////////////////////////////
    /// Configured physical sweep metric, canonicalized to ChannelInfidelity(WRST) or ChannelInfidelity(AVG).
    ///////////////////////////////////////////
    std::string physicalMetric;

    ///////////////////////////////////////////
    /// Vector containing decoders for simulation.
    ///////////////////////////////////////////
    std::vector<std::string> decoders;

    ///////////////////////////////////////////
    /// Quantum simulators to use (StabilizerState, StateVector, DensityMatrix).
    ///////////////////////////////////////////
    std::vector<std::string> simulators;

    ///////////////////////////////////////////
    /// Vector containing the factors to sweep over for visualization.
    ///////////////////////////////////////////
    std::vector<std::string> sweepFactors;

    ///////////////////////////////////////////
    /// Directory path for data files.
    ///////////////////////////////////////////
    std::string dataDir;

    ///////////////////////////////////////////
    /// Directory path for results output.
    ///////////////////////////////////////////
    std::string resultsDir;

    ///////////////////////////////////////////
    /// Directory path for logging output.
    ///////////////////////////////////////////
    std::string loggingDir;

    ///////////////////////////////////////////
    /// The format/extension of the plots generated during visualization.
    ///////////////////////////////////////////
    std::string plotExtension;

    ///////////////////////////////////////////
    /// Curve fitting mode for collated physical-metric output.
    /// Supported values: "Hill", "None".
    ///////////////////////////////////////////
    std::string curveFittingMode;

    ///////////////////////////////////////////
    /// Estimators to compute/visualize for fault-count analysis.
    /// Supported values: "IS", "NIS" (one or both).
    ///////////////////////////////////////////
    std::vector<std::string> estimators;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs and initializes the configuration object.
    ///
    /// This constructor parses command-line arguments and loads configuration
    /// files to populate simulation parameters for FaultSim.
    ///
    /// @param argc Number of command-line arguments.
    /// @param argv Array of command-line argument strings.
    /// @throws std::runtime_error If command-line argument parsing fails.
    /// @throws std::invalid_argument If required configuration values are missing or invalid.
    ////////////////////////////////////////////////////////////
    Configurator(
        int argc,
        char** argv);
};

////////////////////////////////////////////////////////////
/// @brief Parses a comma-separated string into a vector.
///
/// This function splits a string containing comma-separated values into individual
/// elements and converts them into the appropriate type T.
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
/// This function converts a string (e.g., "true", "false", "1", "0")
/// to a boolean value.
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
