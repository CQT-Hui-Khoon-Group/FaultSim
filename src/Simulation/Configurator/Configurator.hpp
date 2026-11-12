////////////////////////////////////////////////////////////
/// @file Configurator.hpp
/// @brief Parameter management and configuration interface for FaultSim simulations.
///
/// This file defines the Configurator class and related utilities for FaultSim simulation
/// parameter management. The class handles command-line argument parsing,
/// initialization (INI) configuration file processing, runtime parameter validation, and unified access to all
/// simulation configuration settings including circuit parameters, noise models, and execution options.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CONFIGURATOR_HPP
#define CONFIGURATOR_HPP

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Strings.hpp>
#include <Simulation/Utility/Types.hpp>

#include <algorithm>
#include <argparse/argparse.hpp>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <inipp.h>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Default configuration file path.
////////////////////////////////////////////////////////////
inline const std::string DEFAULT_CONFIG_FILE = "Configs/Default.ini";

////////////////////////////////////////////////////////////
/// @brief Current version of the FaultSim program; matches the PROJECT_VERSION set in CMakeLists.txt.
////////////////////////////////////////////////////////////
inline const std::string VERSION = "1.0";

////////////////////////////////////////////////////////////
/// @brief Program name for the command-line interface.
////////////////////////////////////////////////////////////
inline const std::string PROGRAM_NAME = "FaultSim";

////////////////////////////////////////////////////////////
/// @brief Data folder used when no data directory is configured or the configured value is empty.
////////////////////////////////////////////////////////////
inline constexpr const char* DEFAULT_DATA_DIRECTORY = "Data";

////////////////////////////////////////////////////////////
/// @brief Results folder used when no results directory is configured or the configured value is empty.
////////////////////////////////////////////////////////////
inline constexpr const char* DEFAULT_RESULTS_DIRECTORY = "Results";

////////////////////////////////////////////////////////////
/// @brief Logging folder used when no logs directory is configured or the configured value is empty.
////////////////////////////////////////////////////////////
inline constexpr const char* DEFAULT_LOGGING_DIRECTORY = "Logs";

////////////////////////////////////////////////////////////
/// @brief Simulator backend used when Simulators is absent or blank.
////////////////////////////////////////////////////////////
inline const std::string DEFAULT_SIMULATOR = "StabilizerState";

////////////////////////////////////////////////////////////
/// @brief Plot file extension used when PlotExtension is absent or blank.
////////////////////////////////////////////////////////////
inline const std::string DEFAULT_PLOT_EXTENSION = "png";

////////////////////////////////////////////////////////////
/// @brief Largest channel infidelity, 1 - F for a fidelity F in [0, 1]; the upper bound of MaxPhysicalMetric.
////////////////////////////////////////////////////////////
inline constexpr double MAXIMUM_CHANNEL_INFIDELITY = 1.0;

////////////////////////////////////////////////////////////
/// @brief MinimumRejectionAcceptance used when the key is absent.
////////////////////////////////////////////////////////////
inline constexpr double DEFAULT_MINIMUM_REJECTION_ACCEPTANCE = 0.85;

////////////////////////////////////////////////////////////
/// @brief MaxAttemptsPerTrial used when the key is absent.
////////////////////////////////////////////////////////////
inline constexpr std::size_t DEFAULT_MAX_ATTEMPTS_PER_TRIAL = 100;

////////////////////////////////////////////////////////////
/// @brief MaxFaultCount used when the key is absent.
////////////////////////////////////////////////////////////
inline constexpr std::size_t DEFAULT_MAX_FAULT_COUNT = 100;

////////////////////////////////////////////////////////////
/// @brief Global path for the data output directory.
////////////////////////////////////////////////////////////
extern std::filesystem::path DATA_PATH;

////////////////////////////////////////////////////////////
/// @brief Global path for the results output directory.
////////////////////////////////////////////////////////////
extern std::filesystem::path RESULTS_PATH;

////////////////////////////////////////////////////////////
/// @brief INI file section name for general settings.
////////////////////////////////////////////////////////////
inline const std::string SECTION_GENERAL = "General";

////////////////////////////////////////////////////////////
/// @brief INI file section name for data processing settings.
////////////////////////////////////////////////////////////
inline const std::string SECTION_DATA_PROCESSING = "DataProcessing";

////////////////////////////////////////////////////////////
/// @brief INI file section name for code simulation settings.
////////////////////////////////////////////////////////////
inline const std::string SECTION_CODE_SIM = "CodeSim";

////////////////////////////////////////////////////////////
/// @brief INI file section name for code initialization settings.
////////////////////////////////////////////////////////////
inline const std::string SECTION_CODE_INIT = "CodeInit";

////////////////////////////////////////////////////////////
/// @brief Sweep-factor roots that SweepFactors entries may use: the plots Visualization() draws.
///
/// CircuitDiagrams takes an optional replay count, ChannelInfidelity and the channel diagnostics take an optional
/// worst-case (WRST) or average (AVG) metric, and Circuit, Encoding and FaultCount take the attributes their plots
/// document.
////////////////////////////////////////////////////////////
inline const std::vector<std::string> SWEEP_FACTOR_ROOTS = {
    "ChannelInfidelity",
    "ChannelStrength",
    "Circuit",
    "CircuitDiagrams",
    "Encoding",
    "FaultCount",
    "FaultProbability",
    "Negativity",
    "ProxyNegativity",
    "QuasiDistribution",
    "RejectionRanges",
    "SamplingDistribution",
    "StratifiedTrialWeight"};

////////////////////////////////////////////////////////////
/// @brief Exclusive upper bound of ConfidenceLevel, which is a percentage.
////////////////////////////////////////////////////////////
inline constexpr double MAXIMUM_CONFIDENCE_LEVEL_PERCENT = 100.0;

////////////////////////////////////////////////////////////
/// @class ConfigurationIniFormat
/// @brief INI syntax of FaultSim configuration files, in which `;` and `#` both start a comment.
///
/// Sections and entries keep the inipp library's default syntax: `[Section]` headers and `Key = Value` lines.
////////////////////////////////////////////////////////////
class ConfigurationIniFormat : public inipp::Format<char> {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a character starts a comment.
    ///
    /// @param character Character to test.
    /// @return True for `;` and `#`.
    ////////////////////////////////////////////////////////////
    bool is_comment(char character) const override;
};

////////////////////////////////////////////////////////////
/// @class ConfigurationFile
/// @brief One parsed INI configuration file that records which keys the Configurator reads.
///
/// A comment starts at `;` or `#` and runs to the end of its line, whether it fills the line or follows a value.
/// Every key looked up through Find() or a typed lookup becomes a known key of its section, so the keys
/// RejectUnknownEntries() accepts are exactly the keys the Configurator reads.
////////////////////////////////////////////////////////////
class ConfigurationFile {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Reads and parses a configuration file.
    ///
    /// @param path Path to the INI file.
    /// @throws std::runtime_error If the file cannot be opened or read.
    /// @throws std::invalid_argument If a line is neither a comment, a `[Section]` header nor a `Key = Value` entry,
    ///         or a section or a key within one section is given twice; the message names the file and line.
    ////////////////////////////////////////////////////////////
    explicit ConfigurationFile(const std::string& path);

    ////////////////////////////////////////////////////////////
    /// @brief Looks up an entry and records its key as known.
    ///
    /// @param section Section name.
    /// @param key Key name.
    /// @return The value without its trailing comment or surrounding whitespace, or no value if the key is absent.
    ////////////////////////////////////////////////////////////
    std::optional<std::string> Find(const std::string& section, const std::string& key);

    ////////////////////////////////////////////////////////////
    /// @brief Looks up a boolean entry and records its key as known.
    ///
    /// @param section Section name.
    /// @param key Key name.
    /// @return The value read by StringToBool(), or no value if the key is absent.
    /// @throws std::invalid_argument If the key is present with a value StringToBool() rejects.
    ////////////////////////////////////////////////////////////
    std::optional<bool> FindBool(const std::string& section, const std::string& key);

    ////////////////////////////////////////////////////////////
    /// @brief Looks up a floating-point entry and records its key as known.
    ///
    /// @param section Section name.
    /// @param key Key name.
    /// @return The finite value, or no value if the key is absent.
    /// @throws std::invalid_argument If the key is present and its whole value is not a finite number.
    ////////////////////////////////////////////////////////////
    std::optional<double> FindDouble(const std::string& section, const std::string& key);

    ////////////////////////////////////////////////////////////
    /// @brief Looks up a non-negative integer entry and records its key as known.
    ///
    /// @param section Section name.
    /// @param key Key name.
    /// @return The value, or no value if the key is absent.
    /// @throws std::invalid_argument If the key is present and its whole value is not a non-negative integer.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> FindSize(const std::string& section, const std::string& key);

    ////////////////////////////////////////////////////////////
    /// @brief Looks up a positive integer entry and records its key as known.
    ///
    /// @param section Section name.
    /// @param key Key name.
    /// @return The value, or no value if the key is absent.
    /// @throws std::invalid_argument If the key is present and its whole value is not a positive integer.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> FindPositiveSize(const std::string& section, const std::string& key);

    ////////////////////////////////////////////////////////////
    /// @brief Names an entry for error messages.
    ///
    /// @param section Section name.
    /// @param key Key name.
    /// @return Text naming the file, section and key.
    ////////////////////////////////////////////////////////////
    std::string DescribeEntry(const std::string& section, const std::string& key) const;

    ////////////////////////////////////////////////////////////
    /// @brief Rejects sections and keys that were never looked up.
    ///
    /// Call after every lookup. Reports the problem on the earliest line of the file.
    ///
    /// @throws std::invalid_argument If the file has an unknown section, an unknown key within a known section, or
    ///         a key before the first section header; the message names the file, line, section and key.
    ////////////////////////////////////////////////////////////
    void RejectUnknownEntries() const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Path of the parsed file, as given.
    ////////////////////////////////////////////////////////////
    std::string path;

    ////////////////////////////////////////////////////////////
    /// @brief Parsed sections and values, with trailing comments removed.
    ////////////////////////////////////////////////////////////
    inipp::Ini<char> ini;

    ////////////////////////////////////////////////////////////
    /// @brief One-based line number of each section header.
    ////////////////////////////////////////////////////////////
    std::map<std::string, std::size_t> sectionLines;

    ////////////////////////////////////////////////////////////
    /// @brief One-based line number of each entry, keyed by section and key.
    ////////////////////////////////////////////////////////////
    std::map<std::pair<std::string, std::string>, std::size_t> entryLines;

    ////////////////////////////////////////////////////////////
    /// @brief Keys looked up so far, by section.
    ////////////////////////////////////////////////////////////
    std::map<std::string, std::set<std::string>> knownKeys;
};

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
    ////////////////////////////////////////////////////////////
    /// @brief Path to the configuration file.
    ////////////////////////////////////////////////////////////
    std::string configFile;

    ////////////////////////////////////////////////////////////
    /// @brief Whether simulation is enabled.
    ////////////////////////////////////////////////////////////
    bool simulate;

    ////////////////////////////////////////////////////////////
    /// @brief Whether collation of results is enabled.
    ////////////////////////////////////////////////////////////
    bool collate;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to force regeneration of concrete collated data.
    ///
    /// Direct-backend results already processed in the same collation run are reused across parents;
    /// StabilizerState results are rebuilt each time they are requested.
    ////////////////////////////////////////////////////////////
    bool forceCollation;

    ////////////////////////////////////////////////////////////
    /// @brief Whether graphing of results is enabled.
    ////////////////////////////////////////////////////////////
    bool visualize;

    ////////////////////////////////////////////////////////////
    /// @brief Whether quiet mode is enabled.
    ////////////////////////////////////////////////////////////
    bool quiet;

    ////////////////////////////////////////////////////////////
    /// @brief Whether verbose mode is enabled.
    ////////////////////////////////////////////////////////////
    bool verbose;

    ////////////////////////////////////////////////////////////
    /// @brief Whether quick simulation mode is enabled (@c QuickSimulation).
    ///
    /// With @c useFaultCountRange true and @c interpolateFaultCounts false, it raises the range's lower end to at
    /// least one fault, so zero-fault trials are not simulated. The other fault-count searches never sample zero
    /// faults.
    ////////////////////////////////////////////////////////////
    bool quickSimulation;

    ////////////////////////////////////////////////////////////
    /// @brief Whether simulation batches use parallel workers.
    ///
    /// Does not control collation's bounded bootstrap-fit concurrency.
    ////////////////////////////////////////////////////////////
    bool parallel;

    ////////////////////////////////////////////////////////////
    /// @brief Upper bound on parallel trial workers; 0 uses one fewer than the cores this process may use.
    ///
    /// Each worker holds its own circuit and decoder copy, so lowering the bound limits memory.
    ////////////////////////////////////////////////////////////
    std::size_t maxWorkers = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Batch size for simulation.
    ////////////////////////////////////////////////////////////
    std::size_t batchSize;

    ////////////////////////////////////////////////////////////
    /// @brief Relative Pauli transfer matrix (PTM) tolerance used for approximate stabilizer-channel decompositions.
    ///
    /// Zero selects the exact quasi-distribution workflow. Positive values
    /// enable certified approximate decompositions without changing Kraus-map
    /// evolution in state-vector or density-matrix simulators.
    ////////////////////////////////////////////////////////////
    double decompositionApproximationTolerance = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum configured physical-metric value to simulate; at least minPhysicalMetric and at most
    ///        MAXIMUM_CHANNEL_INFIDELITY.
    ////////////////////////////////////////////////////////////
    double maxPhysicalMetric;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum configured physical-metric value to simulate; positive, because the points are spaced
    ///        logarithmically.
    ////////////////////////////////////////////////////////////
    double minPhysicalMetric;

    ////////////////////////////////////////////////////////////
    /// @brief Number of points to sample within the physical-metric range; 1 requires equal range bounds.
    ////////////////////////////////////////////////////////////
    std::size_t resolution;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to reuse reference-parameter samples through rejection sampling during import.
    ///
    /// If false, collect samples separately at each configured physical-metric point.
    ////////////////////////////////////////////////////////////
    bool useRejectionSampling;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum full-envelope acceptance required for rejection-reference coverage.
    ////////////////////////////////////////////////////////////
    double minimumRejectionAcceptance = DEFAULT_MINIMUM_REJECTION_ACCEPTANCE;

    ////////////////////////////////////////////////////////////
    /// @brief Attempts one run of a rejecting encoding may make before it stops (@c MaxAttemptsPerTrial).
    ////////////////////////////////////////////////////////////
    std::size_t maxAttemptsPerTrial = DEFAULT_MAX_ATTEMPTS_PER_TRIAL;

    ////////////////////////////////////////////////////////////
    /// @brief If true, endpoint/bisection adaptive fault-count search (@c InterpolateFaultCounts);
    /// if false, seed fault counts from @c P(k) mass at @c ConfidenceLevel / 100.
    ////////////////////////////////////////////////////////////
    bool interpolateFaultCounts;

    ////////////////////////////////////////////////////////////
    /// @brief If true (@c UseFaultCountRange), bound fault counts to @c [minFaultCount, maxFaultCount]:
    /// full grid when @c interpolateFaultCounts is false; clamped adaptive search when true.
    ////////////////////////////////////////////////////////////
    bool useFaultCountRange;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive minimum fault count when @c useFaultCountRange is true; at most @c maxFaultCount.
    ////////////////////////////////////////////////////////////
    std::size_t minFaultCount = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive maximum fault count when @c useFaultCountRange is true.
    ////////////////////////////////////////////////////////////
    std::size_t maxFaultCount = DEFAULT_MAX_FAULT_COUNT;

    ////////////////////////////////////////////////////////////
    /// @brief Convergence threshold for simulation.
    ////////////////////////////////////////////////////////////
    double convergenceThreshold;

    ////////////////////////////////////////////////////////////
    /// @brief Two-sided confidence level in percent (99 means 99 percent), in the open interval (0, 100).
    ////////////////////////////////////////////////////////////
    double confidenceLevel;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum logical metric value to visualize; at least minLogicalView.
    ////////////////////////////////////////////////////////////
    double maxLogicalView;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum logical metric value to visualize.
    ////////////////////////////////////////////////////////////
    double minLogicalView;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum physical/swept-axis metric value to visualize; at least minPhysicalView.
    ////////////////////////////////////////////////////////////
    double maxPhysicalView;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum physical/swept-axis metric value to visualize.
    ////////////////////////////////////////////////////////////
    double minPhysicalView;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the GNUplot plotting program uses log scale for the metric axis.
    ////////////////////////////////////////////////////////////
    bool metricAxisLogScale;

    ////////////////////////////////////////////////////////////
    /// @brief If true, GNUplot uses log scale for the swept quantity on the other axis
    /// (e.g. physical metric, qubit count, encoding size), for any sweep
    /// listed in SweepFactors.
    ////////////////////////////////////////////////////////////
    bool sweptAxisLogScale;

    ////////////////////////////////////////////////////////////
    /// @brief Whether to shade uncertainty regions; false selects error bars.
    ////////////////////////////////////////////////////////////
    bool displayShadedUncertainty;

    ////////////////////////////////////////////////////////////
    /// @brief Whether ChannelInfidelity plots include a y=x reference line.
    ////////////////////////////////////////////////////////////
    bool displayLinearReference;

    ////////////////////////////////////////////////////////////
    /// @brief Encoding identifiers to simulate.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> encodings;

    ////////////////////////////////////////////////////////////
    /// @brief Noise model identifiers for the simulations.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> noises;

    ////////////////////////////////////////////////////////////
    /// @brief Placement of noise relative to ordinary ideal operations.
    ///
    /// For locations selected as noisy, resets receive noise after the ideal reset
    /// and measurements receive noise before the ideal measurement.
    ////////////////////////////////////////////////////////////
    NoisePlacement noisePlacement;

    ////////////////////////////////////////////////////////////
    /// @brief Circuit configuration identifiers to simulate.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> circuitConfigs;

    ////////////////////////////////////////////////////////////
    /// @brief Logical quantity for sweep-factor curves (CodeInit LogicalMetric): "Fidelity" or "Infidelity".
    ///
    /// Collated Fit_Data stores logical infidelity; Fidelity plots use 1 - I with swapped confidence-interval bounds.
    ////////////////////////////////////////////////////////////
    std::string logicalMetric;

    ////////////////////////////////////////////////////////////
    /// @brief Configured physical sweep metric identifier.
    ////////////////////////////////////////////////////////////
    std::string physicalMetric;

    ////////////////////////////////////////////////////////////
    /// @brief Decoder identifiers to use during simulation.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> decoders;

    ////////////////////////////////////////////////////////////
    /// @brief Quantum simulator backends to use; DEFAULT_SIMULATOR when Simulators is absent or blank.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> simulators;

    ////////////////////////////////////////////////////////////
    /// @brief Factors to sweep over for visualization; at least one when visualization is enabled.
    ///
    /// CircuitDiagrams(N) selects up to N accepted and N rejected records per context across strata; bare uses 10.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> sweepFactors;

    ////////////////////////////////////////////////////////////
    /// @brief Directory path for data files.
    ///
    /// Keeps the current @c DATA_PATH when no directory is given, and uses @c DEFAULT_DATA_DIRECTORY when the
    /// value is empty.
    ////////////////////////////////////////////////////////////
    std::string dataDir;

    ////////////////////////////////////////////////////////////
    /// @brief Directory path for results output.
    ///
    /// Keeps the current @c RESULTS_PATH when no directory is given, and uses @c DEFAULT_RESULTS_DIRECTORY when the
    /// value is empty.
    ////////////////////////////////////////////////////////////
    std::string resultsDir;

    ////////////////////////////////////////////////////////////
    /// @brief Directory path for logging output.
    ///
    /// Keeps the current @c LOGGING_PATH when no directory is given, and uses @c DEFAULT_LOGGING_DIRECTORY when the
    /// value is empty.
    ////////////////////////////////////////////////////////////
    std::string loggingDir;

    ////////////////////////////////////////////////////////////
    /// @brief Plot file extension; DEFAULT_PLOT_EXTENSION when omitted from the INI file or blank.
    ///
    /// The command-line -pe option takes precedence over PlotExtension.
    ////////////////////////////////////////////////////////////
    std::string plotExtension;

    ////////////////////////////////////////////////////////////
    /// @brief Whether figures use black backgrounds and light neutral foregrounds.
    ///
    /// Colored series and highlights retain their colors; defaults to false.
    ////////////////////////////////////////////////////////////
    bool darkMode = false;

    ////////////////////////////////////////////////////////////
    /// @brief Curve fitting mode for collated physical-metric output.
    ///
    /// Supported values: "Hill", "None".
    ////////////////////////////////////////////////////////////
    std::string curveFittingMode;

    ////////////////////////////////////////////////////////////
    /// @brief Estimators to compute/visualize for fault-count analysis.
    ///
    /// Supported values: "IS" (importance sampling), "NIS" (normalized importance sampling) and "RIS" (regression
    /// importance sampling), one or more.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> estimators;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs and initializes the configuration object.
    ///
    /// This constructor parses command-line arguments and loads configuration
    /// files to populate simulation parameters for FaultSim.
    /// It also updates global data/results/logging paths, cache-clear settings, and logging mode.
    ///
    /// The INI file must give [CodeInit] LogicalMetric and PhysicalMetric. It must also give these keys unless the
    /// matching command-line option does: [CodeInit] CircuitLayouts, Encodings, Noises and Decoders, each with at
    /// least one entry; [CodeSim] BatchSize, ConvergenceThreshold, MinPhysicalMetric, MaxPhysicalMetric and
    /// Resolution; and [DataProcessing] ConfidenceLevel. Every other absent key keeps its default, as does a blank
    /// Simulators or PlotExtension value; any other present key must hold a valid value. Sections and keys the
    /// constructor does not read are errors, as are repeated sections or keys and lines that are neither comments,
    /// section headers nor `Key = Value` entries.
    ///
    /// After the command-line overrides, the values must agree: 0 < MinPhysicalMetric <= MaxPhysicalMetric <=
    /// MAXIMUM_CHANNEL_INFIDELITY, Resolution 1 needs equal physical-metric bounds, neither view range may be
    /// inverted, every decoder must be registered, and Visualize needs at least one sweep factor.
    ///
    /// List entries (circuit layouts, encodings, noises, decoders, simulators, sweep factors) that resolve to the same
    /// identifier are kept once, in the order first given; in verbose mode a note names each dropped entry.
    ///
    /// Command-line parse errors are printed with usage text and terminate the process with exit status 1. They
    /// include an option value that is not a finite number or, for -bs and -res, not a positive integer, and an
    /// argument ending in `.ini` that an option read as its value instead of the configuration file.
    /// Configuration-file errors and values that disagree are reported as exceptions.
    ///
    /// @param argc Number of command-line arguments.
    /// @param argv Array of command-line argument strings.
    /// @throws std::runtime_error If the configuration file cannot be opened.
    /// @throws std::invalid_argument If a required configuration value is missing, a value is invalid, or values
    ///         disagree as described above.
    ////////////////////////////////////////////////////////////
    Configurator(int argc, char** argv);
};

////////////////////////////////////////////////////////////
/// @brief Parses a comma-separated string into a vector.
///
/// Clears the output, splits on commas, removes whitespace from each token, and extracts
/// each value through a string stream, or through StringToBool for bool, which rejects other tokens.
/// For other types, extraction success and trailing characters are not checked; callers must supply valid tokens.
///
/// @tparam T Type of vector elements.
/// @param input Input string containing comma-separated values.
/// @param output Output vector to store the parsed values.
/// @throws std::invalid_argument If @p T is bool and a token is not a boolean word.
////////////////////////////////////////////////////////////
template <typename T>
void StringToVector(const std::string& input, std::vector<T>& output);

////////////////////////////////////////////////////////////
/// @brief Converts a boolean word to a boolean value.
///
/// Accepts true, yes and 1 as true and false, no and 0 as false, in any letter case.
///
/// @param input Word to convert, without surrounding whitespace.
/// @param context Caller label used in error messages, such as the configuration key.
/// @return Converted boolean value.
/// @throws std::invalid_argument If @p input is not one of the accepted words.
////////////////////////////////////////////////////////////
bool StringToBool(const std::string& input, const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Converts all characters in a string to uppercase.
///
/// This utility is used for case-insensitive matching of
/// config tokens after whitespace normalization.
///
/// @param input Input string to uppercase.
/// @return A copy of @p input with uppercase characters.
////////////////////////////////////////////////////////////
std::string ConvertStringToUppercase(const std::string& input);

template <typename T>
void StringToVector(const std::string& input, std::vector<T>& output) {
  output.clear();
  std::stringstream stream(input);
  std::string tempStr;

  while (std::getline(stream, tempStr, ',')) {
    tempStr = RemoveWhitespace(tempStr);
    T temp;
    if constexpr (std::is_same_v<T, bool>) {
      temp = StringToBool(tempStr, "Boolean list entry");
    } else {
      std::stringstream(tempStr) >> temp;
    }
    output.push_back(temp);
  }
}

#endif  // CONFIGURATOR_HPP
