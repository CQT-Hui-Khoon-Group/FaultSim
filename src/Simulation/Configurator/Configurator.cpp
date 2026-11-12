////////////////////////////////////////////////////////////
/// @file Configurator.cpp
/// @brief Implementation of the Configurator class for command-line and initialization (INI) file configuration.
///
/// This file contains the implementation of the Configurator class, which handles
/// command-line argument parsing, INI configuration file processing, and parameter
/// management for FaultSim simulations. It provides a unified interface for
/// configuring all simulation parameters.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Configurator.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <cctype>
#include <cmath>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>

std::filesystem::path DATA_PATH = DEFAULT_DATA_DIRECTORY;
std::filesystem::path RESULTS_PATH = DEFAULT_RESULTS_DIRECTORY;
std::filesystem::path RESOURCES_PATH = "Resources";
std::filesystem::path LOGGING_PATH = DEFAULT_LOGGING_DIRECTORY;
bool RESET_CACHE = false;
std::unordered_set<std::string> CLEAR_DATA_TARGETS;

std::string ConvertStringToUppercase(const std::string& input) {
  std::string output = input;
  std::transform(
      output.begin(), output.end(), output.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return output;
}

bool StringToBool(const std::string& input, const std::string& context) {
  const std::string normalizedInput = ConvertStringToUppercase(input);
  if (normalizedInput == "TRUE" || normalizedInput == "YES" || normalizedInput == "1") {
    return true;
  }
  if (normalizedInput == "FALSE" || normalizedInput == "NO" || normalizedInput == "0") {
    return false;
  }
  throw std::invalid_argument(context + ": expected true, false, yes, no, 1 or 0, got '" + input + "'.");
}

bool ConfigurationIniFormat::is_comment(const char character) const {
  return (character == ';' || character == '#');
}

ConfigurationFile::ConfigurationFile(const std::string& path)
    : path(path), ini(std::make_shared<ConfigurationIniFormat>()) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Configurator: unable to open configuration file: " + path);
  }
  const std::string rawText((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (input.bad()) {
    throw std::runtime_error("Configurator: unable to read configuration file: " + path);
  }
  // inipp accepts a comment after a value but not after a section header, so drop such comments first.
  std::string text;
  std::istringstream rawLines(rawText);
  std::string rawLine;
  while (std::getline(rawLines, rawLine)) {
    const auto first = rawLine.find_first_not_of(" \t");
    const auto close = rawLine.find(']');
    if (first != std::string::npos && rawLine[first] == '[' && close != std::string::npos) {
      const auto rest = rawLine.find_first_not_of(" \t", close + 1);
      if (rest != std::string::npos && (rawLine[rest] == ';' || rawLine[rest] == '#')) {
        rawLine.erase(close + 1);
      }
    }
    text += rawLine + '\n';
  }
  std::istringstream parseInput(text);
  ini.parse(parseInput);
  ini.strip_trailing_comments();

  const auto IsSpace = [](const unsigned char character) { return (std::isspace(character) != 0); };
  std::istringstream lines(text);
  std::string line;
  std::string section;
  std::size_t lineNumber = 0;
  while (std::getline(lines, line)) {
    ++lineNumber;
    line.erase(std::find_if_not(line.rbegin(), line.rend(), IsSpace).base(), line.end());
    line.erase(line.begin(), std::find_if_not(line.begin(), line.end(), IsSpace));
    if (line.empty() || ini.format->is_comment(line.front())) {
      continue;
    }
    const std::string lineLabel = "Configurator: " + path + " line " + std::to_string(lineNumber);
    if (ini.format->is_section_start(line.front())) {
      if (!ini.format->is_section_end(line.back())) {
        throw std::invalid_argument(lineLabel + ": section header '" + line + "' has no closing bracket.");
      }
      section = line.substr(1, line.size() - 2);
      const auto [header, inserted] = sectionLines.emplace(section, lineNumber);
      if (!inserted) {
        throw std::invalid_argument(
            lineLabel + ": section [" + section + "] is given more than once (first on line " +
            std::to_string(header->second) + ").");
      }
      continue;
    }
    const auto assign = std::find_if(
        line.begin(), line.end(), [this](const char character) { return ini.format->is_assign(character); });
    if (assign == line.begin() || assign == line.end()) {
      throw std::invalid_argument(
          lineLabel + ": expected a [Section] header or a Key = Value entry, got '" + line + "'.");
    }
    std::string key(line.begin(), assign);
    key.erase(std::find_if_not(key.rbegin(), key.rend(), IsSpace).base(), key.end());
    const auto [entry, inserted] = entryLines.emplace(std::make_pair(section, key), lineNumber);
    if (!inserted) {
      throw std::invalid_argument(
          DescribeEntry(section, key) + " is given more than once (lines " + std::to_string(entry->second) + " and " +
          std::to_string(lineNumber) + ").");
    }
  }
}

std::optional<std::string> ConfigurationFile::Find(const std::string& section, const std::string& key) {
  knownKeys[section].insert(key);
  const auto foundSection = ini.sections.find(section);
  if (foundSection == ini.sections.end()) {
    return std::nullopt;
  }
  const auto foundEntry = foundSection->second.find(key);
  if (foundEntry == foundSection->second.end()) {
    return std::nullopt;
  }
  return foundEntry->second;
}

std::optional<bool> ConfigurationFile::FindBool(const std::string& section, const std::string& key) {
  const auto value = Find(section, key);
  if (!value) {
    return std::nullopt;
  }
  return StringToBool(*value, DescribeEntry(section, key));
}

std::optional<double> ConfigurationFile::FindDouble(const std::string& section, const std::string& key) {
  const auto value = Find(section, key);
  if (!value) {
    return std::nullopt;
  }
  return ParseFloatingPoint(*value, DescribeEntry(section, key));
}

std::optional<std::size_t> ConfigurationFile::FindSize(const std::string& section, const std::string& key) {
  const auto value = Find(section, key);
  if (!value) {
    return std::nullopt;
  }
  return ParseSize(*value, DescribeEntry(section, key));
}

std::optional<std::size_t> ConfigurationFile::FindPositiveSize(const std::string& section, const std::string& key) {
  const auto value = Find(section, key);
  if (!value) {
    return std::nullopt;
  }
  return ParsePositiveSize(*value, DescribeEntry(section, key));
}

std::string ConfigurationFile::DescribeEntry(const std::string& section, const std::string& key) const {
  return "Configurator: " + path + " [" + section + "] " + key;
}

void ConfigurationFile::RejectUnknownEntries() const {
  std::vector<std::string> knownSections;
  for (const auto& known : knownKeys) {
    knownSections.push_back("[" + known.first + "]");
  }
  std::map<std::size_t, std::string> problems;
  for (const auto& [section, line] : sectionLines) {
    if (!knownKeys.contains(section)) {
      problems.emplace(
          line,
          "Configurator: " + path + " line " + std::to_string(line) + ": unknown section [" + section +
              "]; known sections are " + JoinStrings(knownSections, ", ") + ".");
    }
  }
  for (const auto& [entry, line] : entryLines) {
    const auto& [section, key] = entry;
    const auto known = knownKeys.find(section);
    if (known == knownKeys.end()) {
      if (!sectionLines.contains(section)) {
        problems.emplace(
            line,
            "Configurator: " + path + " line " + std::to_string(line) + ": key " + key +
                " comes before the first [Section] header.");
      }
    } else if (!known->second.contains(key)) {
      problems.emplace(line, DescribeEntry(section, key) + " on line " + std::to_string(line) + " is not a known key.");
    }
  }
  if (!problems.empty()) {
    throw std::invalid_argument(problems.begin()->second);
  }
}

Configurator::Configurator(int argc, char** argv) {
  argparse::ArgumentParser program(PROGRAM_NAME, VERSION);

  program.add_description("General-purpose simulation of noisy Clifford circuits and fault-tolerance protocols.");
  program.add_epilog(
      "______          _ _   _____ _           \n|  ___|        | | | /  ___(_)          \n| |_ __ _ _   _| | |_\\ "
      "`--. _ _ __ ___  \n|  _/ _` | | | | | __|`--. \\ | '_ ` _ \\ \n| || (_| | |_| | | |_/\\__/ / | | | | | |\n\\_| "
      "\\__,_|\\__,_|_|\\__\\____/|_|_| |_| |_|");

  program.add_argument("CONFIG_FILE")
      .help(
          "The path to a configuration file. Parameter values specified through command line arguments will take "
          "priority over values specified from the provided config file.")
      .default_value(DEFAULT_CONFIG_FILE);

  program.add_argument("-e", "--encodings")
      .help("The encodings of the quantum state information.")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-sf", "--sweep-factors")
      .help("The factors to visualize; CircuitDiagrams(N) limits saved trial replays (default 10).")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-c", "--circuit-configs")
      .help("The circuit configurations to be tested.")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-ns", "--noises")
      .help("The noise to be introduced to the circuit simulations.")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-dc", "--decoders")
      .help("The decoder type to be used for the error correcting step of the simulation.")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-si", "--simulators")
      .help("Quantum simulators: StabilizerState, StateVector, DensityMatrix, FrameFactoredStateVector.")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-bs", "--batch-size")
      .help("The number of trials to be completed during a single batch of the simulation.")
      .nargs(1);

  program.add_argument("-min", "--min-infidelity")
      .help("The minimum physical noise parameter to simulate.")
      .nargs(1)
      .scan<'g', double>();

  program.add_argument("-max", "--max-infidelity")
      .help("The maximum physical noise parameter to simulate.")
      .nargs(1)
      .scan<'g', double>();

  program.add_argument("-res", "--resolution")
      .help("The number of samples to be taken within the min to max physical metric range during the simulation.")
      .nargs(1);

  program.add_argument("-cth", "--convergence-threshold")
      .help("The accuracy threshold to reach before concluding the simulation.")
      .nargs(1)
      .scan<'g', double>();

  program.add_argument("-rd", "--result-dir").help("The path to an output directory for collated results and plots.");

  program.add_argument("-dd", "--data-dir").help("The path to an output directory for simulation results.");

  program.add_argument("-ld", "--log-dir").help("The path to an output directory for simulation logs.");

  program.add_argument("-sm", "--simulate")
      .help("Flag for running simulations of given parameters.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("-co", "--collate")
      .help("Flag for processing data in the data directory.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("-fco", "--force-collation")
      .help("Flag to regenerate collated data even when timestamp checks say it is current.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("-vz", "--visualize")
      .help("Flag for plotting the data in the results directory.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("-minL", "--min-logical")
      .help("Minimum logical metric value to display on plots.")
      .nargs(1)
      .scan<'g', double>();

  program.add_argument("-maxL", "--max-logical")
      .help("Maximum logical metric value to display on plots.")
      .nargs(1)
      .scan<'g', double>();

  program.add_argument("-cl", "--confidence-level")
      .help("The confidence level, in percent, for the confidence interval on the plotted data (0, 100).")
      .nargs(1)
      .scan<'g', double>();

  program.add_argument("-q", "--quiet")
      .help("Flag to silence warnings and other outputs.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("--debug", "--verbose")
      .help("Flag for debugging, which shows verbose output of most steps in the simulation.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("-qk", "--quick-simulation")
      .help(
          "Flag to skip zero-fault trials when UseFaultCountRange is True and InterpolateFaultCounts is False, by "
          "raising MinFaultCount to at least 1.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("-p", "--parallel").help("Flag to parallelize the simulation.").nargs(0).implicit_value(true);

  program.add_argument("--clear-cache")
      .help("Flag to clear cached artifacts at startup.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("--clear-data")
      .help("Clear selected data/resource artifacts for the configured run.")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-pe", "--plot-extension")
      .help("Plot output format / file extension (e.g. png, pdf, svg)")
      .nargs(1);

  std::optional<std::size_t> batchSizeOption;
  std::optional<std::size_t> resolutionOption;
  try {
    program.parse_args(argc, argv);
    const bool configFileGiven = program.is_used("CONFIG_FILE");
    const std::string configFileArgument = program.get<std::string>("CONFIG_FILE");
    bool configFileSeen = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (!argument.ends_with(".ini")) {
        continue;
      }
      if (configFileGiven && !configFileSeen && argument == configFileArgument) {
        configFileSeen = true;
        continue;
      }
      throw std::runtime_error(
          "Configurator: '" + argument +
          "' was read as an option value, not as the configuration file. Options that take a list read every "
          "argument up to the next option, so give the configuration file first: " +
          PROGRAM_NAME + " CONFIG_FILE [options].");
    }
    if (program.is_used("-bs")) {
      batchSizeOption = ParsePositiveSize(program.get<std::string>("-bs"), "Configurator --batch-size");
    }
    if (program.is_used("-res")) {
      resolutionOption = ParsePositiveSize(program.get<std::string>("-res"), "Configurator --resolution");
    }
    for (const std::string option : {"-min", "-max", "-cth", "-minL", "-maxL", "-cl"}) {
      if (program.is_used(option) && !std::isfinite(program.get<double>(option))) {
        throw std::invalid_argument("Configurator: the value of " + option + " must be a finite number.");
      }
    }
  } catch (const std::exception& err) {
    std::cerr << err.what() << std::endl;
    std::cerr << program;
    std::exit(1);
  }

  configFile = program.get<std::string>("CONFIG_FILE");
  ConfigurationFile file(configFile);

  std::string temp = file.Find(SECTION_CODE_INIT, "Encodings").value_or("");
  if (program.is_used("-e")) {
    encodings = program.get<std::vector<std::string>>("-e");
  } else {
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          file.DescribeEntry(SECTION_CODE_INIT, "Encodings") + " must contain at least one identifier.");
    }
    StringToVector(temp, encodings);
  }

  temp = file.Find(SECTION_DATA_PROCESSING, "SweepFactors").value_or("");
  if (program.is_used("-sf")) {
    sweepFactors = program.get<std::vector<std::string>>("-sf");
  } else if (!RemoveWhitespace(temp).empty()) {
    sweepFactors = SplitStringEveryDelimiter(temp, ',');
  }
  {
    const std::vector<std::string> physicalSweepFactorRoots = {
        "ChannelInfidelity",
        "ChannelStrength",
        "FaultProbability",
        "Negativity",
        "ProxyNegativity",
        "SamplingDistribution",
        "QuasiDistribution",
        "RejectionRanges",
        "StratifiedTrialWeight"};
    for (const auto& sweepFactor : sweepFactors) {
      const auto [sweepFactorRoot, sweepFactorAttribute] = ParseParameterizedIdentifier(sweepFactor);
      if (std::find(SWEEP_FACTOR_ROOTS.begin(), SWEEP_FACTOR_ROOTS.end(), sweepFactorRoot) ==
          SWEEP_FACTOR_ROOTS.end()) {
        throw std::invalid_argument(
            "Configurator: unsupported sweep factor '" + sweepFactor + "'. Supported sweep factors are " +
            JoinStrings(SWEEP_FACTOR_ROOTS, ", ") + ".");
      }
      if (sweepFactorRoot == "CircuitDiagrams" && RemoveWhitespace(sweepFactor) != "CircuitDiagrams") {
        ParseSize(sweepFactorAttribute, "SweepFactors CircuitDiagrams");
      }
      if (std::find(physicalSweepFactorRoots.begin(), physicalSweepFactorRoots.end(), sweepFactorRoot) ==
          physicalSweepFactorRoots.end()) {
        continue;
      }
      if (sweepFactorAttribute.empty()) {
        if (sweepFactor == sweepFactorRoot) {
          continue;
        }
      } else if (
          sweepFactor == sweepFactorRoot + "(" + sweepFactorAttribute + ")" &&
          (sweepFactorAttribute == "WRST" || sweepFactorAttribute == "AVG")) {
        continue;
      }
      throw std::invalid_argument("Unsupported physical sweep factor form: " + sweepFactor);
    }
  }

  temp = file.Find(SECTION_CODE_INIT, "Noises").value_or("");
  if (program.is_used("-ns")) {
    noises = program.get<std::vector<std::string>>("-ns");
  } else {
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          file.DescribeEntry(SECTION_CODE_INIT, "Noises") + " must contain at least one identifier.");
    }
    StringToVector(temp, noises);
  }

  noisePlacement = ParseNoisePlacement(file.Find(SECTION_CODE_INIT, "NoisePlacement").value_or("After"));

  temp = file.Find(SECTION_CODE_INIT, "CircuitLayouts").value_or("");
  if (program.is_used("-c")) {
    circuitConfigs = program.get<std::vector<std::string>>("-c");
  } else {
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          file.DescribeEntry(SECTION_CODE_INIT, "CircuitLayouts") + " must contain at least one identifier.");
    }
    StringToVector(temp, circuitConfigs);
  }

  const auto logicalMetricEntry = file.Find(SECTION_CODE_INIT, "LogicalMetric");
  if (!logicalMetricEntry) {
    throw std::invalid_argument(file.DescribeEntry(SECTION_CODE_INIT, "LogicalMetric") + " is required.");
  }
  temp = *logicalMetricEntry;
  {
    if (temp == "Infidelity") {
      logicalMetric = "Infidelity";
    } else if (temp == "Fidelity") {
      logicalMetric = "Fidelity";
    } else {
      throw std::invalid_argument(
          "Configurator: unsupported LogicalMetric value '" + temp + "'. Supported values are Fidelity, Infidelity.");
    }
  }

  const auto physicalMetricEntry = file.Find(SECTION_CODE_INIT, "PhysicalMetric");
  if (!physicalMetricEntry) {
    throw std::invalid_argument(file.DescribeEntry(SECTION_CODE_INIT, "PhysicalMetric") + " is required.");
  }
  const std::string physicalMetricInput = *physicalMetricEntry;
  {
    auto [metricRoot, metricArgs] = ParseParameterizedIdentifier(physicalMetricInput);
    if (metricRoot != "ChannelInfidelity") {
      throw std::invalid_argument(
          "PhysicalMetric must be ChannelInfidelity, ChannelInfidelity(WRST), or ChannelInfidelity(AVG).");
    }
    if (physicalMetricInput == "ChannelInfidelity" && metricArgs.empty()) {
      physicalMetric = "ChannelInfidelity(WRST)";
    } else if (physicalMetricInput == "ChannelInfidelity(WRST)" && metricArgs == "WRST") {
      physicalMetric = "ChannelInfidelity(WRST)";
    } else if (physicalMetricInput == "ChannelInfidelity(AVG)" && metricArgs == "AVG") {
      physicalMetric = "ChannelInfidelity(AVG)";
    } else {
      throw std::invalid_argument("Unsupported PhysicalMetric: " + physicalMetricInput);
    }
  }

  temp = file.Find(SECTION_CODE_INIT, "Decoders").value_or("");
  if (program.is_used("-dc")) {
    decoders = program.get<std::vector<std::string>>("-dc");
  } else {
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          file.DescribeEntry(SECTION_CODE_INIT, "Decoders") + " must contain at least one identifier.");
    }
    StringToVector(temp, decoders);
  }

  const auto simulatorsEntry = file.Find(SECTION_CODE_INIT, "Simulators");
  if (program.is_used("-si")) {
    simulators = program.get<std::vector<std::string>>("-si");
  } else if (simulatorsEntry && !RemoveWhitespace(*simulatorsEntry).empty()) {
    StringToVector(*simulatorsEntry, simulators);
  } else {
    simulators = {DEFAULT_SIMULATOR};
  }

  const auto batchSizeEntry = file.FindPositiveSize(SECTION_CODE_SIM, "BatchSize");
  if (batchSizeOption) {
    batchSize = *batchSizeOption;
  } else if (batchSizeEntry) {
    batchSize = *batchSizeEntry;
  } else {
    throw std::invalid_argument(file.DescribeEntry(SECTION_CODE_SIM, "BatchSize") + " is required.");
  }

  decompositionApproximationTolerance =
      file.FindDouble(SECTION_CODE_SIM, "DecompositionApproximationTolerance").value_or(0.0);
  if (decompositionApproximationTolerance < 0.0 || decompositionApproximationTolerance > 1.0) {
    throw std::invalid_argument("Configurator: CodeSim DecompositionApproximationTolerance must be in [0, 1].");
  }

  const auto convergenceThresholdEntry = file.FindDouble(SECTION_CODE_SIM, "ConvergenceThreshold");
  if (program.is_used("-cth")) {
    convergenceThreshold = program.get<double>("-cth");
  } else if (convergenceThresholdEntry) {
    convergenceThreshold = *convergenceThresholdEntry;
  } else {
    throw std::invalid_argument(file.DescribeEntry(SECTION_CODE_SIM, "ConvergenceThreshold") + " is required.");
  }
  if (convergenceThreshold < 0.0) {
    throw std::invalid_argument("Configurator: ConvergenceThreshold must not be negative.");
  }

  const auto maxPhysicalMetricEntry = file.FindDouble(SECTION_CODE_SIM, "MaxPhysicalMetric");
  if (program.is_used("-max")) {
    maxPhysicalMetric = program.get<double>("-max");
  } else if (maxPhysicalMetricEntry) {
    maxPhysicalMetric = *maxPhysicalMetricEntry;
  } else {
    throw std::invalid_argument(file.DescribeEntry(SECTION_CODE_SIM, "MaxPhysicalMetric") + " is required.");
  }

  const auto minPhysicalMetricEntry = file.FindDouble(SECTION_CODE_SIM, "MinPhysicalMetric");
  if (program.is_used("-min")) {
    minPhysicalMetric = program.get<double>("-min");
  } else if (minPhysicalMetricEntry) {
    minPhysicalMetric = *minPhysicalMetricEntry;
  } else {
    throw std::invalid_argument(file.DescribeEntry(SECTION_CODE_SIM, "MinPhysicalMetric") + " is required.");
  }

  const auto resolutionEntry = file.FindPositiveSize(SECTION_CODE_SIM, "Resolution");
  if (resolutionOption) {
    resolution = *resolutionOption;
  } else if (resolutionEntry) {
    resolution = *resolutionEntry;
  } else {
    throw std::invalid_argument(file.DescribeEntry(SECTION_CODE_SIM, "Resolution") + " is required.");
  }
  if (!(minPhysicalMetric > 0.0 && minPhysicalMetric <= maxPhysicalMetric &&
        maxPhysicalMetric <= MAXIMUM_CHANNEL_INFIDELITY)) {
    throw std::invalid_argument(
        "Configurator: MinPhysicalMetric (" + ToScientificString(minPhysicalMetric) + ") and MaxPhysicalMetric (" +
        ToScientificString(maxPhysicalMetric) +
        ") must satisfy 0 < MinPhysicalMetric <= MaxPhysicalMetric <= 1; channel infidelity is at most 1.");
  }
  if (resolution == 1 && minPhysicalMetric != maxPhysicalMetric) {
    throw std::invalid_argument(
        "Configurator: Resolution 1 simulates one physical-metric point, so MinPhysicalMetric (" +
        ToScientificString(minPhysicalMetric) + ") must equal MaxPhysicalMetric (" +
        ToScientificString(maxPhysicalMetric) + ").");
  }

  useRejectionSampling = file.FindBool(SECTION_CODE_SIM, "UseRejectionSampling").value_or(true);
  minimumRejectionAcceptance =
      file.FindDouble(SECTION_CODE_SIM, "MinimumRejectionAcceptance").value_or(minimumRejectionAcceptance);
  if (minimumRejectionAcceptance <= 0.0 || minimumRejectionAcceptance > 1.0) {
    throw std::invalid_argument("Configurator: CodeSim MinimumRejectionAcceptance must be in (0, 1].");
  }
  maxAttemptsPerTrial = file.FindPositiveSize(SECTION_CODE_SIM, "MaxAttemptsPerTrial").value_or(maxAttemptsPerTrial);
  interpolateFaultCounts = file.FindBool(SECTION_CODE_SIM, "InterpolateFaultCounts").value_or(true);
  useFaultCountRange = file.FindBool(SECTION_CODE_SIM, "UseFaultCountRange").value_or(false);
  minFaultCount = file.FindSize(SECTION_CODE_SIM, "MinFaultCount").value_or(minFaultCount);
  maxFaultCount = file.FindSize(SECTION_CODE_SIM, "MaxFaultCount").value_or(maxFaultCount);
  if (useFaultCountRange && minFaultCount > maxFaultCount) {
    throw std::invalid_argument(
        file.DescribeEntry(SECTION_CODE_SIM, "MinFaultCount") + " (" + std::to_string(minFaultCount) +
        ") must not exceed MaxFaultCount (" + std::to_string(maxFaultCount) + ") when UseFaultCountRange is true.");
  }

  // An absent key keeps the current path; an empty value falls back to the default folder name.
  const auto ResolveDirectory = [&](const std::string& key,
                                    const std::string& option,
                                    const std::filesystem::path& current,
                                    const char* fallback) {
    const auto entry = file.Find(SECTION_DATA_PROCESSING, key);
    std::string directory =
        (program.is_used(option) ? program.get<std::string>(option) : entry.value_or(current.string()));
    if (directory.find_first_not_of(" \t") == std::string::npos) {
      directory = fallback;
    }
    return directory;
  };
  resultsDir = ResolveDirectory("ResultsDirectory", "-rd", RESULTS_PATH, DEFAULT_RESULTS_DIRECTORY);
  dataDir = ResolveDirectory("DataDirectory", "-dd", DATA_PATH, DEFAULT_DATA_DIRECTORY);
  loggingDir = ResolveDirectory("LogsDirectory", "-ld", LOGGING_PATH, DEFAULT_LOGGING_DIRECTORY);

  simulate = file.FindBool(SECTION_DATA_PROCESSING, "Simulate").value_or(false);
  if (program.is_used("-sm")) {
    simulate = program.get<bool>("-sm");
  }

  collate = file.FindBool(SECTION_DATA_PROCESSING, "Collate").value_or(false);
  if (program.is_used("-co")) {
    collate = program.get<bool>("-co");
  }

  forceCollation = file.FindBool(SECTION_DATA_PROCESSING, "ForceCollation").value_or(false);
  if (program.is_used("-fco") || program.is_used("--force-collation")) {
    forceCollation = true;
  }
  if (forceCollation) {
    collate = true;
  }

  visualize = file.FindBool(SECTION_DATA_PROCESSING, "Visualize").value_or(false);
  if (program.is_used("-vz")) {
    visualize = program.get<bool>("-vz");
  }
  if (visualize && sweepFactors.empty()) {
    throw std::invalid_argument(
        file.DescribeEntry(SECTION_DATA_PROCESSING, "SweepFactors") +
        " must name at least one sweep factor when Visualize is true; otherwise nothing is plotted.");
  }

  minLogicalView = file.FindDouble(SECTION_DATA_PROCESSING, "MinLogicalView").value_or(0.0);
  if (program.is_used("-minL")) {
    minLogicalView = program.get<double>("-minL");
  }

  maxLogicalView = file.FindDouble(SECTION_DATA_PROCESSING, "MaxLogicalView").value_or(1.0);
  if (program.is_used("-maxL")) {
    maxLogicalView = program.get<double>("-maxL");
  }

  minPhysicalView = file.FindDouble(SECTION_DATA_PROCESSING, "MinPhysicalView").value_or(minPhysicalMetric);
  maxPhysicalView = file.FindDouble(SECTION_DATA_PROCESSING, "MaxPhysicalView").value_or(maxPhysicalMetric);
  if (minLogicalView > maxLogicalView) {
    throw std::invalid_argument(
        "Configurator: MinLogicalView (" + ToScientificString(minLogicalView) + ") must not exceed MaxLogicalView (" +
        ToScientificString(maxLogicalView) + ").");
  }
  if (minPhysicalView > maxPhysicalView) {
    throw std::invalid_argument(
        "Configurator: MinPhysicalView (" + ToScientificString(minPhysicalView) +
        ") must not exceed MaxPhysicalView (" + ToScientificString(maxPhysicalView) +
        "); an absent view bound defaults to the matching physical-metric bound.");
  }

  metricAxisLogScale = file.FindBool(SECTION_DATA_PROCESSING, "MetricAxisLogScale").value_or(true);
  sweptAxisLogScale = file.FindBool(SECTION_DATA_PROCESSING, "SweptAxisLogScale").value_or(false);
  displayShadedUncertainty = file.FindBool(SECTION_DATA_PROCESSING, "DisplayShadedUncertainty").value_or(true);
  displayLinearReference = file.FindBool(SECTION_DATA_PROCESSING, "DisplayLinearReference").value_or(false);

  const auto confidenceLevelEntry = file.FindDouble(SECTION_DATA_PROCESSING, "ConfidenceLevel");
  if (program.is_used("-cl")) {
    confidenceLevel = program.get<double>("-cl");
  } else if (confidenceLevelEntry) {
    confidenceLevel = *confidenceLevelEntry;
  } else {
    throw std::invalid_argument(file.DescribeEntry(SECTION_DATA_PROCESSING, "ConfidenceLevel") + " is required.");
  }
  if (!(confidenceLevel > 0.0 && confidenceLevel < MAXIMUM_CONFIDENCE_LEVEL_PERCENT)) {
    throw std::invalid_argument("Configurator: ConfidenceLevel is a percentage and must be in (0, 100).");
  }

  darkMode = file.FindBool(SECTION_DATA_PROCESSING, "DarkMode").value_or(false);

  plotExtension = file.Find(SECTION_DATA_PROCESSING, "PlotExtension").value_or(DEFAULT_PLOT_EXTENSION);
  if (program.is_used("-pe")) {
    plotExtension = program.get<std::string>("-pe");
  }
  if (RemoveWhitespace(plotExtension).empty()) {
    plotExtension = DEFAULT_PLOT_EXTENSION;
  }

  temp = file.Find(SECTION_DATA_PROCESSING, "CurveFitting").value_or("Hill");
  const std::string normalizedCurveFittingMode = ConvertStringToUppercase(RemoveWhitespace(temp));
  if (normalizedCurveFittingMode == "HILL") {
    curveFittingMode = "Hill";
  } else if (normalizedCurveFittingMode == "NONE") {
    curveFittingMode = "None";
  } else {
    throw std::invalid_argument(
        "Configurator: unsupported CurveFitting mode '" + temp + "'. Supported values are None, Hill.");
  }

  temp = file.Find(SECTION_DATA_PROCESSING, "Estimator").value_or("NIS");
  StringToVector(temp, estimators);
  if (estimators.empty()) {
    throw std::invalid_argument("Configurator: Estimator must include at least one value (IS, NIS, RIS).");
  }
  std::vector<std::string> normalizedEstimators;
  for (const auto& estimator : estimators) {
    const std::string normalizedEstimator = ConvertStringToUppercase(RemoveWhitespace(estimator));
    if (normalizedEstimator == "IS") {
      if (std::find(normalizedEstimators.begin(), normalizedEstimators.end(), "IS") == normalizedEstimators.end()) {
        normalizedEstimators.push_back("IS");
      }
    } else if (normalizedEstimator == "NIS") {
      if (std::find(normalizedEstimators.begin(), normalizedEstimators.end(), "NIS") == normalizedEstimators.end()) {
        normalizedEstimators.push_back("NIS");
      }
    } else if (normalizedEstimator == "RIS") {
      if (std::find(normalizedEstimators.begin(), normalizedEstimators.end(), "RIS") == normalizedEstimators.end()) {
        normalizedEstimators.push_back("RIS");
      }
    } else {
      throw std::invalid_argument(
          "Configurator: unsupported Estimator value '" + estimator + "'. Supported values are IS, NIS, RIS.");
    }
  }
  estimators = normalizedEstimators;

  quiet = file.FindBool(SECTION_GENERAL, "Quiet").value_or(false);
  if (program.is_used("-q")) {
    quiet = program.get<bool>("-q");
  }

  verbose = file.FindBool(SECTION_GENERAL, "Verbose").value_or(false);
  if (program.is_used("--verbose")) {
    verbose = program.get<bool>("--verbose");
  }

  quickSimulation = file.FindBool(SECTION_GENERAL, "QuickSimulation").value_or(false);
  if (program.is_used("-qk")) {
    quickSimulation = program.get<bool>("-qk");
  }

  parallel = file.FindBool(SECTION_GENERAL, "Parallel").value_or(false);
  if (program.is_used("-p")) {
    parallel = program.get<bool>("-p");
  }

  const std::string maxWorkersText = file.Find(SECTION_GENERAL, "MaxWorkers").value_or("");
  maxWorkers =
      ((RemoveWhitespace(maxWorkersText).empty() || RemoveWhitespace(maxWorkersText) == "0")
           ? 0
           : ParsePositiveSize(maxWorkersText, file.DescribeEntry(SECTION_GENERAL, "MaxWorkers")));

  bool clearCache = file.FindBool(SECTION_GENERAL, "ClearCache").value_or(false);
  if (program.is_used("--clear-cache")) {
    clearCache = program.get<bool>("--clear-cache");
  }

  const auto clearDataEntry = file.Find(SECTION_GENERAL, "ClearData");
  std::vector<std::string> clearDataTokens;
  if (program.is_used("--clear-data")) {
    clearDataTokens = program.get<std::vector<std::string>>("--clear-data");
  } else if (clearDataEntry) {
    clearDataTokens = SplitStringEveryDelimiter(*clearDataEntry, ',');
  }

  file.RejectUnknownEntries();

  RESET_CACHE = clearCache;
  CLEAR_DATA_TARGETS.clear();
  for (const std::string& clearDataToken : clearDataTokens) {
    const std::string normalizedToken = RemoveWhitespace(clearDataToken);
    if (normalizedToken.empty()) {
      continue;
    }
    CLEAR_DATA_TARGETS.insert(ConstructDataCacheClearTargetIdentifier(normalizedToken));
  }

  if (quiet) {
    LOGGING = Logging::NONE;
  } else if (verbose) {
    LOGGING = Logging::VERBOSE;
  }

  DATA_PATH = std::filesystem::path(dataDir);
  RESULTS_PATH = std::filesystem::path(resultsDir);
  LOGGING_PATH = std::filesystem::path(loggingDir);

  for (const auto& decoder : decoders) {
    (void)Decoding::ConstructDecoderIdentifier(decoder);
  }

  // Entries that resolve to the same identifier describe one configuration, so later ones are dropped.
  const auto CollapseEquivalentEntries = [](std::vector<std::string>& entries,
                                            const std::string& key,
                                            const std::function<std::string(const std::string&)>& identify) {
    std::vector<std::string> kept;
    std::map<std::string, std::string> firstEntryByIdentifier;
    for (const auto& entry : entries) {
      std::string identifier;
      try {
        identifier = identify(entry);
      } catch (const std::exception&) {
        identifier = entry;
      }
      const auto [first, inserted] = firstEntryByIdentifier.emplace(identifier, entry);
      if (inserted) {
        kept.push_back(entry);
      } else if (Verbose()) {
        std::cerr << "Note: " << key << " entry '" << entry << "' resolves to the same identifier as '" << first->second
                  << "' and is used once.\n";
      }
    }
    entries = std::move(kept);
  };
  CollapseEquivalentEntries(circuitConfigs, "CircuitLayouts", [](const std::string& entry) {
    return Circuit::ConstructCircuitIdentifier(entry);
  });
  CollapseEquivalentEntries(
      encodings, "Encodings", [](const std::string& entry) { return Encoding::ConstructEncodingIdentifier(entry); });
  CollapseEquivalentEntries(
      noises, "Noises", [](const std::string& entry) { return Noise::ConstructNoiseIdentifier(entry); });
  CollapseEquivalentEntries(
      decoders, "Decoders", [](const std::string& entry) { return Decoding::ConstructDecoderIdentifier(entry); });
  CollapseEquivalentEntries(simulators, "Simulators", [](const std::string& entry) {
    return Simulator::ConstructSimulatorIdentifier(RemoveWhitespace(entry));
  });
  CollapseEquivalentEntries(
      sweepFactors, "SweepFactors", [](const std::string& entry) { return RemoveWhitespace(entry); });

  if (Verbose()) {
    std::cout << "configFile: " << configFile << "\n"
              << "simulate: " << simulate << "\n"
              << "collate: " << collate << "\n"
              << "forceCollation: " << forceCollation << "\n"
              << "visualize: " << visualize << "\n"
              << "quiet: " << quiet << "\n"
              << "verbose: " << verbose << "\n"
              << "quickSimulation: " << quickSimulation << "\n"
              << "parallel: " << parallel << "\n"
              << "maxWorkers: " << maxWorkers << "\n"
              << "clearCache: " << RESET_CACHE << "\n"
              << "clearDataTargets: ";
    for (const auto& clearDataTarget : CLEAR_DATA_TARGETS) {
      std::cout << clearDataTarget << " ";
    }
    std::cout << "\n"
              << "dataDir: " << dataDir << "\n"
              << "resultsDir: " << resultsDir << "\n"
              << "loggingDir: " << loggingDir << "\n"
              << "batchSize: " << batchSize << "\n"
              << "decompositionApproximationTolerance: " << decompositionApproximationTolerance << "\n"
              << "logicalMetric: " << logicalMetric << "\n"
              << "physicalMetric: " << physicalMetric << "\n"
              << "noisePlacement: " << NoisePlacementToString(noisePlacement) << "\n"
              << "minPhysicalMetric: " << minPhysicalMetric << "\n"
              << "maxPhysicalMetric: " << maxPhysicalMetric << "\n"
              << "minLogicalView: " << minLogicalView << "\n"
              << "maxLogicalView: " << maxLogicalView << "\n"
              << "minPhysicalView: " << minPhysicalView << "\n"
              << "maxPhysicalView: " << maxPhysicalView << "\n"
              << "metricAxisLogScale: " << metricAxisLogScale << "\n"
              << "sweptAxisLogScale: " << sweptAxisLogScale << "\n"
              << "displayShadedUncertainty: " << displayShadedUncertainty << "\n"
              << "displayLinearReference: " << displayLinearReference << "\n"
              << "resolution: " << resolution << "\n"
              << "useRejectionSampling: " << useRejectionSampling << "\n"
              << "minimumRejectionAcceptance: " << minimumRejectionAcceptance << "\n"
              << "interpolateFaultCounts: " << interpolateFaultCounts << "\n"
              << "useFaultCountRange: " << useFaultCountRange << "\n"
              << "minFaultCount: " << minFaultCount << "\n"
              << "maxFaultCount: " << maxFaultCount << "\n"
              << "convergenceThreshold: " << convergenceThreshold << "\n"
              << "confidenceLevel: " << confidenceLevel << "\n"
              << "curveFittingMode: " << curveFittingMode << "\n"
              << "encodings: ";
    for (const auto& code : encodings) {
      std::cout << code << " ";
    }
    std::cout << "\nsweepFactors: ";
    for (const auto& sweepFactor : sweepFactors) {
      std::cout << sweepFactor << " ";
    }
    std::cout << "\nnoises: ";
    for (const auto& noise : noises) {
      std::cout << noise << " ";
    }
    std::cout << "\ncircuitConfigs: ";
    for (const auto& state : circuitConfigs) {
      std::cout << state << " ";
    }
    std::cout << "\ndecoders: ";
    for (const auto& decoder : decoders) {
      std::cout << decoder << " ";
    }
    std::cout << "\nestimators: ";
    for (const auto& estimator : estimators) {
      std::cout << estimator << " ";
    }
    std::cout << "\n";
  }
}
