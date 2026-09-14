////////////////////////////////////////////////////////////
/// @file Configurator.cpp
/// @brief Implementation of the Configurator class for command-line and INI file configuration.
///
/// This file contains the implementation of the Configurator class, which handles
/// command-line argument parsing, INI configuration file processing, and parameter
/// management for FaultSim simulations. It provides a unified interface for
/// configuring all simulation parameters.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Configurator.hpp"

#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <cctype>
#include <cmath>

std::filesystem::path DATA_PATH = "Data";
std::filesystem::path RESULTS_PATH = "Results";
std::filesystem::path RESOURCES_PATH = "Resources";
std::filesystem::path LOGGING_PATH = "Logging";
bool RESET_CACHE = false;
std::unordered_set<std::string> CLEAR_DATA_TARGETS;

std::string RemoveAllWhitespace(
    const std::string& input) {
  return RemoveWhitespace(input);
}

std::string ConvertStringToUppercase(
    const std::string& input) {
  std::string output = input;
  std::transform(
      output.begin(),
      output.end(),
      output.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return output;
}

template <typename T>
void stringToVector(
    const std::string& str,
    std::vector<T>& vec) {
  vec.clear();
  std::stringstream stream(str);
  std::string tempStr;

  while (std::getline(stream, tempStr, ',')) {
    tempStr = RemoveWhitespace(tempStr);
    T temp;
    if constexpr (std::is_same_v<T, bool>) {
      temp = stringToBool(tempStr);
    } else {
      std::stringstream(tempStr) >> temp;
    }
    vec.push_back(temp);
  }
}

bool stringToBool(
    const std::string& str) {
  return str == "true" || str == "yes" || str == "Yes" || str == "True";
}

Configurator::Configurator(
    int argc,
    char** argv) {
  argparse::ArgumentParser program(PROGRAM_NAME, VERSION);

  program.add_description("General-purpose simulation of noisy Clifford circuits and fault-tolerance protocols.");
  program.add_epilog("______          _ _   _____ _           \n|  ___|        | | | /  ___(_)          \n| |_ __ _ _   _| | |_\\ `--. _ _ __ ___  \n|  _/ _` | | | | | __|`--. \\ | '_ ` _ \\ \n| || (_| | |_| | | |_/\\__/ / | | | | | |\n\\_| \\__,_|\\__,_|_|\\__\\____/|_|_| |_| |_|");

  program.add_argument("CONFIG_FILE")
      .help("The path to a configuration file. Parameter values specified through command line arguments will take priority over values specified from the provided config file.")
      .default_value(DEFAULT_CONFIG_FILE);

  program.add_argument("-e", "--encodings")
      .help("The encodings of the quantum state information.")
      .nargs(argparse::nargs_pattern::at_least_one);

  program.add_argument("-sf", "--sweep-factors")
      .help("The factors of the simulation to sweep over when visualizing data.")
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
      .help("Quantum simulators: StabilizerState, StateVector, DensityMatrix.")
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

  program.add_argument("-rd", "--result-dir")
      .help("The path to an output directory for collated results and plots.");

  program.add_argument("-dd", "--data-dir")
      .help("The path to an output directory for simulation results.");

  program.add_argument("-ld", "--log-dir")
      .help("The path to an output directory for simulation logs.");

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
      .help("The confidence level for the confidence interval on the plotted data (0, 100).")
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
      .help("Flag to expedite the simulation by assuming an ECC can correct all errors when there are <=(Distance-1)/2 number of faults present in a given trial.")
      .nargs(0)
      .implicit_value(true);

  program.add_argument("-p", "--parallel")
      .help("Flag to parallelize the simulation.")
      .nargs(0)
      .implicit_value(true);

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

  try {
    program.parse_args(argc, argv);
  } catch (const std::runtime_error& err) {
    std::cerr << err.what() << std::endl;
    std::cerr << program;
    std::exit(1);
  }

  configFile = program.get<std::string>("CONFIG_FILE");
  std::ifstream fin(configFile);
  if (!fin) {
    throw std::runtime_error(
        "Configurator: unable to open configuration file: " + configFile);
  }
  inipp::Ini<char> ini;
  ini.parse(fin);

  std::string temp;
  if (program.is_used("-e")) {
    encodings = program.get<std::vector<std::string>>("-e");
  } else {
    temp.clear();
    inipp::get_value(ini.sections[SECTION_CODE_INIT], "Encodings", temp);
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          "Configurator: CodeInit Encodings must contain at least one identifier.");
    }
    stringToVector(temp, encodings);
  }

  std::string diagramLimit = "10";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "CircuitVisualizationLimit", diagramLimit);
  circuitVisualizationLimit = ParseSize(diagramLimit, "CircuitVisualizationLimit");

  if (program.is_used("-sf")) {
    sweepFactors = program.get<std::vector<std::string>>("-sf");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "SweepFactors", temp);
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
      if (std::find(
              physicalSweepFactorRoots.begin(),
              physicalSweepFactorRoots.end(),
              sweepFactorRoot) == physicalSweepFactorRoots.end()) {
        continue;
      }
      if (sweepFactorAttribute.empty()) {
        if (sweepFactor == sweepFactorRoot) {
          continue;
        }
      } else if (sweepFactor == sweepFactorRoot + "(" + sweepFactorAttribute + ")" &&
                 (sweepFactorAttribute == "WRST" || sweepFactorAttribute == "AVG")) {
        continue;
      }
      throw std::invalid_argument("Unsupported physical sweep factor form: " + sweepFactor);
    }
  }

  if (program.is_used("-ns")) {
    noises = program.get<std::vector<std::string>>("-ns");
  } else {
    temp.clear();
    inipp::get_value(ini.sections[SECTION_CODE_INIT], "Noises", temp);
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          "Configurator: CodeInit Noises must contain at least one identifier.");
    }
    stringToVector(temp, noises);
  }

  temp = "After";
  inipp::get_value(ini.sections[SECTION_CODE_INIT], "NoisePlacement", temp);
  noisePlacement = ParseNoisePlacement(temp);

  if (program.is_used("-c")) {
    circuitConfigs = program.get<std::vector<std::string>>("-c");
  } else {
    temp.clear();
    inipp::get_value(ini.sections[SECTION_CODE_INIT], "CircuitLayouts", temp);
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          "Configurator: CodeInit CircuitLayouts must contain at least one identifier.");
    }
    stringToVector(temp, circuitConfigs);
  }

  if (ini.sections[SECTION_CODE_INIT].contains("Metrics")) {
    throw std::invalid_argument(
        "Configurator: legacy CodeInit key Metrics is no longer supported. Use LogicalMetric.");
  }
  if (ini.sections[SECTION_CODE_SIM].contains("MinChannelInfidelity")) {
    throw std::invalid_argument(
        "Configurator: legacy CodeSim key MinChannelInfidelity is no longer supported. Use MinPhysicalMetric.");
  }
  if (ini.sections[SECTION_CODE_SIM].contains("MaxChannelInfidelity")) {
    throw std::invalid_argument(
        "Configurator: legacy CodeSim key MaxChannelInfidelity is no longer supported. Use MaxPhysicalMetric.");
  }

  if (!inipp::get_value(ini.sections[SECTION_CODE_INIT], "LogicalMetric", temp)) {
    throw std::invalid_argument("Configurator: CodeInit LogicalMetric is required.");
  }
  {
    if (temp == "Infidelity") {
      logicalMetric = "Infidelity";
    } else if (temp == "Fidelity") {
      logicalMetric = "Fidelity";
    } else {
      throw std::invalid_argument(
          "Configurator: unsupported LogicalMetric value '" + temp +
          "'. Supported values are Fidelity, Infidelity.");
    }
  }

  std::string physicalMetricInput;
  if (!inipp::get_value(ini.sections[SECTION_CODE_INIT], "PhysicalMetric", physicalMetricInput)) {
    throw std::invalid_argument("Configurator: CodeInit PhysicalMetric is required.");
  }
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

  if (program.is_used("-dc")) {
    decoders = program.get<std::vector<std::string>>("-dc");
  } else {
    temp.clear();
    inipp::get_value(ini.sections[SECTION_CODE_INIT], "Decoders", temp);
    if (RemoveWhitespace(temp).empty()) {
      throw std::invalid_argument(
          "Configurator: CodeInit Decoders must contain at least one identifier.");
    }
    stringToVector(temp, decoders);
  }

  if (program.is_used("-si")) {
    simulators = program.get<std::vector<std::string>>("-si");
  } else if (inipp::get_value(ini.sections[SECTION_CODE_INIT], "Simulators", temp)) {
    stringToVector(temp, simulators);
  } else {
    simulators = {"StabilizerState"};
  }

  std::string batchSizeText;
  if (program.is_used("-bs")) {
    batchSizeText = program.get<std::string>("-bs");
  } else {
    inipp::get_value(ini.sections[SECTION_CODE_SIM], "BatchSize", batchSizeText);
  }
  batchSize = ParsePositiveSize(batchSizeText, "Configurator CodeSim BatchSize");

  decompositionApproximationTolerance = 0.0;
  std::string decompositionApproximationToleranceText;
  if (inipp::get_value(
          ini.sections[SECTION_CODE_SIM],
          "DecompositionApproximationTolerance",
          decompositionApproximationToleranceText)) {
    const std::string normalizedToleranceText =
        RemoveWhitespace(decompositionApproximationToleranceText);
    const bool containsDigit =
        std::any_of(
            normalizedToleranceText.begin(),
            normalizedToleranceText.end(),
            [](const unsigned char character) {
              return std::isdigit(character) != 0;
            });
    const bool containsOnlyNumericSyntax =
        std::all_of(
            normalizedToleranceText.begin(),
            normalizedToleranceText.end(),
            [](const unsigned char character) {
              return std::isdigit(character) != 0 ||
                  character == '+' || character == '-' ||
                  character == '.' || character == 'e' ||
                  character == 'E';
            });
    if (!containsDigit || !containsOnlyNumericSyntax) {
      throw std::invalid_argument(
          "Configurator: CodeSim DecompositionApproximationTolerance must be a number in [0, 1].");
    }
    std::size_t parsedLength = 0;
    try {
      decompositionApproximationTolerance =
          std::stod(
              normalizedToleranceText,
              &parsedLength);
    } catch (const std::exception&) {
      throw std::invalid_argument(
          "Configurator: CodeSim DecompositionApproximationTolerance must be a number in [0, 1].");
    }
    if (parsedLength != normalizedToleranceText.size()) {
      throw std::invalid_argument(
          "Configurator: CodeSim DecompositionApproximationTolerance must be a number in [0, 1].");
    }
  }
  if (!std::isfinite(decompositionApproximationTolerance) ||
      decompositionApproximationTolerance < 0.0 ||
      decompositionApproximationTolerance > 1.0) {
    throw std::invalid_argument(
        "Configurator: CodeSim DecompositionApproximationTolerance must be finite and in [0, 1].");
  }

  if (program.is_used("-cth")) {
    convergenceThreshold = program.get<double>("-cth");
  } else {
    inipp::get_value(ini.sections[SECTION_CODE_SIM], "ConvergenceThreshold", convergenceThreshold);
  }

  if (program.is_used("-max")) {
    maxPhysicalMetric = program.get<double>("-max");
  } else {
    if (!inipp::get_value(ini.sections[SECTION_CODE_SIM], "MaxPhysicalMetric", maxPhysicalMetric)) {
      throw std::invalid_argument("Configurator: CodeSim MaxPhysicalMetric is required.");
    }
  }

  if (program.is_used("-min")) {
    minPhysicalMetric = program.get<double>("-min");
  } else {
    if (!inipp::get_value(ini.sections[SECTION_CODE_SIM], "MinPhysicalMetric", minPhysicalMetric)) {
      throw std::invalid_argument("Configurator: CodeSim MinPhysicalMetric is required.");
    }
  }

  std::string resolutionText;
  if (program.is_used("-res")) {
    resolutionText = program.get<std::string>("-res");
  } else {
    inipp::get_value(ini.sections[SECTION_CODE_SIM], "Resolution", resolutionText);
  }
  resolution = ParsePositiveSize(resolutionText, "Configurator CodeSim Resolution");

  temp = "true";
  inipp::get_value(ini.sections[SECTION_CODE_SIM], "UseRejectionSampling", temp);
  useRejectionSampling = stringToBool(temp);
  inipp::get_value(
      ini.sections[SECTION_CODE_SIM],
      "MinimumRejectionAcceptance",
      minimumRejectionAcceptance);
  if (minimumRejectionAcceptance <= 0.0 ||
      minimumRejectionAcceptance > 1.0) {
    throw std::invalid_argument(
        "Configurator: CodeSim MinimumRejectionAcceptance must be in (0, 1].");
  }
  temp = "true";
  inipp::get_value(ini.sections[SECTION_CODE_SIM], "InterpolateFaultCounts", temp);
  interpolateFaultCounts = stringToBool(temp);
  temp = "false";
  inipp::get_value(ini.sections[SECTION_CODE_SIM], "UseFaultCountRange", temp);
  useFaultCountRange = stringToBool(temp);
  std::string minFaultCountText = "1";
  inipp::get_value(ini.sections[SECTION_CODE_SIM], "MinFaultCount", minFaultCountText);
  minFaultCount = ParseSize(minFaultCountText, "Configurator CodeSim MinFaultCount");

  std::string maxFaultCountText = "100";
  inipp::get_value(ini.sections[SECTION_CODE_SIM], "MaxFaultCount", maxFaultCountText);
  maxFaultCount = ParseSize(maxFaultCountText, "Configurator CodeSim MaxFaultCount");

  if (program.is_used("-rd")) {
    resultsDir = program.get<std::string>("-rd");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "ResultsDirectory", resultsDir);
  }

  if (program.is_used("-dd")) {
    dataDir = program.get<std::string>("-dd");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "DataDirectory", dataDir);
  }

  if (program.is_used("-ld")) {
    loggingDir = program.get<std::string>("-ld");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "LogsDirectory", loggingDir);
  }

  if (program.is_used("-sm")) {
    simulate = program.get<bool>("-sm");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "Simulate", temp);
    simulate = stringToBool(temp);
  }

  if (program.is_used("-co")) {
    collate = program.get<bool>("-co");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "Collate", temp);
    collate = stringToBool(temp);
  }

  if (program.is_used("-fco") || program.is_used("--force-collation")) {
    forceCollation = true;
  } else {
    temp = "false";
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "ForceCollation", temp);
    forceCollation = stringToBool(temp);
  }
  if (forceCollation) {
    collate = true;
  }

  if (program.is_used("-vz")) {
    visualize = program.get<bool>("-vz");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "Visualize", temp);
    visualize = stringToBool(temp);
  }

  if (program.is_used("-minL")) {
    minLogicalView = program.get<double>("-minL");
  } else {
    minLogicalView = 0.0;
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "MinLogicalView", minLogicalView);
  }

  if (program.is_used("-maxL")) {
    maxLogicalView = program.get<double>("-maxL");
  } else {
    maxLogicalView = 1.0;
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "MaxLogicalView", maxLogicalView);
  }

  minPhysicalView = minPhysicalMetric;
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "MinPhysicalView", minPhysicalView);
  maxPhysicalView = maxPhysicalMetric;
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "MaxPhysicalView", maxPhysicalView);

  temp = "true";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "MetricAxisLogScale", temp);
  metricAxisLogScale = stringToBool(temp);
  temp = "false";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "SweptAxisLogScale", temp);
  sweptAxisLogScale = stringToBool(temp);
  temp = "true";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "DisplayShadedUncertainty", temp);
  displayShadedUncertainty = stringToBool(temp);
  temp = "false";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "DisplayLinearReference", temp);
  displayLinearReference = stringToBool(temp);

  if (program.is_used("-cl")) {
    confidenceLevel = program.get<double>("-cl");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "ConfidenceLevel", confidenceLevel);
  }

  temp = "false";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "DarkMode", temp);
  darkMode = stringToBool(temp);

  plotExtension = "png";
  if (program.is_used("-pe")) {
    plotExtension = program.get<std::string>("-pe");
  } else {
    inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "PlotExtension", plotExtension);
  }

  temp = "Hill";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "CurveFitting", temp);
  const std::string normalizedCurveFittingMode =
      ConvertStringToUppercase(RemoveAllWhitespace(temp));
  if (normalizedCurveFittingMode == "HILL") {
    curveFittingMode = "Hill";
  } else if (normalizedCurveFittingMode == "NONE") {
    curveFittingMode = "None";
  } else {
    throw std::invalid_argument(
        "Configurator: unsupported CurveFitting mode '" + temp +
        "'. Supported values are None, Hill.");
  }

  temp = "NIS";
  inipp::get_value(ini.sections[SECTION_DATA_PROCESSING], "Estimator", temp);
  stringToVector(temp, estimators);
  if (estimators.empty()) {
    throw std::invalid_argument(
        "Configurator: Estimator must include at least one value (IS, NIS, RIS).");
  }
  std::vector<std::string> normalizedEstimators;
  for (const auto& estimator : estimators) {
    const std::string normalizedEstimator =
        ConvertStringToUppercase(RemoveAllWhitespace(estimator));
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
          "Configurator: unsupported Estimator value '" + estimator +
          "'. Supported values are IS, NIS, RIS.");
    }
  }
  estimators = normalizedEstimators;

  if (program.is_used("-q")) {
    quiet = program.get<bool>("-q");
  } else {
    inipp::get_value(ini.sections[SECTION_GENERAL], "Quiet", temp);
    quiet = stringToBool(temp);
  }

  if (program.is_used("--verbose")) {
    verbose = program.get<bool>("--verbose");
  } else {
    inipp::get_value(ini.sections[SECTION_GENERAL], "Verbose", temp);
    verbose = stringToBool(temp);
  }

  if (program.is_used("-qk")) {
    quickSimulation = program.get<bool>("-qk");
  } else {
    inipp::get_value(ini.sections[SECTION_GENERAL], "QuickSimulation", temp);
    quickSimulation = stringToBool(temp);
  }

  if (program.is_used("-p")) {
    parallel = program.get<bool>("-p");
  } else {
    inipp::get_value(ini.sections[SECTION_GENERAL], "Parallel", temp);
    parallel = stringToBool(temp);
  }

  if (program.is_used("--clear-cache")) {
    RESET_CACHE = program.get<bool>("--clear-cache");
  } else {
    temp = "false";
    if (!inipp::get_value(ini.sections[SECTION_GENERAL], "ClearCache", temp)) {
      inipp::get_value(ini.sections[SECTION_GENERAL], "ResetCache", temp);
    }
    RESET_CACHE = stringToBool(temp);
  }

  CLEAR_DATA_TARGETS.clear();
  std::vector<std::string> clearDataTokens;
  if (program.is_used("--clear-data")) {
    clearDataTokens = program.get<std::vector<std::string>>("--clear-data");
  } else {
    temp.clear();
    if (inipp::get_value(ini.sections[SECTION_GENERAL], "ClearData", temp)) {
      clearDataTokens = SplitStringEveryDelimiter(temp, ',');
    }
  }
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
              << "decompositionApproximationTolerance: "
              << decompositionApproximationTolerance << "\n"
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
