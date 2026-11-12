////////////////////////////////////////////////////////////
/// @file Collation.cpp
/// @brief Statistical analysis and data processing implementation for FaultSim results.
///
/// This file implements collation functions for statistical analysis and data processing of
/// configured circuit-simulation results.
/// The functions perform importance sampling estimation, confidence interval computation,
/// Hill function fitting, and data aggregation across multiple circuit configurations,
/// providing processed results for visualization and further analysis.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Collation.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/FidelityFitting.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Utility/DataIO.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "FaultCountData.hpp"

////////////////////////////////////////////////////////////
/// @brief Number of Hill-curve parameters A, B, C and D; also the fewest points a Hill fit accepts.
////////////////////////////////////////////////////////////
static constexpr std::size_t HILL_PARAMETER_COUNT = 4;

////////////////////////////////////////////////////////////
/// @brief Lower bound on the Hill-curve parameters B, C and D, which must stay positive.
////////////////////////////////////////////////////////////
static constexpr double HILL_POSITIVE_PARAMETER_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Starting values of the Hill-curve parameters A, B, C and D.
////////////////////////////////////////////////////////////
static constexpr std::array<double, HILL_PARAMETER_COUNT> HILL_INITIAL_PARAMETERS = {0.5, 1.0, 1.0, 1.0};

////////////////////////////////////////////////////////////
/// @brief Lower bounds of the Hill-curve parameters: A is nonnegative and B, C and D are positive.
////////////////////////////////////////////////////////////
static constexpr std::array<double, HILL_PARAMETER_COUNT> HILL_LOWER_BOUNDS = {
    0.0,
    HILL_POSITIVE_PARAMETER_FLOOR,
    HILL_POSITIVE_PARAMETER_FLOOR,
    HILL_POSITIVE_PARAMETER_FLOOR};

////////////////////////////////////////////////////////////
/// @brief Upper bounds of the Hill-curve parameters: A is at most one and B, C and D are unbounded.
////////////////////////////////////////////////////////////
static constexpr std::array<double, HILL_PARAMETER_COUNT> HILL_UPPER_BOUNDS = {
    1.0,
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity()};

////////////////////////////////////////////////////////////
/// @brief Step the ALGLIB numerical analysis library uses for the numerical derivatives of the Hill fit.
////////////////////////////////////////////////////////////
static constexpr double HILL_FIT_DIFFERENTIATION_STEP = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Parameter-step size below which the ALGLIB Hill fit stops.
////////////////////////////////////////////////////////////
static constexpr double HILL_FIT_STEP_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Smallest logical infidelity taken before the logarithm when projecting draws to a monotone curve.
////////////////////////////////////////////////////////////
static constexpr double MONOTONE_PROJECTION_INFIDELITY_FLOOR = 1e-300;

std::optional<decltype(CompletedCollation::inputMetadata)> SnapshotCollationInputs(
    const std::filesystem::path& directory) {
  try {
    if (!std::filesystem::is_directory(directory)) {
      return std::nullopt;
    }
    decltype(CompletedCollation::inputMetadata) metadata;
    metadata[directory] = {std::filesystem::last_write_time(directory), 0};
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
      if (entry.is_symlink() && entry.is_directory()) {
        return std::nullopt;
      }
      const auto size = (entry.is_regular_file() ? entry.file_size() : 0);
      metadata[entry.path()] = {entry.last_write_time(), size};
    }
    return metadata;
  } catch (const std::filesystem::filesystem_error&) {
    return std::nullopt;
  }
}

std::vector<double> DiscoverDirectNoiseParametersAtPath(
    const std::filesystem::path& experimentDir,
    double lowerBound,
    double upperBound) {
  std::map<std::int64_t, double> valuesByLane;
  if (!std::filesystem::exists(experimentDir)) {
    return {};
  }
  for (const auto& entry : std::filesystem::directory_iterator(experimentDir)) {
    if (!entry.is_directory()) {
      continue;
    }
    double noiseParameter = 0.0;
    try {
      noiseParameter =
          ParseFloatingPoint(entry.path().filename().string(), "Collation direct noise-parameter directory");
    } catch (...) {
      continue;
    }
    if (noiseParameter < lowerBound || noiseParameter > upperBound) {
      continue;
    }
    const auto dataFile = entry.path() / TrialStorageFile("DensityMatrix", 0, "data.bin.zst");
    if (std::filesystem::exists(dataFile) && std::filesystem::file_size(dataFile) > 0) {
      valuesByLane[QuantizeDouble(noiseParameter)] = noiseParameter;
    }
  }
  std::vector<double> values;
  values.reserve(valuesByLane.size());
  for (const auto& [lane, value] : valuesByLane) {
    (void)lane;
    values.push_back(value);
  }
  return values;
}

std::string BuildCollationSettings(
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& simulatorIdentifier,
    const double confidenceLevel,
    const bool quickSimulation,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const bool useRejectionSampling,
    const double minimumRejectionAcceptance,
    const bool interpolateFaultCounts,
    const bool useFaultCountRange,
    const std::size_t minFaultCount,
    const std::size_t maxFaultCount,
    const double convergenceThreshold) {
  const bool effectiveUseRejectionSampling =
      ((simulatorIdentifier != "StabilizerState") ? false : useRejectionSampling);
  const auto [minimumPhysicalMetric, maximumPhysicalMetric, resolution] = noiseRange;
  std::ostringstream settings;
  settings << std::setprecision(std::numeric_limits<double>::max_digits10) << std::quoted(DATA_PATH.string()) << ' '
           << std::quoted(RESOURCES_PATH.string()) << ' ' << minimumPhysicalMetric << ' ' << maximumPhysicalMetric
           << ' ' << resolution << ' ' << confidenceLevel << ' ' << quickSimulation << ' '
           << std::quoted(curveFittingMode) << ' ' << effectiveUseRejectionSampling << ' '
           << minimumRejectionAcceptance << ' ' << interpolateFaultCounts << ' ' << useFaultCountRange << ' '
           << minFaultCount << ' ' << maxFaultCount << ' ' << convergenceThreshold;
  for (const auto& estimator : estimators) {
    settings << ' ' << std::quoted(estimator);
  }
  return settings.str();
}

bool CollationSettingsMatch(const std::filesystem::path& folder, const std::string& settings) {
  std::ifstream settingsIn(folder / COLLATION_SETTINGS_FILE);
  if (!settingsIn) {
    return false;
  }
  const std::string storedSettings((std::istreambuf_iterator<char>(settingsIn)), std::istreambuf_iterator<char>());
  return (storedSettings == settings);
}

void WriteCollationSettings(const std::filesystem::path& folder, const std::string& settings) {
  WriteFileAtomically(folder / COLLATION_SETTINGS_FILE, [&](std::ostream& settingsOut) { settingsOut << settings; });
}

void Collation(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    const double& confidenceLevel,
    const bool quickSimulation,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::size_t batchSize,
    const bool useRejectionSampling,
    const double minimumRejectionAcceptance,
    const bool interpolateFaultCounts,
    const bool useFaultCountRange,
    const std::size_t minFaultCount,
    const std::size_t maxFaultCount,
    const bool forceCollation,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance,
    const double convergenceThreshold,
    CompletedCollations* completedCollations) {
  if (confidenceLevel <= 0.0 || confidenceLevel >= MAXIMUM_CONFIDENCE_LEVEL_PERCENT) {
    throw std::invalid_argument("Collation: confidenceLevel must be in (0, 100).");
  }
  const auto componentCircuitConfigs = Circuit::GetComponentCircuitConfigurations(circuitConfig);
  const bool isCompositeCircuit = (componentCircuitConfigs.size() > 1);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  const auto AggregateFolder = [&](const std::string& circuit) {
    return RESULTS_PATH / "CollatedData" /
        Experiment::GetExperimentPath(
               circuit,
               encodingScheme,
               noiseScheme,
               physicalMetric,
               simulatorIdentifier,
               decoderName,
               noisePlacement,
               decompositionApproximationTolerance);
  };
  std::vector<std::filesystem::path> aggregateFolders;
  for (const auto& componentCircuitConfig : componentCircuitConfigs) {
    const auto componentEncodings =
        Encoding::GetComponentEncodingSchemes(encodingScheme, componentCircuitConfig, noiseRange);
    if (componentEncodings.size() != 1 ||
        componentEncodings.front() != Encoding::ConstructEncodingIdentifier(encodingScheme)) {
      aggregateFolders.push_back(AggregateFolder(componentCircuitConfig));
    }
  }
  if (isCompositeCircuit) {
    aggregateFolders.push_back(AggregateFolder(circuitConfig));
  }
  for (const auto& folder : aggregateFolders) {
    std::filesystem::remove(folder / COLLATION_SETTINGS_FILE);
  }

  std::map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>
      componentCircuitCollatedResultsByEstimator;
  std::map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>
      componentCircuitFitResultsByEstimator;
  for (const auto& componentCircuitConfig : componentCircuitConfigs) {
    const auto componentEncodings =
        Encoding::GetComponentEncodingSchemes(encodingScheme, componentCircuitConfig, noiseRange);
    const bool aggregateEncoding =
        (componentEncodings.size() != 1 ||
         componentEncodings.front() != Encoding::ConstructEncodingIdentifier(encodingScheme));
    std::map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>
        componentEncodingCollatedResultsByEstimator;
    std::map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>
        componentEncodingFitResultsByEstimator;
    for (const auto& componentEncoding : componentEncodings) {
      if (!Quiet()) {
        std::cout << "Collating Data with Simulation Parameters:\n"
                  << "\tSimulator: " << simulatorIdentifier << "\n"
                  << "\tCircuit: " << componentCircuitConfig << "\n"
                  << "\tEncoding: " << componentEncoding << "\n"
                  << "\tNoise: " << noiseScheme << "\n"
                  << "\tNoise Placement: " << NoisePlacementToString(noisePlacement) << "\n"
                  << "\tPhysical Metric: " << physicalMetric << "\n"
                  << "\tDecoder: " << decoderName << "\n";
      }

      auto collatedDataByEstimator = GetCollatedDataByEstimator(
          componentCircuitConfig,
          componentEncoding,
          noiseScheme,
          noiseRange,
          physicalMetric,
          simulatorIdentifier,
          decoderName,
          confidenceLevel,
          quickSimulation,
          curveFittingMode,
          estimators,
          batchSize,
          useRejectionSampling,
          minimumRejectionAcceptance,
          interpolateFaultCounts,
          useFaultCountRange,
          minFaultCount,
          maxFaultCount,
          forceCollation,
          noisePlacement,
          decompositionApproximationTolerance,
          convergenceThreshold,
          completedCollations);
      for (auto& [estimator, series] : collatedDataByEstimator) {
        componentEncodingCollatedResultsByEstimator[estimator][componentEncoding] = std::move(series.first);
        componentEncodingFitResultsByEstimator[estimator][componentEncoding] = std::move(series.second);
      }

      if (!Quiet()) {
        std::cout << "\n";
      }
    }

    if (aggregateEncoding) {
      if (!Quiet()) {
        std::cout << "Aggregating Component Encoding Data with Simulation Parameters:\n"
                  << "\tSimulator: " << simulatorIdentifier << "\n"
                  << "\tCircuit: " << componentCircuitConfig << "\n"
                  << "\tEncoding: " << encodingScheme << "\n"
                  << "\tNoise: " << noiseScheme << "\n"
                  << "\tPhysical Metric: " << physicalMetric << "\n"
                  << "\tDecoder: " << decoderName << "\n ";
      }

      std::filesystem::path collatedDataDir = AggregateFolder(componentCircuitConfig);
      if (ShouldInvalidateDataCache("Collation", "")) {
        ClearCachePath(collatedDataDir);
      }
      std::filesystem::create_directories(collatedDataDir);
      for (auto& [estimator, componentEncodingFitResults] : componentEncodingFitResultsByEstimator) {
        auto encodingCollatedResults = Encoding::AggregateData(
            encodingScheme,
            componentCircuitConfig,
            componentEncodingCollatedResultsByEstimator.at(estimator),
            SERIES_UNCERTAINTY_COLUMNS,
            confidenceLevel);
        auto encodingFitResults = Encoding::AggregateData(
            encodingScheme,
            componentCircuitConfig,
            componentEncodingFitResults,
            SERIES_UNCERTAINTY_COLUMNS,
            confidenceLevel);
        const std::string prefix = (estimator.empty() ? "" : estimator + "_");
        WriteData(collatedDataDir / (prefix + "Collated_Data.txt"), encodingCollatedResults);
        WriteData(collatedDataDir / (prefix + "Fit_Data.txt"), encodingFitResults);
        if (!estimator.empty() && estimators.size() == 1) {
          WriteData(collatedDataDir / "Collated_Data.txt", encodingCollatedResults);
          WriteData(collatedDataDir / "Fit_Data.txt", encodingFitResults);
        }
        componentCircuitCollatedResultsByEstimator[estimator][componentCircuitConfig] =
            std::move(encodingCollatedResults);
        componentCircuitFitResultsByEstimator[estimator][componentCircuitConfig] = std::move(encodingFitResults);
      }

      if (simulatorIdentifier == "StabilizerState" && estimators.size() > 1) {
        std::filesystem::remove(collatedDataDir / "Collated_Data.txt");
        std::filesystem::remove(collatedDataDir / "Fit_Data.txt");
      }

      if (!Quiet()) {
        std::cout << "\n";
      }
    } else {
      for (auto& [estimator, componentEncodingFitResults] : componentEncodingFitResultsByEstimator) {
        componentCircuitCollatedResultsByEstimator[estimator][componentCircuitConfig] =
            std::move(componentEncodingCollatedResultsByEstimator.at(estimator).begin()->second);
        componentCircuitFitResultsByEstimator[estimator][componentCircuitConfig] =
            std::move(componentEncodingFitResults.begin()->second);
      }
    }
  }

  if (isCompositeCircuit) {
    if (!Quiet()) {
      std::cout << "Aggregating Component Circuit Data with Simulation Parameters:\n"
                << "\tSimulator: " << simulatorIdentifier << "\n"
                << "\tCircuit: " << circuitConfig << "\n"
                << "\tEncoding: " << encodingScheme << "\n"
                << "\tNoise: " << noiseScheme << "\n"
                << "\tPhysical Metric: " << physicalMetric << "\n"
                << "\tDecoder: " << decoderName << "\n";
    }

    std::filesystem::path collatedDataDir = AggregateFolder(circuitConfig);
    if (ShouldInvalidateDataCache("Collation", "")) {
      ClearCachePath(collatedDataDir);
    }
    std::filesystem::create_directories(collatedDataDir);
    std::optional<bool> componentsSimulatedJointly;
    for (const auto& [estimator, componentCircuitFitResults] : componentCircuitFitResultsByEstimator) {
      ComponentCovariances covariance;
      nlohmann::json uncertainty = {
          {"fallback", "Cauchy-Schwarz variance bound from component uncertainties"},
          {"fit", "component uncertainty bound; cross-component fit covariance unavailable"},
          {"worstState", "conditional on selected state"}};
      if (simulatorIdentifier != "StabilizerState" && ParseParameterizedIdentifier(circuitConfig).first == "Memory") {
        const auto& components = componentCircuitCollatedResultsByEstimator.at(estimator);
        for (double parameter : components.begin()->second.at(0)) {
          std::map<std::string, std::filesystem::path> directories;
          std::map<std::string, double> means;
          for (const auto& [context, values] : components) {
            const auto point = std::find(values[0].begin(), values[0].end(), parameter);
            if (point == values[0].end()) {
              break;
            }
            means[context] = values[1][std::distance(values[0].begin(), point)];
            directories[context] = DATA_PATH /
                Experiment::GetExperimentPath(
                                       context,
                                       encodingScheme,
                                       noiseScheme,
                                       physicalMetric,
                                       simulatorIdentifier,
                                       decoderName,
                                       noisePlacement,
                                       decompositionApproximationTolerance) /
                ToScientificString(parameter);
          }
          if (means.size() == components.size()) {
            if (auto joint = ReadSharedComponentCovariance(directories, means, simulatorIdentifier)) {
              covariance[parameter] = std::move(*joint);
              uncertainty["pairedParameters"].push_back(parameter);
            }
          }
        }
      }
      ComponentDraws draws;
      if (simulatorIdentifier == "StabilizerState" && !estimator.empty()) {
        const auto& components = componentCircuitCollatedResultsByEstimator.at(estimator);
        for (double parameter : components.begin()->second.at(0)) {
          std::map<std::string, std::vector<double>> parameterDraws;
          for (const auto& [context, values] : components) {
            (void)values;
            std::ifstream pointIn(
                RESULTS_PATH / "CollatedData" /
                Experiment::GetExperimentPath(
                    context,
                    encodingScheme,
                    noiseScheme,
                    physicalMetric,
                    simulatorIdentifier,
                    decoderName,
                    noisePlacement,
                    decompositionApproximationTolerance) /
                ToScientificString(parameter) / (estimator + "_Point.txt"));
            std::string line;
            std::getline(pointIn, line);
            std::getline(pointIn, line);
            std::vector<double> infidelities;
            if (std::getline(pointIn, line)) {
              std::istringstream values(line);
              for (double fidelity; values >> fidelity;) {
                infidelities.push_back(1.0 - fidelity);
              }
            }
            parameterDraws[context] = std::move(infidelities);
          }
          if (std::any_of(parameterDraws.begin(), parameterDraws.end(), [](const auto& entry) {
                return entry.second.size() >= 2;
              })) {
            draws[parameter] = std::move(parameterDraws);
            uncertainty["drawParameters"].push_back(parameter);
          }
        }
      }
      if (!draws.empty()) {
        if (!componentsSimulatedJointly.has_value()) {
          Noise noise(noiseScheme, noiseRange, physicalMetric, noisePlacement, decompositionApproximationTolerance);
          componentsSimulatedJointly =
              (Circuit::ResolveCompositeCircuitConfigurations(circuitConfig, noise).size() == 1);
        }
        uncertainty["draws"] =
            (*componentsSimulatedJointly
                 ? "jointly simulated components share sampled faults; component draws paired by rank"
                 : "separately simulated components are independent; component draws paired in stored order");
      }
      auto circuitCollatedResults = Circuit::AggregateData(
          circuitConfig,
          componentCircuitCollatedResultsByEstimator.at(estimator),
          SERIES_UNCERTAINTY_COLUMNS,
          confidenceLevel,
          &covariance,
          &draws,
          componentsSimulatedJointly.value_or(false));
      auto circuitFitResults = Circuit::AggregateData(
          circuitConfig, componentCircuitFitResults, SERIES_UNCERTAINTY_COLUMNS, confidenceLevel);
      const std::string prefix = (estimator.empty() ? "" : estimator + "_");
      std::ofstream(collatedDataDir / (prefix + "Component_Uncertainty.json")) << uncertainty.dump(2) << '\n';
      WriteData(collatedDataDir / (prefix + "Collated_Data.txt"), circuitCollatedResults);
      WriteData(collatedDataDir / (prefix + "Fit_Data.txt"), circuitFitResults);
      if (!estimator.empty() && estimators.size() == 1) {
        WriteData(collatedDataDir / "Collated_Data.txt", circuitCollatedResults);
        WriteData(collatedDataDir / "Fit_Data.txt", circuitFitResults);
      }
    }
    if (simulatorIdentifier == "StabilizerState" && estimators.size() > 1) {
      std::filesystem::remove(collatedDataDir / "Collated_Data.txt");
      std::filesystem::remove(collatedDataDir / "Fit_Data.txt");
    }

    if (!Quiet()) {
      std::cout << "\n";
    }
  }
  // Persist requested encoding/circuit combinations once, using the same statistical
  // aggregation as the fault-count views. Concrete products were written above.
  if (simulatorIdentifier == "StabilizerState") {
    const auto pathFor =
        [&](const std::string& circuit, const std::string& encoding, double parameter, const std::string& estimator) {
          return RESULTS_PATH / "CollatedData" /
              Experiment::GetExperimentPath(
                     circuit,
                     encoding,
                     noiseScheme,
                     physicalMetric,
                     simulatorIdentifier,
                     decoderName,
                     noisePlacement,
                     decompositionApproximationTolerance) /
              ToScientificString(parameter) / (estimator + "_FaultCount.bin");
        };
    for (double parameter : GenerateRange(std::get<0>(noiseRange), std::get<1>(noiseRange), std::get<2>(noiseRange))) {
      const bool collated =
          std::any_of(componentCircuitConfigs.begin(), componentCircuitConfigs.end(), [&](const auto& component) {
            const auto encodings =
                Encoding::GetComponentEncodingSchemes(encodingScheme, component, {parameter, parameter, 1});
            return std::any_of(encodings.begin(), encodings.end(), [&](const auto& encoding) {
              return std::any_of(estimators.begin(), estimators.end(), [&](const auto& estimator) {
                return std::filesystem::exists(pathFor(component, encoding, parameter, estimator).parent_path());
              });
            });
          });
      if (!collated) {
        continue;
      }
      std::unordered_map<std::string, std::unordered_map<std::string, CollatedSeries>> exact;
      std::unordered_map<std::string, std::unordered_map<std::string, CollatedSeries>> fit;
      std::map<std::string, std::vector<FaultCountData>> products;
      for (const auto& component : componentCircuitConfigs) {
        const auto encodings =
            Encoding::GetComponentEncodingSchemes(encodingScheme, component, {parameter, parameter, 1});
        for (const auto& estimator : estimators) {
          std::vector<FaultCountData> leaves;
          std::unordered_map<std::string, CollatedSeries> componentExact;
          std::unordered_map<std::string, CollatedSeries> componentFit;
          for (const auto& encoding : encodings) {
            auto data = ReadFaultCountData(pathFor(component, encoding, parameter, estimator), confidenceLevel);
            componentExact[encoding] = data.exact;
            componentFit[encoding] = data.fit;
            leaves.push_back(std::move(data));
          }
          const auto destination = pathFor(component, encodingScheme, parameter, estimator);
          if (leaves.empty() || (leaves.size() > 1 && !CanAggregateFaultCountAcrossComponents(leaves))) {
            std::filesystem::remove(destination);
            continue;
          }
          auto data = leaves.front();
          if (leaves.size() > 1) {
            data.exact = UniformAverageKeyedDataVectors(componentExact, SERIES_UNCERTAINTY_COLUMNS, confidenceLevel);
            data.fit = UniformAverageKeyedDataVectors(componentFit, SERIES_UNCERTAINTY_COLUMNS, confidenceLevel);
            data.acceptanceObservations = CollatedSeries(FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS);
          }
          exact[estimator][component] = data.exact;
          fit[estimator][component] = data.fit;
          products[estimator].push_back(data);
          if (encodings.size() != 1 || Encoding::ConstructEncodingIdentifier(encodingScheme) != encodings.front()) {
            WriteFaultCountData(destination, data);
          }
        }
      }
      if (!isCompositeCircuit) {
        continue;
      }
      const auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
      const bool linearAverage = (circuitType == "Random" || (circuitType == "Memory" && circuitArgs == "AVG"));
      for (const auto& estimator : estimators) {
        const auto destination = pathFor(circuitConfig, encodingScheme, parameter, estimator);
        const auto& constituents = products[estimator];
        if (!linearAverage || constituents.size() != componentCircuitConfigs.size() ||
            !CanAggregateFaultCountAcrossComponents(constituents)) {
          std::filesystem::remove(destination);
          continue;
        }
        AggregateCompositeFaultCountMaps(circuitConfig, {estimator}, confidenceLevel, exact, fit);
        auto data = constituents.front();
        data.exact = exact.at(estimator).at(circuitConfig);
        data.fit = fit.at(estimator).at(circuitConfig);
        data.acceptanceObservations = CollatedSeries(FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS);
        WriteFaultCountData(destination, data);
      }
    }
  }
  const auto settings = BuildCollationSettings(
      noiseRange,
      simulatorIdentifier,
      confidenceLevel,
      quickSimulation,
      curveFittingMode,
      estimators,
      useRejectionSampling,
      minimumRejectionAcceptance,
      interpolateFaultCounts,
      useFaultCountRange,
      minFaultCount,
      maxFaultCount,
      convergenceThreshold);
  for (const auto& folder : aggregateFolders) {
    WriteCollationSettings(folder, settings);
  }
}

CollatedEstimatorData GetCollatedDataByEstimator(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    const double confidenceLevel,
    const bool quickSimulation,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::size_t batchSize,
    const bool useRejectionSampling,
    const double minimumRejectionAcceptance,
    const bool interpolateFaultCounts,
    const bool useFaultCountRange,
    const std::size_t minFaultCount,
    const std::size_t maxFaultCount,
    const bool forceCollation,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance,
    const double convergenceThreshold,
    CompletedCollations* completedCollations) {
  if (confidenceLevel <= 0.0 || confidenceLevel >= MAXIMUM_CONFIDENCE_LEVEL_PERCENT) {
    throw std::invalid_argument("GetCollatedDataByEstimator: confidenceLevel must be in (0, 100).");
  }
  const bool directSimulation = (simulatorIdentifier != "StabilizerState");
  const bool effectiveUseRejectionSampling = (directSimulation ? false : useRejectionSampling);
  const std::filesystem::path collatedDataDir = RESULTS_PATH / "CollatedData" /
      Experiment::GetExperimentPath(circuitConfig,
                                    encodingScheme,
                                    noiseScheme,
                                    physicalMetric,
                                    simulatorIdentifier,
                                    decoderName,
                                    noisePlacement,
                                    decompositionApproximationTolerance);
  bool requiredOutputsExist = false;
  if (directSimulation) {
    requiredOutputsExist =
        (std::filesystem::exists(collatedDataDir / "Collated_Data.txt") &&
         std::filesystem::exists(collatedDataDir / "Fit_Data.txt"));
  } else {
    requiredOutputsExist = (!estimators.empty());
    for (const auto& estimator : estimators) {
      requiredOutputsExist =
          (requiredOutputsExist && std::filesystem::exists(collatedDataDir / (estimator + "_Collated_Data.txt")) &&
           std::filesystem::exists(collatedDataDir / (estimator + "_Fit_Data.txt")));
    }
    for (double parameter : GenerateRange(std::get<0>(noiseRange), std::get<1>(noiseRange), std::get<2>(noiseRange))) {
      if (!std::filesystem::exists(collatedDataDir / ToScientificString(parameter))) {
        continue;
      }
      for (const auto& estimator : estimators) {
        requiredOutputsExist =
            (requiredOutputsExist &&
             FaultCountDataMatches(
                 collatedDataDir / ToScientificString(parameter) / (estimator + "_FaultCount.bin"), confidenceLevel));
      }
    }
    if (estimators.size() == 1) {
      requiredOutputsExist =
          (requiredOutputsExist && std::filesystem::exists(collatedDataDir / "Collated_Data.txt") &&
           std::filesystem::exists(collatedDataDir / "Fit_Data.txt"));
    } else if (estimators.size() > 1) {
      std::filesystem::remove(collatedDataDir / "Collated_Data.txt");
      std::filesystem::remove(collatedDataDir / "Fit_Data.txt");
    }
  }

  std::vector<std::string> outputPrefixes;
  if (directSimulation) {
    outputPrefixes.emplace_back();
  } else {
    for (const auto& estimator : estimators) {
      outputPrefixes.push_back(estimator + "_");
    }
  }

  ////////////////////////////////////////////////////////////
  /// @brief Reads every required estimator series without constructing simulation state.
  ///
  /// Throws std::runtime_error when a series cannot be read or does not have the five equal-length columns of a
  /// collated series.
  ////////////////////////////////////////////////////////////
  const auto ReadOutputs = [&]() {
    CollatedEstimatorData dataByEstimator;
    for (const auto& prefix : outputPrefixes) {
      auto& series = dataByEstimator[directSimulation ? "" : prefix.substr(0, prefix.size() - 1)];
      series = {
          ReadData(collatedDataDir / (prefix + "Collated_Data.txt")),
          ReadData(collatedDataDir / (prefix + "Fit_Data.txt"))};
      for (const auto* columns : {&series.first, &series.second}) {
        if (columns->size() != COLLATED_SERIES_COLUMNS || columns->front().empty() ||
            std::any_of(columns->begin(), columns->end(), [&](const auto& column) {
              return column.size() != columns->front().size();
            })) {
          throw std::runtime_error("Damaged collated series in " + collatedDataDir.string());
        }
      }
    }
    return dataByEstimator;
  };
  std::optional<CollatedEstimatorData> storedOutputs;
  if (requiredOutputsExist) {
    try {
      storedOutputs = ReadOutputs();
    } catch (const std::runtime_error&) {
      for (const auto& prefix : outputPrefixes) {
        std::filesystem::remove(collatedDataDir / (prefix + "Collated_Data.txt"));
        std::filesystem::remove(collatedDataDir / (prefix + "Fit_Data.txt"));
      }
      std::filesystem::remove(collatedDataDir / "Collated_Data.txt");
      std::filesystem::remove(collatedDataDir / "Fit_Data.txt");
      requiredOutputsExist = false;
    }
  }

  const auto settings = BuildCollationSettings(
      noiseRange,
      simulatorIdentifier,
      confidenceLevel,
      quickSimulation,
      curveFittingMode,
      estimators,
      useRejectionSampling,
      minimumRejectionAcceptance,
      interpolateFaultCounts,
      useFaultCountRange,
      minFaultCount,
      maxFaultCount,
      convergenceThreshold);
  const auto inputDirectory = DATA_PATH / collatedDataDir.lexically_relative(RESULTS_PATH / "CollatedData");
  const auto inputMetadata =
      ((directSimulation && completedCollations != nullptr) ? SnapshotCollationInputs(inputDirectory) : std::nullopt);
  const bool completedThisRun =
      (directSimulation && completedCollations != nullptr && completedCollations->contains(collatedDataDir));
  if (completedThisRun) {
    const auto& completed = completedCollations->at(collatedDataDir);
    const bool matchingInputs =
        (inputMetadata.has_value() && completed.settings == settings && completed.inputMetadata == *inputMetadata);
    if (matchingInputs && storedOutputs.has_value()) {
      return std::move(*storedOutputs);
    }
    completedCollations->erase(collatedDataDir);
  }

  const bool settingsCurrent =
      (!completedThisRun && !ShouldInvalidateDataCache("Collation", "") && !forceCollation && requiredOutputsExist &&
       CollationSettingsMatch(collatedDataDir, settings));
  if (!settingsCurrent) {
    std::filesystem::remove(collatedDataDir / COLLATION_SETTINGS_FILE);
  }
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      physicalMetric,
      encodingScheme,
      {decoderName},
      simulatorIdentifier,
      quickSimulation,
      effectiveUseRejectionSampling,
      minimumRejectionAcceptance,
      interpolateFaultCounts,
      useFaultCountRange,
      minFaultCount,
      maxFaultCount,
      confidenceLevel,
      noisePlacement,
      decompositionApproximationTolerance);
  const bool collationUpToDate =
      (settingsCurrent && storedOutputs.has_value() &&
       experiment.CollationUpToDate(circuitConfig, encodingScheme, noiseScheme, decoderName));

  if (!collationUpToDate) {
    std::filesystem::remove(collatedDataDir / COLLATION_SETTINGS_FILE);
    CollateData(
        experiment,
        circuitConfig,
        encodingScheme,
        noiseRange,
        decoderName,
        confidenceLevel,
        curveFittingMode,
        estimators,
        batchSize,
        convergenceThreshold,
        forceCollation);
    WriteCollationSettings(collatedDataDir, settings);
    storedOutputs = ReadOutputs();
  }

  auto dataByEstimator = std::move(*storedOutputs);
  if (directSimulation && completedCollations != nullptr && inputMetadata.has_value() &&
      inputMetadata == SnapshotCollationInputs(inputDirectory)) {
    completedCollations->insert_or_assign(collatedDataDir, CompletedCollation{settings, *inputMetadata});
  }
  return dataByEstimator;
}

std::tuple<double, double, double, double> ComputeDirectEstimator(
    const ExperimentStats& stats,
    const double confidenceLevel) {
  const double totalNumTrials = stats.totalNumTrials;
  if (!(totalNumTrials > 0.0)) {
    return {0.0, 0.0, 0.0, 0.0};
  }

  const double totalExpectationSum = stats.totalExpectationSum;
  const double totalExpectationSqrSum = stats.totalSqrWeightSqrExpectSum;
  const auto unweightedFidelity = ComputeUnweightedFidelity(stats);
  if (!unweightedFidelity.has_value()) {
    throw std::runtime_error(
        "ComputeDirectEstimator: unweighted accepted-trial statistics are unavailable or invalid.");
  }
  const double meanExpectation = *unweightedFidelity;

  double estimatorVariance = 0.0;
  if (totalNumTrials > 1.0) {
    const double sampleVarianceNumerator =
        totalExpectationSqrSum - (totalExpectationSum * totalExpectationSum / totalNumTrials);
    const double sampleVariance = std::max(0.0, sampleVarianceNumerator / (totalNumTrials - 1.0));
    estimatorVariance = sampleVariance / totalNumTrials;
  }

  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const double halfCI = zScore * std::sqrt(estimatorVariance);
  const double lowerCI = std::clamp(meanExpectation - halfCI, 0.0, 1.0);
  const double upperCI = std::clamp(meanExpectation + halfCI, 0.0, 1.0);
  return {meanExpectation, estimatorVariance, lowerCI, upperCI};
}

bool IsSignedWeightSumResolved(const ExperimentStats& stats, double confidenceLevel) {
  const double acceptedTrials = stats.totalNumTrials;
  const double weightSum = stats.totalWeightSum;
  if (!(acceptedTrials > 0.0) || weightSum == 0.0) {
    return false;
  }
  const double boundedSumVariance = std::max(0.0, acceptedTrials - (weightSum * weightSum / acceptedTrials));
  return (std::abs(weightSum) > NormalDistributionQuantile(confidenceLevel) * std::sqrt(boundedSumVariance));
}

std::function<double(std::size_t)> BuildSignedAcceptancePredictor(
    const std::function<double(std::size_t)>& acceptancePredictor,
    const std::map<std::size_t, ExperimentStats>& faultData,
    const std::function<double(std::size_t)>& weightDenormalization,
    double confidenceLevel) {
  std::map<std::size_t, double> acceptedWeightMeans;
  for (const auto& [faultCount, stats] : faultData) {
    if (IsSignedWeightSumResolved(stats, confidenceLevel)) {
      acceptedWeightMeans.emplace(
          faultCount, weightDenormalization(faultCount) * stats.totalWeightSum / stats.totalNumTrials);
    }
  }
  return [acceptancePredictor, acceptedWeightMeans](const std::size_t faultCount) {
    const auto nextStratum = acceptedWeightMeans.upper_bound(faultCount);
    const double acceptedWeightMean =
        ((nextStratum == acceptedWeightMeans.begin()) ? 1.0 : std::prev(nextStratum)->second);
    return acceptancePredictor(faultCount) * acceptedWeightMean;
  };
}

std::set<std::int64_t> ProjectLogicalDrawsMonotone(
    std::map<std::int64_t, EstimatorStats>& stats,
    std::map<std::int64_t, std::vector<double>>& draws,
    double confidenceLevel) {
  std::size_t drawCount = 0;
  for (const auto& [key, values] : draws) {
    if (stats.contains(key)) {
      drawCount = std::max(drawCount, values.size());
    }
  }
  std::set<std::int64_t> changed;
  if (drawCount < 2) {
    return changed;
  }
  std::vector<std::int64_t> keys;
  std::vector<std::vector<double>> fidelities;
  for (const auto& [key, point] : stats) {
    const auto found = draws.find(key);
    const bool sampled = (found != draws.end() && found->second.size() == drawCount);
    keys.push_back(key);
    fidelities.push_back(sampled ? found->second : std::vector<double>(drawCount, point.mean));
  }
  std::vector<std::vector<double>> projected = fidelities;
  for (std::size_t draw = 0; draw < drawCount; ++draw) {
    std::vector<double> value;
    std::vector<std::size_t> count;
    for (const auto& lane : fidelities) {
      value.push_back(std::log(std::max(1.0 - lane[draw], MONOTONE_PROJECTION_INFIDELITY_FLOOR)));
      count.push_back(1);
      while (value.size() > 1 && value[value.size() - 2] > value.back()) {
        const std::size_t merged = count[count.size() - 2] + count.back();
        const double pooled = (value[value.size() - 2] * count[count.size() - 2] + value.back() * count.back()) /
            static_cast<double>(merged);
        value.pop_back();
        count.pop_back();
        value.back() = pooled;
        count.back() = merged;
      }
    }
    std::size_t index = 0;
    for (std::size_t block = 0; block < value.size(); ++block) {
      for (std::size_t member = 0; member < count[block]; ++member) {
        if (count[block] > 1) {
          projected[index][draw] = std::clamp(1.0 - std::exp(value[block]), 0.0, 1.0);
        }
        ++index;
      }
    }
  }
  const double tailFraction = std::clamp((100.0 - confidenceLevel) / 200.0, 0.0, 0.5);
  for (std::size_t lane = 0; lane < keys.size(); ++lane) {
    std::vector<double> sorted = projected[lane];
    std::sort(sorted.begin(), sorted.end());
    const double median =
        ((drawCount % 2) ? sorted[drawCount / 2] : 0.5 * (sorted[drawCount / 2 - 1] + sorted[drawCount / 2]));
    const double average = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(drawCount);
    double squares = 0.0;
    for (const double fidelity : sorted) {
      squares += (fidelity - average) * (fidelity - average);
    }
    EstimatorStats summary = stats.at(keys[lane]);
    summary.mean = median;
    summary.variance = squares / static_cast<double>(drawCount - 1);
    summary.lowerCI = sorted[static_cast<std::size_t>(std::floor(tailFraction * (drawCount - 1)))];
    summary.upperCI = sorted[static_cast<std::size_t>(std::ceil((1.0 - tailFraction) * (drawCount - 1)))];
    auto& point = stats.at(keys[lane]);
    const auto found = draws.find(keys[lane]);
    if (point.mean != summary.mean || point.variance != summary.variance || point.lowerCI != summary.lowerCI ||
        point.upperCI != summary.upperCI || found == draws.end() || found->second != projected[lane]) {
      changed.insert(keys[lane]);
    }
    point = summary;
    draws[keys[lane]] = std::move(projected[lane]);
  }
  return changed;
}

void CollateData(
    Experiment& experiment,
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& decoderName,
    const double& confidenceLevel,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::size_t batchSize,
    const double convergenceThreshold,
    bool forceCollation) {
  const bool useIS = (std::find(estimators.begin(), estimators.end(), "IS") != estimators.end());
  const bool useNIS = (std::find(estimators.begin(), estimators.end(), "NIS") != estimators.end());
  const bool useRIS = (std::find(estimators.begin(), estimators.end(), "RIS") != estimators.end());
  if (!useIS && !useNIS && !useRIS) {
    throw std::invalid_argument("CollateData: at least one estimator must be selected (IS, NIS, and/or RIS).");
  }

  std::filesystem::path collatedDataDir = RESULTS_PATH / "CollatedData" /
      experiment.GetExperimentPaths().at(Decoding::ConstructDecoderIdentifier(decoderName));
  if (ShouldInvalidateDataCache("Collation", "")) {
    ClearCachePath(collatedDataDir);
  }
  std::filesystem::create_directories(collatedDataDir);

  const auto& [lowerBound, upperBound, resolution] = noiseRange;

  const auto WritePhysicalSeries = [&](const std::string& estimatorPrefix,
                                       const std::vector<double>& xValues,
                                       const std::vector<double>& yValues,
                                       const std::vector<double>& yVariances,
                                       const std::vector<double>& yLowerCIValues,
                                       const std::vector<double>& yUpperCIValues) {
    const std::string prefix = (estimatorPrefix.empty() ? "" : estimatorPrefix + "_");
    const std::vector<std::vector<double>> collatedSeries = {
        xValues, yValues, yVariances, yLowerCIValues, yUpperCIValues};
    WriteData(collatedDataDir / (prefix + "Collated_Data.txt"), collatedSeries);

    std::vector<std::vector<double>> fitSeries;
    if (curveFittingMode == "None" || xValues.size() < HILL_PARAMETER_COUNT) {
      fitSeries = collatedSeries;
    } else {
      if (curveFittingMode != "Hill") {
        throw std::invalid_argument(
            "CollateData: unsupported curve fitting mode '" + curveFittingMode +
            "'. Supported values are None and Hill.");
      }
      auto [predictorHill, paramCIs] = FitHill(xValues, yValues, yVariances);
      (void)(paramCIs);
      const std::vector<double> interpX = experiment.GetChannelInfidelityList();
      auto [fitMeanValues, fitVarianceValues, fitLowerCIValues, fitUpperCIValues] =
          ApplyPredictor(predictorHill, interpX, confidenceLevel);
      fitSeries = {interpX, fitMeanValues, fitVarianceValues, fitLowerCIValues, fitUpperCIValues};
    }
    WriteData(collatedDataDir / (prefix + "Fit_Data.txt"), fitSeries);
    return std::make_pair(collatedSeries, fitSeries);
  };

  const bool directSimulation = (experiment.GetSimulatorIdentifier() != "StabilizerState");
  if (directSimulation) {
    std::vector<double> xValues;
    std::vector<double> yValues;
    std::vector<double> yVariances;
    std::vector<double> yLowerCIValues;
    std::vector<double> yUpperCIValues;
    const auto availableChannelInfidelities = DiscoverDirectNoiseParametersAtPath(
        DATA_PATH / experiment.GetExperimentPaths().at(Decoding::ConstructDecoderIdentifier(decoderName)),
        lowerBound,
        upperBound);
    if (availableChannelInfidelities.empty()) {
      throw std::runtime_error(
          "CollateData: no direct simulation data files found in requested noise-parameter range.");
    }

    ProgressBar progressBar(availableChannelInfidelities.size());
    for (const auto& channelInfidelity : availableChannelInfidelities) {
      progressBar.StartTask(ToScientificString(channelInfidelity));
      const auto allResults =
          experiment.Import(channelInfidelity, {channelInfidelity}, {0}, decoderName, batchSize, false);
      const auto quantized = QuantizeDouble(channelInfidelity);
      const auto& stats = allResults.at(quantized).at(0);
      const auto [meanExpectation, varianceExpectation, lowerCI, upperCI] =
          ComputeDirectEstimator(stats, confidenceLevel);

      xValues.push_back(channelInfidelity);
      yValues.push_back(std::clamp(1.0 - meanExpectation, 0.0, 1.0));
      yVariances.push_back(std::max(0.0, varianceExpectation));
      yLowerCIValues.push_back(std::clamp(1.0 - upperCI, 0.0, 1.0));
      yUpperCIValues.push_back(std::clamp(1.0 - lowerCI, 0.0, 1.0));
      progressBar.EndTask("Collation");
    }
    WritePhysicalSeries("", xValues, yValues, yVariances, yLowerCIValues, yUpperCIValues);
    return;
  } else {
    const auto noiseParameters = experiment.GetNoiseParameters(decoderName);
    const auto channelInfidelities = experiment.GetChannelInfidelityList();
    ProgressBar progressBar(resolution);
    const bool encodingSupportsRejection = Encoding::CheckRejectionSupport(encodingScheme);
    const bool protectedFidelity = (ParseParameterizedIdentifier(encodingScheme).first == "FourTwoTwoCode");
    std::map<std::int64_t, std::vector<std::pair<std::size_t, double>>> faultDistributionsByChannel;
    std::map<std::int64_t, std::map<std::size_t, std::pair<double, std::optional<double>>>> stratumSamplesByChannel;
    std::map<std::int64_t, double> meanFaultProbabilities;
    std::map<std::int64_t, CollatedSeries> acceptanceByChannel;
    std::map<std::int64_t, CollatedSeries> acceptanceObservationsByChannel;
    std::map<std::string, std::map<std::int64_t, std::map<std::size_t, std::tuple<double, double>>>>
        faultDataByEstimator;
    std::map<std::string, std::map<std::int64_t, std::size_t>> endpointsByEstimator;
    std::map<std::string, std::set<std::int64_t>> assumedEndpointsByEstimator;

    std::map<std::string, std::map<std::int64_t, CollatedSeries>> exactSeriesByEstimator;
    std::map<std::int64_t, std::string> pointSourceStates;
    std::map<std::int64_t, std::string> pointDataSets;
    std::map<std::int64_t, double> pointScalingExponents;
    std::map<std::string, std::set<std::int64_t>> reusedPoints;

    if (!encodingSupportsRejection) {
      for (const double channelInfidelity : channelInfidelities) {
        const std::int64_t channelKey = QuantizeDouble(channelInfidelity);
        faultDistributionsByChannel[channelKey] = experiment.GetFaultDistribution(channelInfidelity);
      }
    }

    const bool pooledProtected = (protectedFidelity && experiment.HasFixedFaultTypeRatios());
    std::map<std::int64_t, std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>> importedByReference;
    std::map<std::size_t, ExperimentStats> pooledAcceptance;
    if (pooledProtected && encodingSupportsRejection) {
      for (const double noiseParameter : noiseParameters) {
        const auto relevantFaultCounts = experiment.GetFaultCountsWithDataOnDisk(noiseParameter, decoderName);
        if (relevantFaultCounts.empty()) {
          continue;
        }
        if (useIS || useRIS) {
          experiment.UpdateNoiseParameter(noiseParameter, *relevantFaultCounts.begin());
        }
        auto imported = experiment.Import(
            noiseParameter,
            experiment.GetChannelInfidelityList(noiseParameter),
            relevantFaultCounts,
            decoderName,
            batchSize);
        if (!imported.empty()) {
          for (const auto& [faultCount, stats] : imported.begin()->second) {
            pooledAcceptance[faultCount].totalNumTrials += stats.totalNumTrials;
            pooledAcceptance[faultCount].totalConfigurationAttempts += stats.totalConfigurationAttempts;
          }
        }
        importedByReference[QuantizeDouble(noiseParameter)] = std::move(imported);
      }
    }

    for (const double noiseParameter : noiseParameters) {
      const auto coveredChannelInfidelities = experiment.GetChannelInfidelityList(noiseParameter);
      const auto relevantFaultCounts = experiment.GetFaultCountsWithDataOnDisk(noiseParameter, decoderName);
      if (relevantFaultCounts.empty()) {
        throw std::runtime_error(
            "CollateData: no raw fault-count data for selected reference " + ToScientificString(noiseParameter, 12) +
            " and decoder " + decoderName + ".");
      }
      if (useIS || useRIS) {
        experiment.UpdateNoiseParameter(noiseParameter, *relevantFaultCounts.begin());
      }
      const auto referenceDirectory = DATA_PATH /
          experiment.GetExperimentPaths().at(Decoding::ConstructDecoderIdentifier(decoderName)) /
          ToScientificString(noiseParameter);
      std::ostringstream sourceState;
      sourceState << "collation:" << std::setprecision(std::numeric_limits<double>::max_digits10) << noiseParameter
                  << ':' << confidenceLevel << ':' << convergenceThreshold << ':';
      for (const auto count : relevantFaultCounts) {
        sourceState << count << ':'
                    << GetTrialDataSourceState(referenceDirectory, experiment.GetSimulatorIdentifier(), count);
      }
      const double referenceScalingExponent = experiment.GetCollationFaultProbabilityScalingExponent(noiseParameter);
      sourceState << ':' << referenceScalingExponent;
      for (const double target : coveredChannelInfidelities) {
        pointSourceStates[QuantizeDouble(target)] =
            sourceState.str() + experiment.GetCollationContext({noiseParameter, target});
        pointDataSets[QuantizeDouble(target)] = sourceState.str();
        pointScalingExponents[QuantizeDouble(target)] = referenceScalingExponent;
      }
      const auto imported = importedByReference.find(QuantizeDouble(noiseParameter));
      const auto allResults =
          ((imported != importedByReference.end())
               ? std::move(imported->second)
               : experiment.Import(
                     noiseParameter, coveredChannelInfidelities, relevantFaultCounts, decoderName, batchSize));

      for (const double channelInfidelity : coveredChannelInfidelities) {
        const std::int64_t quantizedChannelInfidelity = QuantizeDouble(channelInfidelity);
        const auto& channelFaultData = allResults.at(quantizedChannelInfidelity);
        const auto endpointIt = std::find_if(channelFaultData.rbegin(), channelFaultData.rend(), [](const auto& entry) {
          return entry.second.totalNumTrials > 0.0;
        });
        if (endpointIt == channelFaultData.rend()) {
          throw std::runtime_error("CollateData: no accepted trials available to select a fidelity endpoint.");
        }
        for (const auto& estimator : estimators) {
          endpointsByEstimator[estimator][quantizedChannelInfidelity] = endpointIt->first;
        }
        auto faultDistribution = experiment.GetFaultDistribution(channelInfidelity);
        if (protectedFidelity) {
          double expected = 0.0;
          for (const auto& [k, probability] : faultDistribution) {
            expected += k * probability;
          }
          const auto locationCount = experiment.GetFaultLocationCount();
          meanFaultProbabilities[quantizedChannelInfidelity] = ((locationCount == 0) ? 0.0 : expected / locationCount);
        }
        if (encodingSupportsRejection) {
          std::vector<std::pair<std::size_t, double>> successesByFaultCount;
          std::vector<std::pair<std::size_t, double>> trialsByFaultCount;
          std::vector<std::size_t> acceptanceFaultCounts;
          std::vector<double> acceptanceFaultCountValues;
          std::vector<double> rawAcceptanceRates;
          std::vector<double> fittedAcceptanceRates;
          const auto& acceptanceData = (pooledProtected ? pooledAcceptance : channelFaultData);
          for (const auto& [faultCount, stats] : acceptanceData) {
            const double configurationAttempts = stats.totalConfigurationAttempts;
            const double numAccepted = stats.totalNumTrials;
            if (!std::isfinite(numAccepted) || !std::isfinite(configurationAttempts) || numAccepted < 0.0 ||
                configurationAttempts < numAccepted) {
              throw std::runtime_error(
                  "CollateData: inconsistent acceptance accounting at k=" + std::to_string(faultCount) + " for " +
                  circuitConfig + " / " + encodingScheme + " at channel infidelity " +
                  ToScientificString(channelInfidelity) + "; accepted=" + std::to_string(numAccepted) +
                  ", attempted=" + std::to_string(configurationAttempts) +
                  ". Total attempts must include every accepted and rejected configuration.");
            }
            if (configurationAttempts == 0.0) {
              continue;
            }
            successesByFaultCount.emplace_back(faultCount, numAccepted);
            trialsByFaultCount.emplace_back(faultCount, configurationAttempts);
            acceptanceFaultCounts.push_back(faultCount);
            acceptanceFaultCountValues.push_back(faultCount);
            rawAcceptanceRates.push_back(numAccepted / configurationAttempts);
          }
          const auto acceptancePredictor = Encoding::GetAcceptancePredictor(
              encodingScheme, circuitConfig, successesByFaultCount, trialsByFaultCount);
          for (const std::size_t faultCount : acceptanceFaultCounts) {
            fittedAcceptanceRates.push_back(acceptancePredictor(faultCount));
          }
          const std::filesystem::path acceptanceDataFile =
              collatedDataDir / ToScientificString(channelInfidelity) / "Acceptance_Data_Real.txt";
          WriteData(acceptanceDataFile, {acceptanceFaultCountValues, rawAcceptanceRates, fittedAcceptanceRates});
          CollatedSeries diagnostics(FAULT_COUNT_ACCEPTANCE_COLUMNS);
          CollatedSeries observations(FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS);
          for (const auto& [k, p] : faultDistribution) {
            diagnostics[0].push_back(k);
            diagnostics[1].push_back(p);
            diagnostics[2].push_back(acceptancePredictor(k));
          }
          for (std::size_t i = 0; i < successesByFaultCount.size(); ++i) {
            observations[0].push_back(successesByFaultCount[i].first);
            observations[1].push_back(successesByFaultCount[i].second);
            observations[2].push_back(trialsByFaultCount[i].second);
          }
          acceptanceByChannel[quantizedChannelInfidelity] = std::move(diagnostics);
          acceptanceObservationsByChannel[quantizedChannelInfidelity] = std::move(observations);
          const auto signedAcceptancePredictor = BuildSignedAcceptancePredictor(
              acceptancePredictor,
              channelFaultData,
              [&](const std::size_t faultCount) {
                return experiment.GetTrialWeightDenormalizationFactor(channelInfidelity, faultCount);
              },
              confidenceLevel);
          const bool signedProjection = Encoding::UsesSignedAcceptanceProjection(encodingScheme);
          double proposalAcceptedMass = 0.0;
          double signedAcceptedMass = 0.0;
          for (const auto& [faultCount, faultProbability] : faultDistribution) {
            proposalAcceptedMass += faultProbability * acceptancePredictor(faultCount);
            signedAcceptedMass += faultProbability * signedAcceptancePredictor(faultCount);
          }
          if (signedProjection && proposalAcceptedMass > 0.0 && !(signedAcceptedMass > 0.0)) {
            throw std::runtime_error(
                "CollateData: signed accepted mass " + std::to_string(signedAcceptedMass) + " is not positive for " +
                circuitConfig + " / " + encodingScheme + " at channel infidelity " +
                ToScientificString(channelInfidelity) + "; the physical acceptance probability is unresolved.");
          }
          faultDistribution =
              (signedProjection ? BuildConditionalFaultDistribution(faultDistribution, signedAcceptancePredictor)
                                : BuildConditionalFaultDistribution(faultDistribution, acceptancePredictor));
        }

        faultDistributionsByChannel[quantizedChannelInfidelity] = faultDistribution;
        auto& stratumSamples = stratumSamplesByChannel[quantizedChannelInfidelity];
        for (const auto& [faultCount, stats] : channelFaultData) {
          stratumSamples[faultCount] = {stats.totalNumTrials, GetConstantTrialExpectation(stats)};
        }

        const std::string channelInfidelityString = ToScientificString(channelInfidelity);
        if (useIS) {
          const std::filesystem::path realISDataFile = collatedDataDir / channelInfidelityString / "IS_Data_Real.txt";
          auto [faultDataIS, ISValueVectors] =
              ComputeISEstimators(experiment, channelInfidelity, channelFaultData, confidenceLevel);
          faultDataByEstimator["IS"][quantizedChannelInfidelity] = std::move(faultDataIS);
          WriteData(realISDataFile, ISValueVectors);
          exactSeriesByEstimator["IS"][quantizedChannelInfidelity] = std::move(ISValueVectors);
        }

        if (useRIS) {
          const std::filesystem::path realRISDataFile = collatedDataDir / channelInfidelityString / "RIS_Data_Real.txt";
          auto [faultDataRIS, RISValueVectors] =
              ComputeRISEstimators(experiment, channelInfidelity, channelFaultData, confidenceLevel);
          faultDataByEstimator["RIS"][quantizedChannelInfidelity] = std::move(faultDataRIS);
          WriteData(realRISDataFile, RISValueVectors);
          exactSeriesByEstimator["RIS"][quantizedChannelInfidelity] = std::move(RISValueVectors);
        }

        if (useNIS) {
          const std::filesystem::path realNISDataFile = collatedDataDir / channelInfidelityString / "NIS_Data_Real.txt";
          auto [faultDataNIS, NISValueVectors] = ComputeNISEstimators(channelFaultData, confidenceLevel);
          WriteData(realNISDataFile, NISValueVectors);
          exactSeriesByEstimator["NIS"][quantizedChannelInfidelity] = std::move(NISValueVectors);

          if (!faultDataNIS.contains(experiment.GetFaultLocationCount())) {
            const std::size_t fitEndpointFaultCount = experiment.GetFaultLocationCount();
            const std::filesystem::path referenceEndpointStatsFile = DATA_PATH /
                experiment.GetExperimentPaths().at(Decoding::ConstructDecoderIdentifier(decoderName)) /
                ToScientificString(noiseParameter) / (std::to_string(fitEndpointFaultCount) + "_cumulative_stats.bin");

            if (std::filesystem::exists(referenceEndpointStatsFile) &&
                experiment.HasSharedConditionalFaultDistribution({noiseParameter, channelInfidelity})) {
              ExperimentStats referenceStats;
              try {
                referenceStats = ReadExperimentStatsFromFile(referenceEndpointStatsFile);
              } catch (const std::runtime_error&) {
                referenceStats = ExperimentStats{};
              }
              if (referenceStats.totalNumTrials > 0.0 && referenceStats.totalWeightSum == 0.0 &&
                  !GetConstantTrialExpectation(referenceStats)) {
                endpointsByEstimator["NIS"][quantizedChannelInfidelity] = fitEndpointFaultCount;
                assumedEndpointsByEstimator["NIS"].insert(quantizedChannelInfidelity);
              }
              if (referenceStats.totalNumTrials > 0.0 &&
                  (referenceStats.totalWeightSum != 0.0 || GetConstantTrialExpectation(referenceStats))) {
                const auto [referenceMean, referenceVariance, lowerCI, upperCI] =
                    ComputeNISEstimators(referenceStats, confidenceLevel);
                (void)lowerCI;
                (void)upperCI;
                if (std::isfinite(referenceMean) && referenceMean >= 0.0 && referenceMean <= 1.0 &&
                    std::isfinite(referenceVariance) && referenceVariance >= 0.0) {
                  faultDataNIS[fitEndpointFaultCount] = {referenceMean, referenceVariance};
                  stratumSamples[fitEndpointFaultCount] = {
                      referenceStats.totalNumTrials, GetConstantTrialExpectation(referenceStats)};
                  endpointsByEstimator["NIS"][quantizedChannelInfidelity] = fitEndpointFaultCount;
                }
              }
            }
          }
          const auto endpointCount = endpointsByEstimator["NIS"].at(quantizedChannelInfidelity);
          const auto selectedEndpoint = channelFaultData.find(endpointCount);
          if (!faultDataNIS.contains(endpointCount) && selectedEndpoint != channelFaultData.end() &&
              selectedEndpoint->second.totalNumTrials > 0.0 && selectedEndpoint->second.totalWeightSum == 0.0) {
            assumedEndpointsByEstimator["NIS"].insert(quantizedChannelInfidelity);
          }
          if (assumedEndpointsByEstimator["NIS"].contains(quantizedChannelInfidelity) && Verbose()) {
            std::cerr << "Note: NIS: undefined endpoint observation at k=" << endpointCount << " for target "
                      << ToScientificString(channelInfidelity)
                      << " (accepted trials have zero signed weight sum); applying the encoding's endpoint policy."
                      << std::endl;
          }
          faultDataByEstimator["NIS"][quantizedChannelInfidelity] = std::move(faultDataNIS);
        }
      }
    }

    const bool poolStrata =
        ((Encoding::UsesBoundedStretchedModel(encodingScheme) && !encodingSupportsRejection && !protectedFidelity) ||
         pooledProtected);
    const bool strengthDependent = experiment.UsesStrengthDependentModel(decoderName, circuitConfig);
    if (poolStrata || strengthDependent) {
      std::set<std::string> dataSets;
      for (const auto& [key, dataSet] : pointDataSets) {
        dataSets.insert(dataSet);
      }
      std::string joined;
      for (const auto& dataSet : dataSets) {
        joined += dataSet + '|';
      }
      for (const auto& [key, state] : pointSourceStates) {
        (void)state;
        joined += std::to_string(key) + '|';
      }
      const std::string signature = ":shared-curve:" + std::to_string(HashFnv1a64(joined));
      for (auto& [key, state] : pointSourceStates) {
        state += signature;
      }
    }

    const std::size_t maximumEvaluationFaultCount = experiment.GetFaultLocationCount();
    std::vector<std::size_t> faultCounts(maximumEvaluationFaultCount + 1);
    std::iota(faultCounts.begin(), faultCounts.end(), std::size_t{0});

    ////////////////////////////////////////////////////////////
    /// @brief Column-oriented fitted fault-count data returned by ModelData.
    ////////////////////////////////////////////////////////////
    using FitSeries = std::vector<std::vector<double>>;
    std::map<std::string, std::map<std::int64_t, EstimatorStats>> logicalEstimatorStatsByEstimator;
    std::map<std::string, std::map<std::int64_t, FitSeries>> fitSeriesByEstimator;
    std::map<std::string, std::map<std::int64_t, std::vector<double>>> logicalDrawsByEstimator;
    std::map<std::string, std::set<std::int64_t>> measuredStrataPointsByEstimator;

    const auto ModelEstimator = [&](const std::string& estimator,
                                    const auto& faultDataByChannel,
                                    const auto& endpointsByChannel,
                                    const auto& assumedChannelEndpoints,
                                    auto& estimatorStatsByPhysicalMetric,
                                    auto& fitSeriesByChannel) {
      if (faultDataByChannel.empty()) {
        return;
      }

      using Samples = std::map<std::size_t, std::pair<double, std::optional<double>>>;
      using Distributions = std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>;
      const auto ReuseStoredPoint = [&](std::int64_t channelKey) {
        const auto pointDirectory = collatedDataDir / ToScientificString(RepresentativeDouble(channelKey));
        std::ifstream pointIn(pointDirectory / (estimator + "_Point.txt"));
        std::string storedSource;
        EstimatorStats storedStats;
        if (forceCollation ||
            !(pointIn >> std::quoted(storedSource) >> storedStats.mean >> storedStats.variance >> storedStats.lowerCI >>
              storedStats.upperCI) ||
            storedSource != pointSourceStates.at(channelKey) ||
            !FaultCountDataMatches(pointDirectory / (estimator + "_FaultCount.bin"), confidenceLevel)) {
          return false;
        }
        std::string line;
        std::getline(pointIn, line);
        std::vector<double> storedDraws;
        if (std::getline(pointIn, line)) {
          std::istringstream values(line);
          for (double fidelity; values >> fidelity;) {
            storedDraws.push_back(fidelity);
          }
          if (!values.eof()) {
            return false;
          }
        }
        if (storedDraws.size() >= 2) {
          logicalDrawsByEstimator[estimator][channelKey] = std::move(storedDraws);
        }
        estimatorStatsByPhysicalMetric[channelKey] = storedStats;
        reusedPoints[estimator].insert(channelKey);
        return true;
      };
      const auto Fit = [&](const std::map<std::size_t, std::tuple<double, double>>& data,
                           const Samples& samples,
                           std::int64_t channelKey,
                           const Distributions& distributions,
                           std::size_t endpointFaultCount,
                           bool assumeEndpoint) {
        auto [logicalEstimatorStats, parameterInfo, fittedSeries] = experiment.ModelData(
            data,
            confidenceLevel,
            circuitConfig,
            decoderName,
            faultCounts,
            {},
            {endpointFaultCount, true},
            distributions,
            convergenceThreshold,
            pointScalingExponents.at(channelKey),
            assumeEndpoint,
            protectedFidelity ? std::optional<double>(meanFaultProbabilities.at(channelKey)) : std::nullopt,
            samples,
            &logicalDrawsByEstimator[estimator],
            &measuredStrataPointsByEstimator[estimator]);
        (void)parameterInfo;
        for (auto& [physicalMetricKey, estimatorStats] : logicalEstimatorStats) {
          estimatorStatsByPhysicalMetric[physicalMetricKey] = std::move(estimatorStats);
        }
        return fittedSeries;
      };

      if (strengthDependent && faultDataByChannel.size() > 1) {
        bool reusable = true;
        for (const auto& [channelKey, channelData] : faultDataByChannel) {
          (void)channelData;
          reusable = (ReuseStoredPoint(channelKey) && reusable);
        }
        if (reusable) {
          return;
        }
        std::vector<StrengthStrata> strengths;
        std::vector<StrengthDependentStrata> inputs;
        std::vector<std::int64_t> keys;
        Distributions distributions;
        std::size_t endpointFaultCount = 0;
        for (const auto& [channelKey, channelData] : faultDataByChannel) {
          reusedPoints[estimator].erase(channelKey);
          const auto samplesIt = stratumSamplesByChannel.find(channelKey);
          const Samples samples = ((samplesIt == stratumSamplesByChannel.end()) ? Samples{} : samplesIt->second);
          const auto dataSet = pointDataSets.find(channelKey);
          strengths.push_back(
              {((dataSet == pointDataSets.end()) ? std::to_string(channelKey) : dataSet->second),
               channelData,
               samples});
          StrengthDependentStrata input;
          input.distribution = faultDistributionsByChannel.at(channelKey);
          input.faultData = channelData;
          for (const auto& [faultCount, sample] : samples) {
            input.runs[faultCount] = sample.first;
          }
          inputs.push_back(std::move(input));
          keys.push_back(channelKey);
          distributions.emplace_back(RepresentativeDouble(channelKey), faultDistributionsByChannel.at(channelKey));
          endpointFaultCount = std::max(endpointFaultCount, endpointsByChannel.at(channelKey));
        }
        std::vector<std::string> sources;
        for (const auto& strength : strengths) {
          sources.push_back(strength.source);
        }
        CountSharedTrialsOnce(inputs, sources);
        const auto pooled = PoolStrataAcrossStrengths(strengths);
        const auto shared =
            Fit(pooled.faultData, pooled.samples, keys.front(), distributions, endpointFaultCount, false);
        const auto points = FitStrengthDependentModel(
            inputs,
            shared[1].front(),
            shared[1].back(),
            experiment.GetFaultLocationCount(),
            confidenceLevel,
            faultCounts);
        for (std::size_t index = 0; index < keys.size(); ++index) {
          const auto& [median, variance, lower, upper] = points[index].logicalSummary;
          estimatorStatsByPhysicalMetric[keys[index]] = {median, variance, lower, upper};
          logicalDrawsByEstimator[estimator][keys[index]] = points[index].logicalDraws;
          fitSeriesByChannel[keys[index]] = points[index].fitSeries;
        }
        return;
      }

      if (poolStrata && faultDataByChannel.size() > 1) {
        bool reusable = true;
        for (const auto& [channelKey, channelData] : faultDataByChannel) {
          (void)channelData;
          reusable = (ReuseStoredPoint(channelKey) && reusable);
        }
        if (reusable) {
          return;
        }
        const double tail = Encoding::GetLargeFaultFidelity(encodingScheme);
        std::vector<StrengthStrata> strengths;
        Distributions distributions;
        std::size_t endpointFaultCount = 0;
        for (const auto& [channelKey, channelData] : faultDataByChannel) {
          reusedPoints[estimator].erase(channelKey);
          auto data = channelData;
          if (tail > 0.0 && assumedChannelEndpoints.contains(channelKey)) {
            data.erase(endpointsByChannel.at(channelKey));
          }
          const auto samplesIt = stratumSamplesByChannel.find(channelKey);
          const auto dataSet = pointDataSets.find(channelKey);
          strengths.push_back(
              {((dataSet == pointDataSets.end()) ? std::to_string(channelKey) : dataSet->second),
               std::move(data),
               ((samplesIt == stratumSamplesByChannel.end()) ? Samples{} : samplesIt->second)});
          distributions.emplace_back(RepresentativeDouble(channelKey), faultDistributionsByChannel.at(channelKey));
          endpointFaultCount = std::max(endpointFaultCount, endpointsByChannel.at(channelKey));
        }
        const auto pooled = PoolStrataAcrossStrengths(strengths);
        const auto series =
            Fit(pooled.faultData,
                pooled.samples,
                faultDataByChannel.begin()->first,
                distributions,
                endpointFaultCount,
                false);
        for (const auto& [channelKey, channelData] : faultDataByChannel) {
          (void)channelData;
          fitSeriesByChannel[channelKey] = series;
        }
        return;
      }

      for (const auto& [channelKey, channelData] : faultDataByChannel) {
        if (ReuseStoredPoint(channelKey)) {
          continue;
        }
        auto fitData = channelData;
        if (estimator == "NIS" && !Encoding::UsesBoundedStretchedModel(encodingScheme)) {
          for (auto& [faultCount, stats] : fitData) {
            std::get<0>(stats) = std::clamp(std::get<0>(stats), 0.0, 1.0);
          }
        }
        const auto samplesIt = stratumSamplesByChannel.find(channelKey);
        fitSeriesByChannel[channelKey] =
            Fit(fitData,
                ((samplesIt == stratumSamplesByChannel.end()) ? Samples{} : samplesIt->second),
                channelKey,
                {{RepresentativeDouble(channelKey), faultDistributionsByChannel.at(channelKey)}},
                endpointsByChannel.at(channelKey),
                assumedChannelEndpoints.contains(channelKey));
      }
    };

    for (const auto& estimator : estimators) {
      ModelEstimator(
          estimator,
          faultDataByEstimator[estimator],
          endpointsByEstimator.at(estimator),
          assumedEndpointsByEstimator[estimator],
          logicalEstimatorStatsByEstimator[estimator],
          fitSeriesByEstimator[estimator]);
    }
    std::map<std::string, std::set<std::int64_t>> reprojectedPointsByEstimator;
    for (const auto& estimator : estimators) {
      reprojectedPointsByEstimator[estimator] = ProjectLogicalDrawsMonotone(
          logicalEstimatorStatsByEstimator[estimator], logicalDrawsByEstimator[estimator], confidenceLevel);
    }
    if (Verbose()) {
      for (const auto& [estimator, points] : measuredStrataPointsByEstimator) {
        std::string strengths;
        for (const double channelInfidelity : channelInfidelities) {
          if (points.contains(QuantizeDouble(channelInfidelity))) {
            strengths += (strengths.empty() ? "" : ", ") + ToScientificString(channelInfidelity);
          }
        }
        if (!strengths.empty()) {
          std::cerr << "Note: " << estimator << ": measured strata contradict the bounded fault-count model for "
                    << circuitConfig << " at " << strengths
                    << "; those points use the measured strata with the band the data allow." << std::endl;
        }
      }
    }

    std::map<std::string, std::vector<double>> xValuesByEstimator;
    std::map<std::string, std::vector<double>> yValuesByEstimator;
    std::map<std::string, std::vector<double>> yVariancesByEstimator;
    std::map<std::string, std::vector<double>> yLowerCIValuesByEstimator;
    std::map<std::string, std::vector<double>> yUpperCIValuesByEstimator;

    for (const double channelInfidelity : channelInfidelities) {
      progressBar.StartTask(ToScientificString(channelInfidelity));
      const std::string channelInfidelityString = ToScientificString(channelInfidelity);
      const std::int64_t quantizedChannelInfidelity = QuantizeDouble(channelInfidelity);

      if (useIS && !reusedPoints["IS"].contains(quantizedChannelInfidelity)) {
        WriteData(
            collatedDataDir / channelInfidelityString / "IS_Data_Fit.txt",
            fitSeriesByEstimator.at("IS").at(quantizedChannelInfidelity));
      }

      if (useNIS && !reusedPoints["NIS"].contains(quantizedChannelInfidelity)) {
        WriteData(
            collatedDataDir / channelInfidelityString / "NIS_Data_Fit.txt",
            fitSeriesByEstimator.at("NIS").at(quantizedChannelInfidelity));
      }

      if (useRIS && !reusedPoints["RIS"].contains(quantizedChannelInfidelity)) {
        WriteData(
            collatedDataDir / channelInfidelityString / "RIS_Data_Fit.txt",
            fitSeriesByEstimator.at("RIS").at(quantizedChannelInfidelity));
      }

      CollatedSeries probability(2);
      for (const auto& [k, p] : faultDistributionsByChannel.at(quantizedChannelInfidelity)) {
        probability[0].push_back(k);
        probability[1].push_back(p);
      }
      for (const auto& estimator : estimators) {
        const bool reused = reusedPoints[estimator].contains(quantizedChannelInfidelity);
        if (!reused) {
          WriteFaultCountData(
              collatedDataDir / channelInfidelityString / (estimator + "_FaultCount.bin"),
              {exactSeriesByEstimator.at(estimator).at(quantizedChannelInfidelity),
               fitSeriesByEstimator.at(estimator).at(quantizedChannelInfidelity),
               probability,
               confidenceLevel,
               encodingSupportsRejection,
               encodingSupportsRejection ? acceptanceByChannel.at(quantizedChannelInfidelity)
                                         : CollatedSeries(FAULT_COUNT_ACCEPTANCE_COLUMNS),
               encodingSupportsRejection ? acceptanceObservationsByChannel.at(quantizedChannelInfidelity)
                                         : CollatedSeries(FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS)});
        }
        if (!reused || reprojectedPointsByEstimator[estimator].contains(quantizedChannelInfidelity)) {
          const auto& pointStats = logicalEstimatorStatsByEstimator.at(estimator).at(quantizedChannelInfidelity);
          const auto pointFile = collatedDataDir / channelInfidelityString / (estimator + "_Point.txt");
          const auto& estimatorDraws = logicalDrawsByEstimator[estimator];
          WriteFileAtomically(pointFile, [&](std::ostream& pointOut) {
            pointOut << std::setprecision(std::numeric_limits<double>::max_digits10)
                     << std::quoted(pointSourceStates.at(quantizedChannelInfidelity)) << '\n'
                     << pointStats.mean << ' ' << pointStats.variance << ' ' << pointStats.lowerCI << ' '
                     << pointStats.upperCI << '\n';
            if (const auto draws = estimatorDraws.find(quantizedChannelInfidelity); draws != estimatorDraws.end()) {
              for (std::size_t draw = 0; draw < draws->second.size(); ++draw) {
                pointOut << (draw ? " " : "") << draws->second[draw];
              }
            }
            pointOut << '\n';
          });
        }
        const auto& logicalStats = logicalEstimatorStatsByEstimator.at(estimator).at(quantizedChannelInfidelity);
        xValuesByEstimator[estimator].push_back(channelInfidelity);
        yValuesByEstimator[estimator].push_back(1.0 - logicalStats.mean);
        yVariancesByEstimator[estimator].push_back(logicalStats.variance);
        yUpperCIValuesByEstimator[estimator].push_back(1.0 - logicalStats.lowerCI);
        yLowerCIValuesByEstimator[estimator].push_back(1.0 - logicalStats.upperCI);
      }
      progressBar.EndTask("Collation");
    }

    std::map<std::string, std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>>>
        physicalSeriesByEstimator;
    for (const auto& estimator : estimators) {
      physicalSeriesByEstimator[estimator] = WritePhysicalSeries(
          estimator,
          xValuesByEstimator.at(estimator),
          yValuesByEstimator.at(estimator),
          yVariancesByEstimator.at(estimator),
          yLowerCIValuesByEstimator.at(estimator),
          yUpperCIValuesByEstimator.at(estimator));
    }

    const std::filesystem::path singleCollatedDataFile = collatedDataDir / "Collated_Data.txt";
    const std::filesystem::path singleFitDataFile = collatedDataDir / "Fit_Data.txt";
    if (estimators.size() == 1) {
      const auto& [collatedSeries, fitSeries] = physicalSeriesByEstimator.at(estimators.front());
      WriteData(singleCollatedDataFile, collatedSeries);
      WriteData(singleFitDataFile, fitSeries);
    } else {
      std::filesystem::remove(singleCollatedDataFile);
      std::filesystem::remove(singleFitDataFile);
    }
  }
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>> ApplyPredictor(
    const std::function<std::tuple<double, double>(double)>& predictor,
    const std::vector<double> inputValues,
    const double& confidenceLevel) {
  const double zScore = NormalDistributionQuantile(confidenceLevel);

  std::vector<double> meanValues;
  std::vector<double> varianceValues;
  std::vector<double> lowerCIValues;
  std::vector<double> upperCIValues;
  for (const auto& inputValue : inputValues) {
    auto [mean, variance] = predictor(inputValue);
    double halfCI = zScore * std::sqrt(variance);
    double lowerCI = std::clamp(mean - halfCI, 0.0, 1.0);
    double upperCI = std::clamp(mean + halfCI, 0.0, 1.0);

    meanValues.push_back(mean);
    varianceValues.push_back(variance);
    lowerCIValues.push_back(lowerCI);
    upperCIValues.push_back(upperCI);
  }

  return {meanValues, varianceValues, lowerCIValues, upperCIValues};
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>> ApplyPredictor(
    const std::function<std::tuple<double, double>(std::size_t)>& predictor,
    const std::vector<std::size_t>& inputFaultCounts,
    const double& confidenceLevel) {
  (void)confidenceLevel;
  std::vector<double> meanValues;
  std::vector<double> varianceValues;
  std::vector<double> lowerCIValues;
  std::vector<double> upperCIValues;
  meanValues.reserve(inputFaultCounts.size());
  varianceValues.reserve(inputFaultCounts.size());
  lowerCIValues.reserve(inputFaultCounts.size());
  upperCIValues.reserve(inputFaultCounts.size());
  for (const std::size_t faultCount : inputFaultCounts) {
    auto [mean, mcHalfWidth] = predictor(faultCount);
    const double halfCI = std::max(0.0, mcHalfWidth);
    meanValues.push_back(mean);
    varianceValues.push_back(halfCI * halfCI);
    lowerCIValues.push_back(std::clamp(mean - halfCI, 0.0, 1.0));
    upperCIValues.push_back(std::clamp(mean + halfCI, 0.0, 1.0));
  }
  return {meanValues, varianceValues, lowerCIValues, upperCIValues};
}

std::tuple<double, double, double, double> ComputeStratifiedEstimator(
    const std::function<std::tuple<double, double>(double)>& strataPredictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const double& confidenceLevel) {
  const double zScore = NormalDistributionQuantile(confidenceLevel);

  auto sortedFaultDistribution = faultDistribution;
  std::sort(sortedFaultDistribution.begin(), sortedFaultDistribution.end(), [](const auto& a, const auto& b) {
    return a.second > b.second;
  });

  double stratifiedMean = 0.0;
  double stratifiedVariance = 0.0;
  double stratifiedLowerCI = 0.0;
  double stratifiedUpperCI = 0.0;

  for (const auto& [faultCount, faultProbability] : sortedFaultDistribution) {
    auto [faultCountMean, faultCountVariance] = strataPredictor(faultCount);
    double halfCI = zScore * std::sqrt(faultCountVariance);
    double faultCountLowerCI = faultCountMean - halfCI;
    double faultCountUpperCI = faultCountMean + halfCI;

    stratifiedMean += faultCountMean * faultProbability;
    stratifiedVariance += faultCountVariance * faultProbability * faultProbability;
    stratifiedLowerCI += faultCountLowerCI * faultProbability;
    stratifiedUpperCI += faultCountUpperCI * faultProbability;
  }

  return {stratifiedMean, stratifiedVariance, stratifiedLowerCI, stratifiedUpperCI};
}

std::tuple<double, double, double, double> ComputeStratifiedEstimator(
    const std::function<std::tuple<double, double>(std::size_t)>& strataPredictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const double& confidenceLevel) {
  const double zScore = NormalDistributionQuantile(confidenceLevel);

  auto sortedFaultDistribution = faultDistribution;
  std::sort(sortedFaultDistribution.begin(), sortedFaultDistribution.end(), [](const auto& a, const auto& b) {
    return a.second > b.second;
  });

  double stratifiedMean = 0.0;
  double stratifiedVariance = 0.0;
  double stratifiedLowerCI = 0.0;
  double stratifiedUpperCI = 0.0;

  for (const auto& [faultCount, faultProbability] : sortedFaultDistribution) {
    auto [faultCountMean, faultCountVariance] = strataPredictor(faultCount);
    double halfCI = zScore * std::sqrt(faultCountVariance);
    double faultCountLowerCI = faultCountMean - halfCI;
    double faultCountUpperCI = faultCountMean + halfCI;

    stratifiedMean += faultCountMean * faultProbability;
    stratifiedVariance += faultCountVariance * faultProbability * faultProbability;
    stratifiedLowerCI += faultCountLowerCI * faultProbability;
    stratifiedUpperCI += faultCountUpperCI * faultProbability;
  }

  return {stratifiedMean, stratifiedVariance, stratifiedLowerCI, stratifiedUpperCI};
}

std::tuple<std::map<std::size_t, std::tuple<double, double>>, std::vector<std::vector<double>>> ComputeISEstimators(
    const Experiment& experiment,
    double channelInfidelity,
    const std::map<std::size_t, ExperimentStats>& faultData,
    const double confidenceLevel) {
  std::vector<double> faultCounts;
  std::vector<double> meanISValues;
  std::vector<double> varianceISValues;
  std::vector<double> lowerCIISValues;
  std::vector<double> upperCIISValues;
  std::vector<double> trialCountValues;
  std::map<std::size_t, std::tuple<double, double>> faultDataIS;

  for (const auto& [faultCount, stats] : faultData) {
    const double totalWeightSum = stats.totalWeightSum;
    const double totalSqrWeightSum = stats.totalSqrWeightSum;
    const double totalWeightExpectSum = stats.totalWeightExpectSum;
    const double totalSqrWeightExpectSum = stats.totalSqrWeightExpectSum;
    const double totalSqrWeightSqrExpectSum = stats.totalSqrWeightSqrExpectSum;
    const double totalNumTrials = stats.totalNumTrials;
    if (!(totalNumTrials > 0.0)) {
      continue;
    }

    const double weightMagnitude = experiment.GetTrialWeightDenormalizationFactor(channelInfidelity, faultCount);
    const auto [meanIS, varianceIS, lowerCIIS, upperCIIS] = ComputeMinimumVarianceISEstimators(
        weightMagnitude,
        totalWeightSum,
        totalSqrWeightSum,
        totalWeightExpectSum,
        totalSqrWeightExpectSum,
        totalSqrWeightSqrExpectSum,
        totalNumTrials,
        confidenceLevel);

    faultCounts.push_back(faultCount);
    meanISValues.push_back(meanIS);
    varianceISValues.push_back(varianceIS);
    lowerCIISValues.push_back(lowerCIIS);
    upperCIISValues.push_back(upperCIIS);
    trialCountValues.push_back(totalNumTrials);

    faultDataIS[faultCount] = std::make_tuple(meanIS, varianceIS);
  }

  return {
      faultDataIS, {faultCounts, meanISValues, varianceISValues, lowerCIISValues, upperCIISValues, trialCountValues}};
}

std::tuple<std::map<std::size_t, std::tuple<double, double>>, std::vector<std::vector<double>>> ComputeRISEstimators(
    const Experiment& experiment,
    const double channelInfidelity,
    const std::map<std::size_t, ExperimentStats>& faultData,
    const double confidenceLevel) {
  std::vector<double> faultCounts;
  std::vector<double> meanValues;
  std::vector<double> varianceValues;
  std::vector<double> lowerCIValues;
  std::vector<double> upperCIValues;
  std::vector<double> trialCountValues;
  std::map<std::size_t, std::tuple<double, double>> modelData;

  for (const auto& [faultCount, stats] : faultData) {
    const double totalWeightSum = stats.totalWeightSum;
    const double totalSqrWeightSum = stats.totalSqrWeightSum;
    const double totalWeightExpectSum = stats.totalWeightExpectSum;
    const double totalSqrWeightExpectSum = stats.totalSqrWeightExpectSum;
    const double totalSqrWeightSqrExpectSum = stats.totalSqrWeightSqrExpectSum;
    const double totalNumTrials = stats.totalNumTrials;
    if (!(totalNumTrials > 0.0)) {
      continue;
    }

    const double weightMagnitude = experiment.GetTrialWeightDenormalizationFactor(channelInfidelity, faultCount);
    const auto [mean, variance, lowerCI, upperCI] = ComputeRegressionISEstimators(
        weightMagnitude,
        totalWeightSum,
        totalSqrWeightSum,
        totalWeightExpectSum,
        totalSqrWeightExpectSum,
        totalSqrWeightSqrExpectSum,
        totalNumTrials,
        confidenceLevel);
    modelData[faultCount] = std::make_tuple(mean, variance);

    faultCounts.push_back(faultCount);
    meanValues.push_back(mean);
    varianceValues.push_back(variance);
    lowerCIValues.push_back(lowerCI);
    upperCIValues.push_back(upperCI);
    trialCountValues.push_back(totalNumTrials);
  }

  return {modelData, {faultCounts, meanValues, varianceValues, lowerCIValues, upperCIValues, trialCountValues}};
}

std::tuple<std::map<std::size_t, std::tuple<double, double>>, std::vector<std::vector<double>>> ComputeNISEstimators(
    const std::map<std::size_t, ExperimentStats>& faultData,
    const double confidenceLevel) {
  std::vector<double> faultCounts, meanNISValues, varianceNISValues, lowerCINISValues, upperCINISValues,
      trialCountValues;
  std::map<std::size_t, std::tuple<double, double>> faultDataNIS;

  for (const auto& [faultCount, stats] : faultData) {
    const double totalWeightSum = stats.totalWeightSum;
    const double totalNumTrials = stats.totalNumTrials;
    if (!(totalNumTrials > 0.0)) {
      continue;
    }

    // An undefined ratio is not a zero-fidelity, zero-variance observation. Collation
    // retains the raw sampling status separately when selecting an assumed endpoint.
    if (totalWeightSum == 0.0 && !GetConstantTrialExpectation(stats)) {
      continue;
    }

    double meanNIS = 0.0;
    double varianceNIS = 0.0;
    double lowerCINIS = 0.0;
    double upperCINIS = 0.0;
    std::tie(meanNIS, varianceNIS, lowerCINIS, upperCINIS) = ComputeNISEstimators(stats, confidenceLevel);
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const double rawMeanNIS = meanNIS;
    meanNIS = std::clamp(meanNIS, 0.0, 1.0);
    const double halfCI = zScore * std::sqrt(std::max(0.0, varianceNIS));
    lowerCINIS = std::clamp(meanNIS - halfCI, 0.0, 1.0);
    upperCINIS = std::clamp(meanNIS + halfCI, 0.0, 1.0);

    faultCounts.push_back(faultCount);
    meanNISValues.push_back(meanNIS);
    varianceNISValues.push_back(varianceNIS);
    lowerCINISValues.push_back(lowerCINIS);
    upperCINISValues.push_back(upperCINIS);
    trialCountValues.push_back(totalNumTrials);

    faultDataNIS[faultCount] = std::make_tuple(rawMeanNIS, varianceNIS);
  }

  return {
      faultDataNIS,
      {faultCounts, meanNISValues, varianceNISValues, lowerCINISValues, upperCINISValues, trialCountValues}};
}

void HillFunction(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context) {
  (void)context;
  const double a = coeffs[0];
  const double b = coeffs[1];
  const double c = coeffs[2];
  const double d = coeffs[3];
  double x = abscissa[0];

  double u = std::pow(x / b, c);
  double w = std::pow(x / b, 1.0 / d);
  double v = std::pow(1.0 + w, c * d);

  ordinate = a * u / v;
}

std::tuple<std::function<std::tuple<double, double>(double)>, std::vector<std::tuple<double, double>>> FitHill(
    const std::vector<double>& xData,
    const std::vector<double>& yData,
    const std::vector<double>& variances) {
  if (xData.empty() || yData.empty() || variances.empty()) {
    throw std::invalid_argument("FitHill: Input vectors cannot be empty");
  }

  if (xData.size() != yData.size() || xData.size() != variances.size()) {
    throw std::invalid_argument("FitHill: All input vectors must have the same size");
  }

  if (xData.size() < HILL_PARAMETER_COUNT) {
    throw std::invalid_argument("FitHill: Need at least 4 data points to fit 4-parameter Hill curve");
  }

  std::size_t n = xData.size();

  alglib::real_2d_array x;
  x.setlength(n, 1);
  alglib::real_1d_array y;
  y.setlength(n);
  alglib::real_1d_array w;
  w.setlength(n);
  for (std::size_t i = 0; i < n; i++) {
    x[i][0] = xData[i];
    y[i] = yData[i];
    w[i] = ((variances[i] > 0.0) ? 1.0 / std::sqrt(variances[i]) : 1.0);
  }

  alglib::real_1d_array c;
  c.setcontent(HILL_PARAMETER_COUNT, HILL_INITIAL_PARAMETERS.data());
  alglib::lsfitstate state;
  alglib::lsfitreport report;

  alglib::lsfitcreatewf(x, y, w, c, HILL_FIT_DIFFERENTIATION_STEP, state);

  alglib::real_1d_array lower;
  lower.setcontent(HILL_PARAMETER_COUNT, HILL_LOWER_BOUNDS.data());
  alglib::real_1d_array upper;
  upper.setcontent(HILL_PARAMETER_COUNT, HILL_UPPER_BOUNDS.data());
  alglib::lsfitsetbc(state, lower, upper);

  alglib::lsfitsetcond(state, HILL_FIT_STEP_TOLERANCE, 0);
  alglib::lsfitfit(state, HillFunction);

  alglib::real_1d_array coeffs;
  alglib::lsfitresults(state, coeffs, report);

  std::vector<std::tuple<double, double>> parameterCIs(HILL_PARAMETER_COUNT);
  for (std::size_t i = 0; i < HILL_PARAMETER_COUNT; ++i) {
    parameterCIs[i] = {coeffs[i], report.covpar[i][i]};
  }

  auto Predictor = [coeffs, report](double x) -> std::tuple<double, double> {
    const double a = coeffs[0];
    const double b = coeffs[1];
    const double c = coeffs[2];
    const double d = coeffs[3];

    double u = std::pow(x / b, c);
    double w = std::pow(x / b, 1.0 / d);
    double v = std::pow(1.0 + w, c * d);
    double mean = a * u / v;

    double l = std::log(x / b);
    double log1pw = std::log1p(w);

    // Partial derivatives of log y with respect to theta.
    double dlogyDA = 1.0 / a;
    double dlogyDB = -(c / (1 + w)) / b;
    double dlogyDC = l - d * log1pw;
    double dlogyDD = -c * log1pw + c * w * l / (d * (1.0 + w));

    // grad y = y * grad log y.
    double grad[HILL_PARAMETER_COUNT] = {mean * dlogyDA, mean * dlogyDB, mean * dlogyDC, mean * dlogyDD};

    double varPred = 0.0;
    for (std::size_t i = 0; i < HILL_PARAMETER_COUNT; ++i) {
      for (std::size_t j = 0; j < HILL_PARAMETER_COUNT; ++j) {
        varPred += grad[i] * report.covpar[i][j] * grad[j];
      }
    }

    return {mean, std::max(0.0, varPred)};
  };

  return {Predictor, parameterCIs};
}

std::vector<double> DiscoverDirectChannelInfidelitiesWithDataOnDisk(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    double lowerBound,
    double upperBound,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance) {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      encodingScheme,
      noiseScheme,
      physicalMetric,
      simulatorIdentifier,
      decoderName,
      noisePlacement,
      decompositionApproximationTolerance);
  const auto experimentDir = DATA_PATH / experimentPath;
  return DiscoverDirectNoiseParametersAtPath(experimentDir, lowerBound, upperBound);
}
