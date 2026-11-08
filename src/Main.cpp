////////////////////////////////////////////////////////////
/// @file Main.cpp
/// @brief Program entry point and orchestration for FaultSim Clifford-circuit simulation.
///
/// This file contains the main function, which serves as the entry point for the FaultSim
/// simulation program. The main function orchestrates the configured workflow including
/// configuration initialization, simulation execution, result collation, data visualization,
/// and program termination with top-level exception handling.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Main.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulation.hpp>
#include <Simulation/Utility/DataIO.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Utility/Strings.hpp>
#include <Simulation/Visualization/Visualization.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <thread>
#include <unordered_set>

void Welcome(const Configurator& cfg) {
  if (!Quiet()) {
    std::cout << "\nWelcome to FaultSim! A general-purpose simulator for noisy Clifford circuits, with specialized "
                 "support for fault-tolerance protocols.\n"
              << "The configuration file, \"" << cfg.configFile << "\", was successfully loaded.\n\n"
              << "We will now be running the designated procedures.\n\n";
  }
}

void Simulate(const Configurator& cfg) {
  if (cfg.simulate) {
    std::map<std::pair<std::string, std::string>, std::vector<std::string>> decoderSelections;
    if (!Quiet()) {
      std::cout << "Simulations will now commence...\n\n"
                << "Convergence Threshold: \t" << cfg.convergenceThreshold << "\n"
                << "Batch Size: \t\t" << cfg.batchSize << "\n"
                << "Number of CPU Cores: \t";
      if (cfg.parallel) {
        std::cout << UsableCoreCount() << "\n";
      } else {
        std::cout << "1\n";
      }

      const auto physicalMetricPoints = GenerateRange(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
      const auto formattedPhysicalMetricPoints = FormatLogGroupedPointColumns(physicalMetricPoints);
      std::cout << "\nPhysical Metric Range:\n";
      if (!formattedPhysicalMetricPoints.empty()) {
        std::cout << formattedPhysicalMetricPoints << "\n";
      }
      std::cout << "\n";
    }
    for (const auto& simulatorIdentifier : cfg.simulators) {
      for (const auto& noise : cfg.noises) {
        const auto noiseRange = std::make_tuple(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
        Noise noiseProbe(
            noise, noiseRange, cfg.physicalMetric, cfg.noisePlacement, cfg.decompositionApproximationTolerance);
        for (const auto& circuitConfig : cfg.circuitConfigs) {
          const auto resolvedCircuitConfigs = Circuit::ResolveCompositeCircuitConfigurations(circuitConfig, noiseProbe);
          for (const auto& resolvedCircuitConfig : resolvedCircuitConfigs) {
            std::unordered_set<std::string> simulatedEncodingIdentifiers;
            for (const auto& rawEncoding : cfg.encodings) {
              const auto componentEncodings =
                  Encoding::GetComponentEncodingSchemes(rawEncoding, resolvedCircuitConfig, noiseRange);
              for (const auto& encoding : componentEncodings) {
                if (!simulatedEncodingIdentifiers.insert(encoding).second) {
                  continue;
                }
                const auto key = std::make_pair(Encoding::ConstructEncodingIdentifier(encoding), simulatorIdentifier);
                auto selection = decoderSelections.find(key);
                if (selection == decoderSelections.end()) {
                  Encoding probe(encoding, simulatorIdentifier);
                  selection =
                      decoderSelections.emplace(key, Encoding::FilterSupportedDecoders(probe(), cfg.decoders, true))
                          .first;
                }
                const auto& decoders = selection->second;
                if (decoders.empty()) {
                  continue;
                }
                if (!Quiet()) {
                  std::cout << "Simulation Parameters:\n"
                            << "\tSimulator: " << simulatorIdentifier << "\n"
                            << "\tCircuit: " << resolvedCircuitConfig << "\n"
                            << "\tEncoding: " << encoding << "\n"
                            << "\tNoise: " << noise << "\n"
                            << "\tNoise Placement: " << NoisePlacementToString(cfg.noisePlacement) << "\n"
                            << "\tPhysical Metric: " << cfg.physicalMetric << "\n"
                            << "\tDecoder" << ((decoders.size() > 1) ? "s" : "") << ": ";
                  for (std::size_t d = 0; d + 1 < decoders.size(); ++d) {
                    std::cout << decoders[d] << ", ";
                  }
                  std::cout << decoders.back() << "\n";
                }

                if (simulatorIdentifier == "StabilizerState") {
                  FaultSimulation(
                      resolvedCircuitConfig,
                      encoding,
                      noise,
                      noiseRange,
                      cfg.physicalMetric,
                      decoders,
                      simulatorIdentifier,
                      cfg.batchSize,
                      cfg.convergenceThreshold,
                      cfg.confidenceLevel,
                      cfg.estimators,
                      cfg.parallel,
                      cfg.quickSimulation,
                      cfg.useRejectionSampling,
                      cfg.minimumRejectionAcceptance,
                      cfg.interpolateFaultCounts,
                      cfg.useFaultCountRange,
                      cfg.minFaultCount,
                      cfg.maxFaultCount,
                      cfg.noisePlacement,
                      cfg.decompositionApproximationTolerance,
                      cfg.maxWorkers);
                } else {
                  DirectSimulation(
                      resolvedCircuitConfig,
                      encoding,
                      noise,
                      noiseRange,
                      cfg.physicalMetric,
                      decoders,
                      simulatorIdentifier,
                      cfg.batchSize,
                      cfg.convergenceThreshold,
                      cfg.confidenceLevel,
                      cfg.estimators,
                      cfg.parallel,
                      cfg.noisePlacement,
                      cfg.decompositionApproximationTolerance,
                      cfg.maxWorkers);
                }

                if (!Quiet()) {
                  std::cout << "\n";
                }
              }
            }
          }
        }
      }
    }
    if (!Quiet()) {
      std::cout << "The simulations have completed!\n\n";
    }
  }
}

void Collate(const Configurator& cfg) {
  if (!cfg.sweepFactors.empty() &&
      std::all_of(cfg.sweepFactors.begin(), cfg.sweepFactors.end(), [](const auto& factor) {
        return ParseParameterizedIdentifier(factor).first == "CircuitDiagrams";
      })) {
    return;
  }
  if (cfg.collate) {
    CompletedCollations completedCollations;
    if (!Quiet()) {
      std::cout << "The data will now be collated to obtain averages and confidence interval metrics for the "
                   "designated simulation parameters.\n\n";
    }
    for (const auto& simulatorIdentifier : cfg.simulators) {
      for (const auto& encoding : cfg.encodings) {
        for (const auto& noise : cfg.noises) {
          for (const auto& circuitConfig : cfg.circuitConfigs) {
            auto decoders = cfg.decoders;
            for (const auto& component : Circuit::GetComponentCircuitConfigurations(circuitConfig)) {
              for (const auto& concrete : Encoding::GetComponentEncodingSchemes(
                       encoding, component, {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution})) {
                Encoding probe(concrete, simulatorIdentifier);
                decoders = Encoding::FilterSupportedDecoders(probe(), decoders);
              }
            }
            for (const auto& decoder : decoders) {
              try {
                Collation(
                    circuitConfig,
                    encoding,
                    noise,
                    {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution},
                    cfg.physicalMetric,
                    simulatorIdentifier,
                    decoder,
                    cfg.confidenceLevel,
                    cfg.quickSimulation,
                    cfg.curveFittingMode,
                    cfg.estimators,
                    cfg.plotExtension,
                    cfg.batchSize,
                    cfg.useRejectionSampling,
                    cfg.minimumRejectionAcceptance,
                    cfg.interpolateFaultCounts,
                    cfg.useFaultCountRange,
                    cfg.minFaultCount,
                    cfg.maxFaultCount,
                    cfg.forceCollation,
                    cfg.noisePlacement,
                    cfg.decompositionApproximationTolerance,
                    cfg.convergenceThreshold,
                    &completedCollations);
              } catch (const std::exception& e) {
                std::cerr << "\r\033[K\033[1A\033[2KERROR: Could not collate data for this configuration!\n"
                          << "\t" << e.what() << "\n\n";
              }
            }
          }
        }
      }
    }
    if (!Quiet()) {
      std::cout << "The data has been collated! You can find the results in the \"" << cfg.resultsDir
                << "\" directory.\n\n";
    }
  }
}

void Visualize(const Configurator& cfg) {
  if (cfg.visualize) {
    if (!Quiet()) {
      std::cout << "The collated data will now be visualized...\n\n";
    }
    Visualization(cfg);
    if (!Quiet()) {
      std::cout << "\nVisualization of the data has been completed! You may find the output figure in the \""
                << cfg.resultsDir << "\" directory.\n\n";
    }
  }
}

void Conclude() {
  if (!Quiet()) {
    std::cout << "Thank you for using FaultSim!\n\n";
  }
}

////////////////////////////////////////////////////////////
/// @brief Entry point for the FaultSim command-line application.
///
/// @param argc Argument count supplied by the shell.
/// @param argv Argument vector supplied by the shell.
/// @return Failure if an exception reaches this handler; success otherwise. Per-configuration
///         collation errors are handled within Collate() and do not change this exit code.
////////////////////////////////////////////////////////////
int main(int argc, char** argv) {
  try {
    Configurator cfg(argc, argv);
    EncodingBase::SetMaximumAttemptsPerTrial(cfg.maxAttemptsPerTrial);
    Welcome(cfg);
    Simulate(cfg);
    Collate(cfg);
    Visualize(cfg);
    Conclude();
  } catch (const std::exception& e) {
    std::cerr << "EXCEPTION:\n" << e.what() << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
