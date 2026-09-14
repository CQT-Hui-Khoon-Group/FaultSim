////////////////////////////////////////////////////////////
/// @file CircuitDiagramSweep.cpp
/// @brief Saved-trial selection and seeded replay for circuit visualization.
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <execution>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>

#include "CircuitTrace.hpp"

////////////////////////////////////////////////////////////
/// @brief Selects at most limit stored records uniformly without replacement in one streaming pass.
/// Retains each record's seed and faults together; ReplayTrial validates its execution count.
////////////////////////////////////////////////////////////
static std::vector<TrialData> SampleDiagramRecords(
    const std::filesystem::path& file, bool rejected, std::size_t limit, std::mt19937_64& rng) {
  std::vector<TrialData> selected;
  if (!std::filesystem::exists(file) || limit == 0) {
    return selected;
  }
  std::ifstream input(file, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open circuit diagnostic data: " + file.string());
  }
  std::size_t count = 0;
  const auto retain = [&](TrialData configurations) {
    ++count;
    if (selected.size() < limit) {
      selected.push_back(std::move(configurations));
    } else {
      const auto index = std::uniform_int_distribution<std::size_t>(0, count - 1)(rng);
      if (index < limit) {
        selected[index] = std::move(configurations);
      }
    }
  };
  if (rejected) {
    std::vector<RejectedTrialData> batch;
    while (ReadCompressedRejectedConfigurationBatch(input, batch)) {
      for (auto& configuration : batch) {
        TrialData trial;
        trial.trialWeight = 0.0;
        trial.trialExpectation = 0.0;
        trial.randomSeed = configuration.randomSeed;
        trial.SetFaultConfiguration(configuration.faultConfiguration);
        retain(std::move(trial));
      }
    }
  } else {
    std::vector<TrialData> batch;
    while (ReadCompressedTrialDataBatch(input, batch)) {
      for (auto& record : batch) {
        if (record.trialFaultConfiguration.empty()) {
          record.trialFaultConfiguration.emplace_back();
        }
        retain(std::move(record));
      }
    }
  }
  return selected;
}

////////////////////////////////////////////////////////////
/// @brief Lists saved strengths and sampled strata, or the direct-backend record group.
////////////////////////////////////////////////////////////
static std::map<double, std::set<std::size_t>> DiagramStrata(
    const std::filesystem::path& directory, const std::string& backend) {
  std::map<double, std::set<std::size_t>> result;
  if (!std::filesystem::exists(directory)) {
    return result;
  }
  for (const auto& reference : std::filesystem::directory_iterator(directory)) {
    if (!reference.is_directory()) {
      continue;
    }
    std::size_t consumed = 0;
    double value;
    try {
      value = std::stod(reference.path().filename().string(), &consumed);
    } catch (const std::exception&) {
      continue;
    }
    if (consumed != reference.path().filename().string().size() || !std::isfinite(value) || value < 0) {
      continue;
    }
    if (backend != "StabilizerState") {
      const auto file = reference.path() / TrialStorageFile(backend, 0, "data.bin.zst");
      if (std::filesystem::exists(file) && std::filesystem::file_size(file) > 0) result[value].insert(0);
      continue;
    }
    for (const auto& file : std::filesystem::directory_iterator(reference.path())) {
      const auto name = file.path().filename().string();
      const auto separator = name.find('_');
      if (separator == std::string::npos || separator == 0 ||
          !std::all_of(name.begin(), name.begin() + separator, [](unsigned char c) { return std::isdigit(c); })) {
        continue;
      }
      if (name.substr(separator) != "_data.bin.zst" && name.substr(separator) != "_rejected_configurations.bin.zst") {
        continue;
      }
      if (file.is_regular_file() && file.file_size() > 0) {
        result[value].insert(std::stoull(name.substr(0, separator)));
      }
    }
  }
  return result;
}

void VisualizeCircuitDiagrams(
    const Configurator& cfg) {
  if (cfg.circuitVisualizationLimit == 0) {
    return;
  }
  const auto range = std::make_tuple(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
  std::set<std::array<std::string, 5>> uniqueJobs;
  for (const auto& parent : cfg.circuitConfigs) {
    for (const auto& noise : cfg.noises) {
      Noise probe(noise, range, cfg.physicalMetric, cfg.noisePlacement, cfg.decompositionApproximationTolerance);
      for (const auto& resolved : Circuit::ResolveCompositeCircuitConfigurations(parent, probe)) {
        for (const auto& circuit : Circuit::GetComponentCircuitConfigurations(resolved)) {
          for (const auto& parentEncoding : cfg.encodings) {
            for (const auto& encoding : Encoding::GetComponentEncodingSchemes(parentEncoding, circuit, range)) {
              for (const auto& decoder : cfg.decoders) {
                for (const auto& backend : cfg.simulators) uniqueJobs.insert({circuit, encoding, noise, decoder, backend});
              }
            }
          }
        }
      }
    }
  }
  std::vector<std::array<std::string, 5>> jobs;
  std::set<std::filesystem::path> experimentPaths;
  for (const auto& job : uniqueJobs) {
    const auto& [circuitConfig, encoding, noise, decoder, backend] = job;
    const auto path = Experiment::GetExperimentPath(circuitConfig, encoding, noise, cfg.physicalMetric, backend, decoder, cfg.noisePlacement, cfg.decompositionApproximationTolerance);
    if (experimentPaths.insert(path).second) {
      jobs.push_back(job);
    }
  }
  std::vector<std::string> failures(jobs.size());
  std::vector<std::size_t> rendered(jobs.size(), 0);
  std::vector<std::size_t> indices(jobs.size());
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  const auto invocation = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  // Contexts may share regenerable resource caches. Rendering and diagnostic execution remain parallel.
  std::mutex setupMutex;
  const auto execute = [&](std::size_t index) {
    const auto& [circuitConfig, encoding, noiseScheme, decoder, backend] = jobs[index];
    try {
      const auto experimentPath = Experiment::GetExperimentPath(circuitConfig, encoding, noiseScheme, cfg.physicalMetric, backend, decoder, cfg.noisePlacement, cfg.decompositionApproximationTolerance);
      const auto strata = DiagramStrata(DATA_PATH / experimentPath, backend);
      if (strata.empty()) {
        return;
      }
      std::unique_ptr<Circuit> ownedCircuit;
      {
        std::lock_guard lock(setupMutex);
        ownedCircuit = std::make_unique<Circuit>(circuitConfig, noiseScheme, range, cfg.physicalMetric, encoding, std::vector<std::string>{decoder}, backend, cfg.quickSimulation, cfg.noisePlacement, cfg.decompositionApproximationTolerance);
        ownedCircuit->operator()().encoding().LoadReplaySetup(
            DATA_PATH / experimentPath / "ReplaySetup", ownedCircuit->operator()().noise, backend);
        ownedCircuit->operator()().noise.localization().Initialize(
            ownedCircuit->operator()().encoding, ownedCircuit->operator()().noise);
        ownedCircuit->operator()().decoding.Initialize(
            ownedCircuit->operator()().encoding, ownedCircuit->operator()().noise,
            ownedCircuit->operator()().GetCircuitIdentifier());
      }
      auto& circuit = *ownedCircuit;
      std::vector<double> available;
      for (const auto& [reference, counts] : strata) {
        (void)counts;
        available.push_back(reference);
      }
      std::vector<double> references;
      if (cfg.useRejectionSampling && backend == "StabilizerState") {
        references = circuit().noise.localization().GetStoredNoiseReferencesCoveringRange(
            circuit().GetCircuitIdentifier(true), circuit().noise, circuit().encoding, available, cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.minimumRejectionAcceptance);
      } else {
        for (const auto reference : available) {
          if (reference >= cfg.minPhysicalMetric && reference <= cfg.maxPhysicalMetric) {
            references.push_back(reference);
          }
        }
      }
      std::mt19937_64 rng(std::random_device{}());
      const auto description = circuit().encoding().DescribeCircuit(circuitConfig, circuit().noise, backend);
      for (const auto reference : references) {
        const auto availableIt = std::find_if(strata.begin(), strata.end(), [&](const auto& item) {
          return ToScientificString(item.first) == ToScientificString(reference);
        });
        if (availableIt == strata.end()) {
          continue;
        }
        for (const auto count : availableIt->second) {
          if (backend == "StabilizerState" && cfg.useFaultCountRange && (count < cfg.minFaultCount || count > cfg.maxFaultCount)) {
            continue;
          }
          {
            std::lock_guard lock(setupMutex);
            circuit().noise.localization().UpdateNoiseParameter(reference, count);
            circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
            circuit().decoding.RefreshDecoderWeights(circuit().encoding, circuit().noise, circuit().GetCircuitIdentifier());
          }
          const auto inputDirectory = DATA_PATH / experimentPath / ToScientificString(reference);
          const auto outputDirectory = RESULTS_PATH / "Visualizations" / "CircuitDiagrams" / experimentPath /
              ToScientificString(reference) / (backend == "StabilizerState" ? "k_" + std::to_string(count) : "Direct") / invocation;
          RenderConceptualCircuit(description, outputDirectory / "Conceptual", cfg.darkMode);
          for (const bool rejected : {false, true}) {
            const std::string source = rejected ? "RejectedSource" : "AcceptedSource";
            const auto samples = SampleDiagramRecords(inputDirectory / TrialStorageFile(backend, count, rejected ? "rejected_configurations.bin.zst" : "data.bin.zst"), rejected, cfg.circuitVisualizationLimit, rng);
            for (std::size_t sample = 0; sample < samples.size(); ++sample) {
              auto trace = circuit().encoding().ReplayTrial(circuitConfig, samples[sample],
                  circuit().noise, circuit().decoding, backend);
              if (trace.accepted == rejected) {
                throw std::runtime_error("Replay acceptance differs from the saved source record.");
              }
              if (!rejected) {
                const auto key = Decoding::ConstructDecoderIdentifier(decoder);
                if (!trace.expectations.contains(key) ||
                    std::abs(trace.expectations.at(key) - samples[sample].trialExpectation) > 1e-10) {
                  throw std::runtime_error("Replay contribution differs from the saved trial.");
                }
              }
              const auto destination = outputDirectory / source / ("record_" + std::to_string(sample));
              RenderCircuitTrace(description, trace, destination, 1, 1, source,
                  cfg.plotExtension, cfg.darkMode);
              ++rendered[index];
            }
          }
        }
      }
    } catch (const std::exception& error) {
      failures[index] = circuitConfig + " | " + encoding + " | " + noiseScheme + " | " + decoder + ": " + error.what();
    }
  };
  if (cfg.parallel) {
    std::for_each(std::execution::par, indices.begin(), indices.end(), execute);
  } else {
    std::for_each(indices.begin(), indices.end(), execute);
  }
  std::size_t failureCount = 0;
  for (const auto& failure : failures) {
    if (!failure.empty()) {
      std::cerr << failure << '\n';
      ++failureCount;
    }
  }
  if (failureCount) {
    throw std::runtime_error("CircuitDiagrams failed for " + std::to_string(failureCount) + " experiment contexts.");
  }
  const auto total = std::accumulate(rendered.begin(), rendered.end(), std::size_t{0});
  if (total == 0) {
    throw std::runtime_error("CircuitDiagrams: no saved records matched the requested contexts and ranges.");
  }
  if (!Quiet()) {
    std::cout << "CircuitDiagrams: " << total << " saved trial replays rendered.\n";
  }
}
