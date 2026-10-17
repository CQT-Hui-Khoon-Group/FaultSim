////////////////////////////////////////////////////////////
/// @file CliNR.cpp
/// @brief Implementation of the CliNR (Clifford Noise Reduction) encoding scheme.
///
/// This file implements FaultSim's CliNR variant, inspired by the protocol in
/// "Low-cost noise reduction for Clifford circuits" by Delfosse and Tham.
/// It provides noise reduction for Clifford circuits using gate teleportation and
/// random stabilizer measurements, with project-specific parameter-selection rules.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CliNR.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Utility/Serialization.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <nlopt.hpp>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

CliNR::CliNR(const std::string& encodingArgs, const std::string& simulatorIdentifier)
    : EncodingBase(
          ConstructParameterizedIdentifier("CliNR", NormalizeArgumentFormat(encodingArgs)),
          simulatorIdentifier) {
  supportedDecoderIdentifiers = {NATIVE_DECODER_IDENTIFIER};
  const auto [numSubcircuitsArg, stabilizerSetIndexArg] = ParseResolvedAttributes(encodingArgs);
  numSubcircuits = numSubcircuitsArg;
  stabilizerSetIndex = stabilizerSetIndexArg;
}

std::function<double(std::size_t)> CliNR::GetAcceptancePredictor(
    const std::string& encodingArgs,
    const std::string& circuitConfig,
    const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount) {
  ParseResolvedAttributes(encodingArgs);
  Circuit::GetLogicalQubitAndGateCount(circuitConfig);
  std::map<std::size_t, double> successes;
  for (const auto& [k, s] : successesByFaultCount)
    if (!std::isfinite(s) || s < 0 || !successes.emplace(k, s).second)
      throw std::invalid_argument("CliNR acceptance: invalid or duplicate accepted counts");
  std::vector<std::array<double, 3>> rows;
  std::set<std::size_t> seen;
  double total = 0, accepted = 0, maximum = 1;
  for (const auto& [k, n] : trialsByFaultCount) {
    if (!seen.insert(k).second || !successes.contains(k) || !std::isfinite(n) || n < successes.at(k))
      throw std::invalid_argument("CliNR acceptance: inconsistent proposal counts");
    const double s = successes.at(k);
    if (k == 0 && s != n)
      throw std::invalid_argument("CliNR acceptance: zero-fault proposals must be accepted");
    if (k && n > 0) {
      rows.push_back({static_cast<double>(k), s, n});
      maximum = std::max(maximum, static_cast<double>(k));
      total += n;
      accepted += s;
    }
  }
  if (seen.size() != successes.size() || rows.empty())
    throw std::invalid_argument("CliNR acceptance: missing positive-fault observations");
  if (accepted == total || accepted == 0)
    return [allAccepted = (accepted == total)](std::size_t k) { return k == 0 || allAccepted ? 1.0 : 0.0; };
  // Normalize coordinates and counts so optimization is insensitive to circuit or batch size.
  for (auto& row : rows) {
    row[0] /= maximum;
    row[1] /= total;
    row[2] /= total;
  }
  const auto objective = [](const std::vector<double>& p, std::vector<double>&, void* context) {
    const auto& observations = *static_cast<const std::vector<std::array<double, 3>>*>(context);
    double loss = 0;
    for (const auto& [k, s, n] : observations) {
      const double q = std::clamp(p[0] + (1 - p[0]) * std::exp(-std::pow(k / std::exp(p[1]), p[2])), 1e-15, 1 - 1e-15);
      loss -= s * std::log(q) + (n - s) * std::log1p(-q);
    }
    return loss;
  };
  std::vector<double> best;
  double bestLoss = std::numeric_limits<double>::infinity();
  for (double floor : {0.0, 0.5 * accepted / total})
    for (double shape : {0.5, 1.0, 2.0}) {
      std::vector<double> parameters{floor, -1.0, shape};
      nlopt::opt optimizer(nlopt::LN_NELDERMEAD, 3);
      optimizer.set_lower_bounds({0.0, -12.0, 0.1});
      optimizer.set_upper_bounds({1.0, 12.0, 5.0});
      optimizer.set_min_objective(objective, &rows);
      optimizer.set_xtol_rel(1e-8);
      optimizer.set_maxeval(2000);
      double loss;
      optimizer.optimize(parameters, loss);
      if (loss < bestLoss) {
        bestLoss = loss;
        best = parameters;
      }
    }
  return [floor = best[0], scale = maximum * std::exp(best[1]), shape = best[2]](std::size_t k) {
    return k == 0 ? 1.0 : floor + (1 - floor) * std::exp(-std::pow(static_cast<double>(k) / scale, shape));
  };
}

std::string CliNR::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const auto [left, right] = SplitStringFirstDelimiter(encodingArgs, '|');
  (void)left;
  if (!right.empty() && right.find(':') == std::string::npos) {
    const auto [numSubcircuitsArg, stabilizerSetIndexArg] = ParseResolvedAttributes(encodingArgs);
    return std::to_string(numSubcircuitsArg) + "|" + std::to_string(stabilizerSetIndexArg);
  }

  const auto [gateOverheadArg, stabilizerSetArg] = ParseAttributes(encodingArgs);
  std::string normalizedArgs = ToFixedPrecisionString(gateOverheadArg);
  normalizedArgs += "|" + std::to_string(stabilizerSetArg.front()) + ":" + std::to_string(stabilizerSetArg.back());
  return normalizedArgs;
}

std::vector<std::string> CliNR::GetComponentEncodingSchemes(
    const std::string& encodingArgs,
    const std::size_t numLogicalQubits,
    const std::size_t gateCount,
    const std::tuple<double, double, std::size_t>& noiseRange) {
  const auto [left, right] = SplitStringFirstDelimiter(encodingArgs, '|');
  (void)left;
  if (!right.empty() && right.find(':') == std::string::npos) {
    const auto [numSubcircuitsArg, stabilizerSetIndexArg] = ParseResolvedAttributes(encodingArgs);
    return {ConstructParameterizedIdentifier(
        "CliNR", std::to_string(numSubcircuitsArg) + "|" + std::to_string(stabilizerSetIndexArg))};
  }

  const auto [gateOverhead, stabilizerSetIndices] = ParseAttributes(encodingArgs);
  const auto [minimumPhysicalMetricValue, maximumPhysicalMetricValue, resolution] = noiseRange;
  (void)resolution;
  const std::size_t firstEndpointNumSubcircuits =
      CalculateNumSubcircuits(gateOverhead, numLogicalQubits, gateCount, minimumPhysicalMetricValue);
  const std::size_t secondEndpointNumSubcircuits =
      CalculateNumSubcircuits(gateOverhead, numLogicalQubits, gateCount, maximumPhysicalMetricValue);
  const std::size_t minimumNumSubcircuits = std::min(firstEndpointNumSubcircuits, secondEndpointNumSubcircuits);
  const std::size_t maximumNumSubcircuits = std::max(firstEndpointNumSubcircuits, secondEndpointNumSubcircuits);

  std::vector<std::string> componentEncodingSchemes;
  for (std::size_t numSubcircuitsArg = minimumNumSubcircuits;; ++numSubcircuitsArg) {
    for (const std::size_t stabilizerSetIndexArg : stabilizerSetIndices) {
      componentEncodingSchemes.push_back(ConstructParameterizedIdentifier(
          "CliNR", std::to_string(numSubcircuitsArg) + "|" + std::to_string(stabilizerSetIndexArg)));
    }
    if (numSubcircuitsArg == maximumNumSubcircuits) {
      break;
    }
  }
  return componentEncodingSchemes;
}

std::size_t CliNR::CalculateNumSubcircuits(
    const double gateOverhead,
    const std::size_t numLogicalQubits,
    const std::size_t gateCount,
    const double physicalMetricValue) {
  if (!std::isfinite(gateOverhead) || gateOverhead <= 0.0) {
    throw std::invalid_argument("CliNR::CalculateNumSubcircuits: gate overhead must be positive");
  }
  if (numLogicalQubits == 0) {
    throw std::invalid_argument("CliNR::CalculateNumSubcircuits: logical qubit count must be positive");
  }
  if (!std::isfinite(physicalMetricValue) || physicalMetricValue < 0.0) {
    throw std::invalid_argument("CliNR::CalculateNumSubcircuits: physical metric value must be nonnegative");
  }

  const double estimatedNumSubcircuits =
      physicalMetricValue * numLogicalQubits * gateCount / (CLI_NR_NUMERICALLY_DERIVED_SUBCIRCUIT_SCALE * gateOverhead);
  if (!std::isfinite(estimatedNumSubcircuits) || estimatedNumSubcircuits > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("CliNR::CalculateNumSubcircuits: calculated subcircuit count is too large");
  }
  const std::size_t roundedNumSubcircuits = std::ceil(estimatedNumSubcircuits);
  return std::max(std::size_t{1}, roundedNumSubcircuits);
}

bool CliNR::CheckRejectionSupport() {
  return true;
}

std::pair<double, std::vector<std::size_t>> CliNR::ParseAttributes(const std::string& encodingArgs) {
  const auto [left, right] = SplitStringFirstDelimiter(encodingArgs, '|');
  if (left.empty() && right.empty()) {
    throw std::invalid_argument("CliNR::ParseAttributes: empty configuration");
  }
  const double g = ParsePositiveFloatingPoint(left, "CliNR::ParseAttributes gate overhead");

  std::vector<std::size_t> sets;
  if (right.empty()) {
    sets.reserve(NUM_RAND_STABILIZER_SETS);
    for (std::size_t k = 1; k <= NUM_RAND_STABILIZER_SETS; k++) {
      sets.push_back(k);
    }
    return {g, std::move(sets)};
  }

  if (right.find(':') == std::string::npos) {
    throw std::invalid_argument(
        "CliNR::ParseAttributes: parent stabilizer sets require an inclusive range: " + encodingArgs);
  }

  const auto [aStr, bStr] = SplitStringFirstDelimiter(right, ':');
  if (aStr.empty() || bStr.empty() || bStr.find(':') != std::string::npos) {
    throw std::invalid_argument("CliNR::ParseAttributes: invalid stabilizer set range: " + encodingArgs);
  }
  const std::size_t a = ParsePositiveSize(aStr, "CliNR::ParseAttributes stabilizer set range start");
  const std::size_t b = ParsePositiveSize(bStr, "CliNR::ParseAttributes stabilizer set range end");
  if (a > b) {
    throw std::invalid_argument("CliNR::ParseAttributes: empty stabilizer set range: " + encodingArgs);
  }
  sets.reserve(b - a + 1);
  for (std::size_t k = a;; k++) {
    sets.push_back(k);
    if (k == b) {
      break;
    }
  }
  return {g, std::move(sets)};
}

std::pair<std::size_t, std::size_t> CliNR::ParseResolvedAttributes(const std::string& encodingArgs) {
  const auto [numSubcircuitsText, stabilizerSetText] = SplitStringFirstDelimiter(encodingArgs, '|');
  if (numSubcircuitsText.empty() || stabilizerSetText.empty() || stabilizerSetText.find(':') != std::string::npos) {
    throw std::invalid_argument("CliNR::ParseResolvedAttributes: expected concrete CliNR(t|i): " + encodingArgs);
  }

  const double parsedNumSubcircuits =
      ParsePositiveFloatingPoint(numSubcircuitsText, "CliNR::ParseResolvedAttributes subcircuit count");
  if (std::floor(parsedNumSubcircuits) != parsedNumSubcircuits ||
      parsedNumSubcircuits > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument(
        "CliNR::ParseResolvedAttributes: subcircuit count must be a positive integer: " + numSubcircuitsText);
  }

  return {
      static_cast<std::size_t>(parsedNumSubcircuits),
      ParsePositiveSize(stabilizerSetText, "CliNR::ParseResolvedAttributes stabilizer set index")};
}

std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> CliNR::DecodeLogicalRegister(
    const std::vector<QubitCoordinates>& logicalQubits,
    const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>& measurementRegister) {
  std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> logicalMeasurementRegister;
  logicalMeasurementRegister.reserve(logicalQubits.size());
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    QubitCoordinates block0Qubit = logicalQubit;
    block0Qubit.push_back(0);
    const auto outcomeIt = measurementRegister.find(block0Qubit);
    if (outcomeIt != measurementRegister.end()) {
      logicalMeasurementRegister.emplace(logicalQubit, outcomeIt->second);
    }
  }
  return logicalMeasurementRegister;
}

PauliOperator CliNR::EncodeObservable(const PauliOperator& observable) const {
  PauliOperator encodedPauli{false, {}};
  for (const auto& [logicalQubit, letter] : observable.second) {
    QubitCoordinates block0Qubit = logicalQubit;
    block0Qubit.push_back(0);
    encodedPauli = MultiplyPauliOperators(encodedPauli, PauliOperator{false, {{block0Qubit, letter}}});
  }
  return encodedPauli;
}

std::vector<std::vector<double>> CliNR::AggregateData(
    const std::string& encodingArgs,
    const std::string& circuitConfig,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentEncodingResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel) {
  if (componentEncodingResults.empty()) {
    throw std::invalid_argument("CliNR::AggregateData: no component results");
  }

  const auto [gateOverhead, requestedStabilizerSetIndices] = ParseAttributes(encodingArgs);
  const std::set<std::size_t> requestedStabilizerSets(
      requestedStabilizerSetIndices.begin(), requestedStabilizerSetIndices.end());
  const auto [numLogicalQubits, gateCount] = Circuit::GetLogicalQubitAndGateCount(circuitConfig);

  std::map<std::size_t, std::unordered_map<std::string, std::vector<std::vector<double>>>> componentResultsByNumSubcircuits;
  std::map<std::size_t, std::set<std::size_t>> observedStabilizerSetsByNumSubcircuits;
  for (const auto& [componentEncoding, componentResults] : componentEncodingResults) {
    const auto [componentType, componentArgs] = ParseParameterizedIdentifier(componentEncoding);
    if (componentType != "CliNR") {
      throw std::invalid_argument("CliNR::AggregateData: unexpected component encoding: " + componentEncoding);
    }
    const auto [numSubcircuitsArg, stabilizerSetIndexArg] = ParseResolvedAttributes(componentArgs);
    if (!requestedStabilizerSets.contains(stabilizerSetIndexArg)) {
      throw std::invalid_argument(
          "CliNR::AggregateData: unexpected stabilizer-set index in component: " + componentEncoding);
    }
    if (!observedStabilizerSetsByNumSubcircuits[numSubcircuitsArg].insert(stabilizerSetIndexArg).second) {
      throw std::invalid_argument("CliNR::AggregateData: duplicate concrete component: " + componentEncoding);
    }
    componentResultsByNumSubcircuits[numSubcircuitsArg].emplace(componentEncoding, componentResults);
  }

  std::map<std::size_t, std::vector<std::vector<double>>> averagedResultsByNumSubcircuits;
  for (const auto& [numSubcircuitsArg, componentResultsForNumSubcircuits] : componentResultsByNumSubcircuits) {
    if (observedStabilizerSetsByNumSubcircuits.at(numSubcircuitsArg) != requestedStabilizerSets) {
      throw std::invalid_argument(
          "CliNR::AggregateData: missing stabilizer-set component for t=" + std::to_string(numSubcircuitsArg));
    }
    averagedResultsByNumSubcircuits.emplace(
        numSubcircuitsArg,
        UniformAverageKeyedDataVectors(componentResultsForNumSubcircuits, uncertaintyColumns, confidenceLevel));
  }

  const auto& referenceResults = averagedResultsByNumSubcircuits.begin()->second;
  if (referenceResults.empty() || referenceResults.front().empty()) {
    throw std::invalid_argument("CliNR::AggregateData: empty component result matrix");
  }
  const std::size_t numColumns = referenceResults.size();
  const std::size_t numRows = referenceResults.front().size();
  std::set<double> physicalMetricValues;
  for (const double physicalMetricValue : referenceResults.front()) {
    if (!physicalMetricValues.insert(physicalMetricValue).second) {
      throw std::invalid_argument("CliNR::AggregateData: duplicate physical-metric row");
    }
  }
  for (const auto& [numSubcircuitsArg, averagedResults] : averagedResultsByNumSubcircuits) {
    (void)numSubcircuitsArg;
    if (averagedResults.size() != numColumns) {
      throw std::invalid_argument("CliNR::AggregateData: incompatible component result columns");
    }
    for (const auto& column : averagedResults) {
      if (column.size() != numRows) {
        throw std::invalid_argument("CliNR::AggregateData: incompatible component result rows");
      }
    }
    if (averagedResults.front() != referenceResults.front()) {
      throw std::invalid_argument("CliNR::AggregateData: mismatched physical-metric values");
    }
  }

  std::vector<std::size_t> selectedNumSubcircuits;
  selectedNumSubcircuits.reserve(numRows);
  std::size_t minimumRequiredNumSubcircuits = std::numeric_limits<std::size_t>::max();
  std::size_t maximumRequiredNumSubcircuits = 0;
  for (const double physicalMetricValue : referenceResults.front()) {
    const std::size_t numSubcircuitsArg =
        CalculateNumSubcircuits(gateOverhead, numLogicalQubits, gateCount, physicalMetricValue);
    selectedNumSubcircuits.push_back(numSubcircuitsArg);
    minimumRequiredNumSubcircuits = std::min(minimumRequiredNumSubcircuits, numSubcircuitsArg);
    maximumRequiredNumSubcircuits = std::max(maximumRequiredNumSubcircuits, numSubcircuitsArg);
  }

  for (std::size_t numSubcircuitsArg = minimumRequiredNumSubcircuits;; ++numSubcircuitsArg) {
    if (!averagedResultsByNumSubcircuits.contains(numSubcircuitsArg)) {
      throw std::invalid_argument("CliNR::AggregateData: missing required t=" + std::to_string(numSubcircuitsArg));
    }
    if (numSubcircuitsArg == maximumRequiredNumSubcircuits) {
      break;
    }
  }
  if (averagedResultsByNumSubcircuits.begin()->first != minimumRequiredNumSubcircuits ||
      averagedResultsByNumSubcircuits.rbegin()->first != maximumRequiredNumSubcircuits) {
    throw std::invalid_argument("CliNR::AggregateData: component subcircuit count is outside the required range");
  }

  std::vector<std::vector<double>> parentResults(numColumns);
  for (auto& column : parentResults) {
    column.reserve(numRows);
  }
  for (std::size_t rowIndex = 0; rowIndex < numRows; ++rowIndex) {
    const auto& selectedResults = averagedResultsByNumSubcircuits.at(selectedNumSubcircuits[rowIndex]);
    for (std::size_t columnIndex = 0; columnIndex < numColumns; ++columnIndex) {
      parentResults[columnIndex].push_back(selectedResults[columnIndex][rowIndex]);
    }
  }
  return parentResults;
}

void CliNR::Initialize(
    const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>>& initializationObservableConfigs,
    Noise& noise,
    const bool noisyLogicalInitialization,
    const bool noisyLogicalObservables,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> declaredLogicalQubitCount) {
  if (circuitLayouts.size() != 1) {
    throw std::invalid_argument("CliNR::Initialize: exactly one logical circuit layout is required.");
  }
  EncodingBase::Initialize(
      circuitLayouts,
      initializationObservableConfigs,
      noise,
      noisyLogicalInitialization,
      noisyLogicalObservables,
      simulatorIdentifier,
      declaredLogicalQubitCount);
}

std::vector<const CircuitLayout*> CliNR::GetPreparationAuxiliaryCircuits() const {
  return {&encodedSwapCircuit};
}

CircuitDiagramDescription CliNR::DescribeCircuit(
    const std::string& circuitConfig,
    Noise& noise,
    const std::string& simulatorIdentifier) const {
  auto description = EncodingBase::DescribeCircuit(circuitConfig, noise, simulatorIdentifier);
  std::uint64_t cycle = 0;
  std::uint64_t noisyCycle = 0;
  const auto append = [&](const CircuitLayout& layout, bool ideal) {
    for (const auto& instruction : layout) {
      if (!ideal) {
        description.noisyCyclePositions[noisyCycle++] = cycle;
      }
      for (const auto& [label, qubits] : instruction) {
        description.conceptualOperations.push_back({cycle, label, qubits, ideal, 0});
      }
      ++cycle;
    }
  };
  std::size_t batch = 0;
  if (noisyInitalization) {
    append(encodedCircuit.at(batch++).at(0), false);
  }
  for (std::size_t subcircuit = 0; subcircuit < numSubcircuits; ++subcircuit) {
    for (std::size_t step = 0; step < 4; ++step) {
      append(encodedCircuit.at(batch++).at(0), false);
      if (step == 2 && cycle > 0) {
        description.conceptualConditions[cycle - 1] =
            "Checks match ideal signs: continue; otherwise reject and restart this initialization.";
      }
    }
    std::set<QubitCoordinates> targets;
    for (const auto& [z, x] : propagatedTeleportCorrectionPaulis.at(subcircuit)) {
      for (const auto& [q, letter] : z.second) {
        (void)letter;
        targets.insert(q);
      }
      for (const auto& [q, letter] : x.second) {
        (void)letter;
        targets.insert(q);
      }
    }
    description.conceptualOperations.push_back({cycle++, "Q(m)", {targets.begin(), targets.end()}, true, 0});
    append(encodedSwapCircuit, true);
  }
  if (noisyObservables) {
    append(encodedCircuit.back().at(0), false);
  }
  return description;
}

EncodingRunResult CliNR::Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier) {
  return RunImpl<false>(noise, decoding, simulatorIdentifier, nullptr);
}

double CliNR::ConditionalReadout(
    const StabilizerState& state,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) const {
  const auto& acceptance = state.GetOutcomeAnalysis()->acceptance;
  auto joint = acceptance;
  if (observable.second.empty()) {
    for (auto qubit : logicalQubits) {
      const auto found = initialization.find(qubit);
      const bool negative = (found != initialization.end() && !found->second.second);
      qubit.push_back(0);
      joint.Require(state.RegisteredSymbolicOutcome(state.GetMeasurementRegister().rbegin()->first, qubit), negative);
    }
  } else {
    AffineBit parity;
    for (const auto& [qubit, basis] : observable.second) {
      (void)basis;
      auto physical = qubit;
      physical.push_back(0);
      parity ^= state.RegisteredSymbolicOutcome(state.GetMeasurementRegister().rbegin()->first, physical);
    }
    joint.Require(parity, observable.first);
  }
  return joint.ProbabilityGiven(acceptance);
}

CircuitExecutionTrace CliNR::TraceFaultConfiguration(
    const std::string& circuitConfig,
    const SampledFaultConfiguration& faults,
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> seed) {
  auto trace = InitializeCircuitTrace(circuitConfig, faults, simulatorIdentifier, seed);
  decoding.SetDiagnosticOutput(&trace.decoders);
  EncodingRunResult result;
  try {
    result = RunImpl<true>(noise, decoding, simulatorIdentifier, &trace);
  } catch (...) {
    decoding.SetDiagnosticOutput(nullptr);
    throw;
  }
  decoding.SetDiagnosticOutput(nullptr);
  for (const auto& [decoder, circuits] : result.acceptedTrials) {
    const auto found = circuits.find(circuitConfig);
    if (found != circuits.end()) {
      trace.accepted = true;
      trace.expectations[decoder] = found->second.at(0).trialExpectation;
    }
  }
  return trace;
}

template <bool recordExecution>
EncodingRunResult CliNR::RunImpl(
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier,
    CircuitExecutionTrace* trace) {
  (void)(decoding);
  if (uninitialized) {
    throw std::runtime_error("CliNR must be initialized before running");
  }

  EncodingRunResult results;

  const bool isStabilizerSimulation = (simulatorIdentifier == "StabilizerState");

  std::unordered_set<PauliEigenstate, ProjectHash<PauliEigenstate>> acceptedInitializations;
  while (acceptedInitializations.size() < circuitConfigurations.size()) {
    SampledFaultConfiguration faultConfiguration;
    double trialWeight = 1.0;
    if constexpr (recordExecution) {
      faultConfiguration = trace->faults;
    } else if (isStabilizerSimulation) {
      std::tie(faultConfiguration, trialWeight) = noise.localization().SampleCircuit();
    }
    results.proposalSeeds.emplace_back();
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      if constexpr (recordExecution) {
        if (std::none_of(observableConfigs.begin(), observableConfigs.end(), [&](const auto& item) {
              return item.second == trace->circuitConfig;
            })) {
          continue;
        }
      }
      const auto& prepared = *preparedEncodedCircuits.at(initialization);
      const auto& preparedCircuitRef = prepared.batches;
      const std::uint64_t numEncodedQubits = encodedQubitCount;
      const auto attemptSeed = (recordExecution ? *trace->seed : GenerateTrialSeed());
      for (const auto& [observable, circuitConfig] : observableConfigs)
        results.proposalSeeds.back()[circuitConfig] = attemptSeed;
      Simulator state;
      double configurationAcceptanceProbability = 1.0;
      bool reject = false;

      std::size_t currentIndex = 0;
      if (!noisyInitalization) {
        state = encodedIdealInitalizationStates.at(initialization);
        state.ReseedMeasurementRNG(attemptSeed);
        if (isStabilizerSimulation && analyzeMeasurementOutcomes) {
          static_cast<StabilizerState&>(state()).EnableOutcomeAnalysis();
        }
        if constexpr (recordExecution) {
          state().SetExecutionRecord(&trace->execution);
        }
      } else {
        state = Simulator(simulatorIdentifier, numEncodedQubits);
        state().RegisterQubits(prepared.coordinates);
        state.ReseedMeasurementRNG(attemptSeed);
        if (isStabilizerSimulation && analyzeMeasurementOutcomes) {
          static_cast<StabilizerState&>(state()).EnableOutcomeAnalysis();
        }
        if constexpr (recordExecution) {
          state().SetExecutionRecord(&trace->execution);
        }
        const auto& initializationCircuit = preparedCircuitRef[currentIndex++];
        state().Evolve(*initializationCircuit, faultConfiguration, noise);
      }

      auto* analyzed =
          ((isStabilizerSimulation && analyzeMeasurementOutcomes) ? &static_cast<StabilizerState&>(state()) : nullptr);
      const std::size_t numSubcircuitsForCircuit = numSubcircuits;
      for (std::size_t subcircuitIndex = 0; subcircuitIndex < numSubcircuitsForCircuit; subcircuitIndex++) {
        const auto& bellPairPrepCircuit = preparedCircuitRef[currentIndex++];
        state().Evolve(*bellPairPrepCircuit, faultConfiguration, noise);

        const auto& cliffordSubcircuit = preparedCircuitRef[currentIndex++];
        state().Evolve(*cliffordSubcircuit, faultConfiguration, noise);

        const auto& stabilizerCheckCircuit = preparedCircuitRef[currentIndex++];
        state().BeginConditionedMeasurements();
        state().Evolve(*stabilizerCheckCircuit, faultConfiguration, noise);
        const std::vector<SimulatorBase::MeasurementResult> measurementResults = state().EndConditionedMeasurements();
        const auto& randomStabilizers = postEntangledRandomStabilizers.at(subcircuitIndex);
        std::vector<const SimulatorBase::MeasurementResult*> stabilizerMeasurements;
        stabilizerMeasurements.reserve(randomStabilizers.size());
        for (const auto& measurement : measurementResults) {
          if (!measurement.resetMeasurement) {
            stabilizerMeasurements.push_back(&measurement);
          }
        }
        if (stabilizerMeasurements.size() != randomStabilizers.size()) {
          throw std::runtime_error(
              "CliNR::Run: stabilizer-check measurement count does not match the configured checks.");
        }
        for (std::size_t stabilizerIndex = 0; stabilizerIndex < randomStabilizers.size(); ++stabilizerIndex) {
          const std::int8_t requiredEigenvalue =
              (randomStabilizers[stabilizerIndex].first ? std::int8_t{-1} : std::int8_t{1});
          const auto& measurement = *stabilizerMeasurements[stabilizerIndex];
          if (analyzed) {
            auto& analysis = *analyzed->GetOutcomeAnalysis();
            analysis.acceptance.Require(
                analysis.outcomes.at(measurement.symbolicOutcomeId.value()), requiredEigenvalue < 0);
          }
          configurationAcceptanceProbability *=
              (requiredEigenvalue > 0) ? measurement.plusProbability : measurement.minusProbability;
          if (measurement.measurementEigenvalue != requiredEigenvalue) {
            reject = true;
            break;
          }
        }
        if (reject) {
          if constexpr (recordExecution) {
            trace->notes.push_back("Rejected at stabilizer check; this initialization attempt stops.");
            return results;
          }
          break;
        }

        const auto& teleportationCircuit = preparedCircuitRef[currentIndex++];
        state().Evolve(*teleportationCircuit, faultConfiguration, noise);

        const auto& teleportRoundRegister = state().GetMeasurementRegister();
        if (teleportRoundRegister.empty()) {
          throw std::runtime_error("CliNR::Run: Teleportation round produced no measurement outcomes");
        }
        const auto correctionCircuit =
            ConstructCorrectionCircuit(subcircuitIndex, teleportRoundRegister.rbegin()->second);
        if (analyzed) {
          const auto& paulis = propagatedTeleportCorrectionPaulis.at(subcircuitIndex);
          for (std::size_t j = 0; j < logicalQubits.size(); ++j) {
            for (std::uint16_t block = 0; block < 2; ++block) {
              auto qubit = logicalQubits[j];
              qubit.push_back(block);
              auto difference = analyzed->RegisteredSymbolicOutcome(teleportRoundRegister.rbegin()->first, qubit);
              difference.constant ^= (teleportRoundRegister.rbegin()->second.at(qubit) < 0);
              analyzed->TrackPauliCorrection((block == 0) ? paulis[j].first : paulis[j].second, difference);
            }
          }
        }
        if constexpr (recordExecution) {
          const auto measurementCycle = teleportRoundRegister.rbegin()->first;
          const auto& paulis = propagatedTeleportCorrectionPaulis.at(subcircuitIndex);
          std::size_t correctionOffset = 0;
          for (std::size_t j = 0; j < logicalQubits.size(); ++j) {
            bool corrected = false;
            for (std::uint16_t block = 0; block < 2; ++block) {
              auto qubit = logicalQubits[j];
              qubit.push_back(block);
              if (teleportRoundRegister.rbegin()->second.at(qubit) >= 0) {
                continue;
              }
              corrected = true;
              for (std::size_t m = 0; m < trace->execution.measurements.size(); ++m) {
                const auto& measurement = trace->execution.measurements[m];
                if (measurement.cycle == measurementCycle && measurement.qubit == qubit && !measurement.reset) {
                  trace->controls.push_back(
                      {m,
                       state().GetCycleIndex() + correctionOffset,
                       (block == 0) ? paulis[j].first : paulis[j].second});
                }
              }
            }
            if (corrected) {
              ++correctionOffset;
            }
          }
        }
        if (!correctionCircuit.empty()) {
          state().Evolve(correctionCircuit);
        }

        state().Evolve(*prepared.auxiliary.at(0));
      }
      if (reject) {
        for (const auto& [observable, circuitConfig] : observableConfigs) {
          if constexpr (recordExecution) {
            if (circuitConfig != trace->circuitConfig) {
              continue;
            }
          }
          (void)(observable);
          auto& configurations = results.rejectedConfigurations[NATIVE_DECODER_IDENTIFIER][circuitConfig];
          configurations.push_back({faultConfiguration, attemptSeed});
        }
        if constexpr (recordExecution)
          return results;
        continue;
      }

      acceptedInitializations.insert(initialization);
      if (analyzed && !analyzed->GetOutcomeAnalysis()->acceptance.IsConsistent()) {
        throw std::logic_error("Accepted CliNR reference violates symbolic check constraints.");
      }
      if constexpr (recordExecution) {
        if (analyzed) {
          trace->configurationAveraged = true;
          trace->acceptanceRank = analyzed->GetOutcomeAnalysis()->acceptance.Rank();
          trace->notes.push_back(
              "Result averages accepted measurement histories for these faults; gates and outcomes show the seeded "
              "reference trajectory.");
        }
      }

      TrialData trialData;
      trialData.randomSeed = attemptSeed;
      trialData.trialWeight = trialWeight;
      trialData.SetFaultConfiguration(faultConfiguration);
      trialData.configurationAcceptanceProbability = configurationAcceptanceProbability;
      for (const auto& [observable, circuitConfig] : observableConfigs) {
        double trialSample = 1.0;

        if (noisyObservables) {
          const auto& measurmentCircuit = preparedCircuitRef.back();
          state().Evolve(*measurmentCircuit, faultConfiguration, noise);
          const auto& measurementRegister = state().GetMeasurementRegister().crbegin()->second;
          const auto logicalMeasurementRegister = DecodeLogicalRegister(logicalQubits, measurementRegister);
          if (analyzed) {
            trialSample = ConditionalReadout(*analyzed, initialization, observable);
          } else if (observable.second.empty()) {
            trialSample = ComputeSampleFidelity(initialization, logicalQubits, logicalMeasurementRegister);
          } else {
            trialSample = ComputeSampleObservableExpectation(observable, logicalMeasurementRegister);
            const int eigenspaceSign = (observable.first ? -1 : 1);
            trialSample = std::abs(1.0 + (eigenspaceSign * trialSample)) / 2.0;
          }
        } else if (observable.second.empty()) {
          const auto& encodedObservableCircuit = encodedIdealObservableCircuits.at({initialization, observable});
          Simulator idealObservableState = state;
          idealObservableState().Evolve(encodedObservableCircuit[0]);
          const auto& measurementRegister = idealObservableState().GetMeasurementRegister().crbegin()->second;
          const auto logicalMeasurementRegister = DecodeLogicalRegister(logicalQubits, measurementRegister);
          trialSample =
              (analyzed ? ConditionalReadout(
                              static_cast<const StabilizerState&>(idealObservableState()), initialization, observable)
                        : ComputeSampleFidelity(initialization, logicalQubits, logicalMeasurementRegister));
        } else {
          const double pauliExpectation =
              (analyzed ? analyzed->ConditionalPauliExpectation(EncodeObservable(observable))
                        : state().PeekPauliExpectation(EncodeObservable(observable)));
          const int eigenspaceSign = (observable.first ? -1 : 1);
          trialSample = std::abs(1.0 + (eigenspaceSign * pauliExpectation)) / 2.0;
        }

        trialData.trialExpectation = trialSample;
        results.acceptedTrials[NATIVE_DECODER_IDENTIFIER][circuitConfig].push_back(trialData);
        if constexpr (recordExecution) {
          if (circuitConfig == trace->circuitConfig)
            return results;
        }
      }
    }
  }

  return results;
}

void CliNR::Setup(Noise& noise) {
  (void)noise;
  std::tie(numRandomStabilizers, encodedQubitCount) = CalculateCliNRParameters(logicalCircuit);
  // Loading a fresh instance precedes Setup; only now is the required check count known.
  if (replayStabilizers) {
    for (std::size_t index = 0; index < numSubcircuits; ++index) {
      if (replayStabilizers->at(index).size() != numRandomStabilizers)
        throw std::runtime_error("Saved CliNR replay checks have the wrong size.");
    }
  }
}

void CliNR::EncodeCircuit(Noise& noise) {
  (void)(noise);
  inverseCliffordSubcircuits.clear();
  postEntangledStabilizerGenerators.clear();
  postEntangledRandomStabilizers.clear();
  propagatedTeleportCorrectionPaulis.clear();
  encodedIdealObservableCircuits.clear();

  const auto& logicalCircuitRef = logicalCircuit;
  const auto& logicalQubitsRef = logicalQubits;

  const std::size_t numSubcircuitsForCircuit = numSubcircuits;

  CircuitLayout bodyCircuitLayout = logicalCircuitRef;
  CircuitLayout initializationCircuitLayout;
  CircuitLayout observableCircuitLayout;
  if (noisyInitalization) {
    initializationCircuitLayout = {logicalCircuitRef.front()};
    bodyCircuitLayout.erase(bodyCircuitLayout.begin());
  }
  if (noisyObservables) {
    observableCircuitLayout = {logicalCircuitRef.back()};
    bodyCircuitLayout.pop_back();
  }

  std::vector<std::vector<CircuitLayout>> encodedCircuitLocal;

  if (noisyInitalization) {
    std::vector<CircuitLayout> initializationSubcircuit = {AppendQubitCoordinate(initializationCircuitLayout, 0)};
    encodedCircuitLocal.push_back(initializationSubcircuit);
  }

  std::set<QubitCoordinates> block2Qubits;
  for (const auto& qubit : logicalQubitsRef) {
    auto block2Qubit = qubit;
    block2Qubit.push_back(2);
    block2Qubits.insert(block2Qubit);
  }

  auto bodySubcircuits = SplitCircuitIntoSubcircuits(bodyCircuitLayout, numSubcircuitsForCircuit);
  std::size_t subcircuitIndex = 0;
  for (auto& bodySubcircuit : bodySubcircuits) {
    std::vector<std::vector<CircuitLayout>> encodedSubcircuit;

    std::vector<CircuitLayout> bellStatePrepSubcircuit = {ConstructBellStatePreparationCircuit(logicalQubitsRef)};
    encodedSubcircuit.push_back(bellStatePrepSubcircuit);

    CircuitLayout cliffordSubcircuitLayout = AppendQubitCoordinate(bodySubcircuit, 2);
    for (auto& instructionCycle : cliffordSubcircuitLayout) {
      std::set<QubitCoordinates> identityQubits = block2Qubits;
      for (const auto& [operation, qubits] : instructionCycle) {
        for (const auto& qubit : qubits) {
          identityQubits.erase(qubit);
        }
      }
      for (const auto& qubit : identityQubits) {
        instructionCycle["I"].push_back(qubit);
      }
    }
    std::vector<CircuitLayout> cliffordSubcircuit = {cliffordSubcircuitLayout};
    encodedSubcircuit.push_back(cliffordSubcircuit);

    inverseCliffordSubcircuits[subcircuitIndex] = ConstructInverseCircuit(cliffordSubcircuit[0]);

    postEntangledStabilizerGenerators[subcircuitIndex] =
        ComputePostEntangledStabilizerGenerators(logicalQubitsRef, cliffordSubcircuit[0], encodedQubitCount);

    propagatedTeleportCorrectionPaulis[subcircuitIndex] =
        ComputePropagatedTeleportCorrectionPaulis(logicalQubitsRef, cliffordSubcircuit[0]);

    std::vector<CircuitLayout> stabilizerCheckSubcircuit = {ConstructStabilizerCheckCircuit(subcircuitIndex)};
    encodedSubcircuit.push_back(stabilizerCheckSubcircuit);

    std::vector<CircuitLayout> teleportationSubcircuit = {ConstructTeleportationCircuit(logicalQubitsRef)};
    encodedSubcircuit.push_back(teleportationSubcircuit);

    encodedCircuitLocal.insert(encodedCircuitLocal.end(), encodedSubcircuit.begin(), encodedSubcircuit.end());
    subcircuitIndex++;
  }

  if (noisyObservables) {
    std::vector<CircuitLayout> observableSubcircuit = {AppendQubitCoordinate(observableCircuitLayout, 0)};
    encodedCircuitLocal.push_back(observableSubcircuit);
  } else {
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      (void)(initialization);
      for (const auto& [observable, circuitConfig] : observableConfigs) {
        (void)(circuitConfig);
        if (encodedIdealObservableCircuits.contains({initialization, observable})) {
          continue;
        }
        encodedIdealObservableCircuits[{initialization, observable}] =
            ConstructEncodedObservableCircuit(initialization, observable);
      }
    }
  }

  encodedCircuit = std::move(encodedCircuitLocal);

  encodedSwapCircuit = ConstructEncodedSwapCircuit(logicalQubitsRef);
}

Simulator CliNR::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  Simulator encodedState(simulatorIdentifier, encodedQubitCount);
  if (preparationRecord) {
    encodedState().SetExecutionRecord(preparationRecord);
  }
  for (const auto& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = initializationState.find(logicalQubit);
    if (initIt != initializationState.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }
    if (axis == 'Z' && plusEigen) {
      continue;
    }
    const std::string label = (plusEigen ? std::string("+") : std::string("-")) + std::string(1, axis);
    QubitCoordinates encodedQubit = logicalQubit;
    encodedQubit.push_back(0);
    const std::vector<QubitCoordinates> encodedQubits = {encodedQubit};
    const std::string resetOperation = INITIALIZATION_OPERATIONS.at(label);
    const CircuitLayout initializationCircuit = {{{resetOperation, encodedQubits}}};
    encodedState().Evolve(initializationCircuit);
  }
  encodedState().SetCycleIndex(0);
  return encodedState;
}

std::unique_ptr<EncodingBase> CliNR::Clone() const {
  return std::make_unique<CliNR>(*this);
}

std::pair<std::size_t, std::uint64_t> CliNR::CalculateCliNRParameters(const CircuitLayout& circuitLayout) {
  CircuitLayout bodyCircuitLayout = circuitLayout;

  if (noisyInitalization) {
    bodyCircuitLayout.erase(bodyCircuitLayout.begin());
  }
  if (noisyObservables) {
    bodyCircuitLayout.pop_back();
  }

  constexpr std::size_t CLI_NR_ENCODING_OVERHEAD = 3;  // 3n qubits for encoding.

  // The initialized register can include wires absent from the body (even identity).
  const std::uint64_t numLogicalQubits = logicalQubitCount;
  if (numLogicalQubits == 0) {
    throw std::runtime_error("CliNR::CalculateCliNRParameters: logical circuit has no qubits.");
  }
  const std::size_t gateCount = CountCircuitGates(bodyCircuitLayout);

  // Calculate the number of checks from the nonidentity gate-to-qubit ratio.
  const double gateToQubitRatio = 1.0 * gateCount / numLogicalQubits;
  const std::size_t numRandomStabilizers = ((gateToQubitRatio > 1.0) ? std::ceil(std::log(gateToQubitRatio)) : 1);

  // Calculate total encoded qubits using CliNR formula: 3n + 1
  const std::uint64_t numEncodedQubits = (CLI_NR_ENCODING_OVERHEAD * numLogicalQubits) + 1;

  return {numRandomStabilizers, numEncodedQubits};
}

std::vector<std::vector<CircuitLayout>> CliNR::ConstructEncodedObservableCircuit(
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  std::vector<std::vector<CircuitLayout>> observableCircuit;
  if (observable.second.empty()) {
    observableCircuit.emplace_back();
    observableCircuit[0].emplace_back();
    CircuitLayout bodyLogical = logicalCircuit;
    if (noisyInitalization) {
      bodyLogical.erase(bodyLogical.begin());
    }
    if (noisyObservables) {
      bodyLogical.pop_back();
    }
    observableCircuit[0][0] = ConstructInverseCircuit(AppendQubitCoordinate(bodyLogical, 0));
    observableCircuit[0][0].emplace_back();
    for (const auto& logicalQubit : logicalQubits) {
      char axis = 'Z';
      const auto initIt = initialization.find(logicalQubit);
      if (initIt != initialization.end()) {
        axis = initIt->second.first;
      }
      const std::string measurmentOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
      QubitCoordinates block0Qubit = logicalQubit;
      block0Qubit.push_back(0);
      observableCircuit[0][0].back()[measurmentOperation].push_back(block0Qubit);
    }
  }

  return observableCircuit;
}

CircuitLayout CliNR::ConstructBellStatePreparationCircuit(const std::vector<QubitCoordinates>& logicalQubits) {
  CircuitLayout bellstatePrepCircuit(2);

  for (const auto& logicalQubit : logicalQubits) {
    QubitCoordinates encodedQubit1 = logicalQubit;
    QubitCoordinates encodedQubit2 = logicalQubit;
    encodedQubit1.push_back(1);  // Block 1
    encodedQubit2.push_back(2);  // Block 2

    // Prepare block 1 in |+> and block 2 in |0>.
    bellstatePrepCircuit[0]["RX"].push_back(encodedQubit1);
    bellstatePrepCircuit[0]["RZ"].push_back(encodedQubit2);

    // Prepare the entangled states
    bellstatePrepCircuit[1]["CNOT"].push_back(encodedQubit1);
    bellstatePrepCircuit[1]["CNOT"].push_back(encodedQubit2);
  }

  return bellstatePrepCircuit;
}

std::vector<PauliOperator> CliNR::ComputePostEntangledStabilizerGenerators(
    const std::vector<QubitCoordinates>& logicalQubits,
    const CircuitLayout& cliffordOnBlock2,
    std::uint64_t numEncodedQubits) {
  const CircuitLayout bellPrep = ConstructBellStatePreparationCircuit(logicalQubits);
  StabilizerState state(numEncodedQubits);
  state.Evolve(bellPrep);
  const auto& bellStatePrepStabilizerGenerators = state.GetStabilizerGenerators();
  for (const auto& stabilizer : bellStatePrepStabilizerGenerators) {
    if (stabilizer.second.size() != 2) {
      throw std::runtime_error(
          "CliNR::ComputePostEntangledStabilizerGenerators: Stabilizer generator of bell state preparation has wrong "
          "number of qubits");
    }
  }

  const auto propagatedStabilizers =
      StabilizerState::ConjugatePauliOperators(bellStatePrepStabilizerGenerators, cliffordOnBlock2, false);
  for (const auto& stabilizer : propagatedStabilizers) {
    if (stabilizer.second.size() > logicalQubits.size() + 1) {
      throw std::runtime_error(
          "CliNR::ComputePostEntangledStabilizerGenerators: Propagated stabilizer has wrong number of qubits");
    }
  }

  return propagatedStabilizers;
}

const std::vector<PauliOperator>& CliNR::GetPostEntangledRandomStabilizers(std::size_t subcircuitIndex) const {
  const auto stabilizerIt = postEntangledRandomStabilizers.find(subcircuitIndex);
  if (stabilizerIt == postEntangledRandomStabilizers.end()) {
    throw std::runtime_error(
        "CliNR::GetPostEntangledRandomStabilizers: unknown subcircuit index " + std::to_string(subcircuitIndex));
  }
  return stabilizerIt->second;
}

CircuitLayout CliNR::ConstructTeleportationCircuit(const std::vector<QubitCoordinates>& logicalQubits) {
  CircuitLayout teleportationCircuit(3);

  for (const auto& logicalQubit : logicalQubits) {
    QubitCoordinates encodedQubit0 = logicalQubit;
    QubitCoordinates encodedQubit1 = logicalQubit;
    encodedQubit0.push_back(0);  // Block 0
    encodedQubit1.push_back(1);  // Block 1

    // CNOT gates
    teleportationCircuit[0]["CNOT"].push_back(encodedQubit0);
    teleportationCircuit[0]["CNOT"].push_back(encodedQubit1);

    // Hadamard gate
    teleportationCircuit[1]["H"].push_back(encodedQubit0);

    // Measurements
    teleportationCircuit[2]["MZ"].push_back(encodedQubit0);
    teleportationCircuit[2]["MZ"].push_back(encodedQubit1);
  }

  return teleportationCircuit;
}

CircuitLayout CliNR::ConstructEncodedSwapCircuit(const std::vector<QubitCoordinates>& qubits) {
  CircuitLayout swapCircuit(1);

  for (const auto& logicalQubit : qubits) {
    QubitCoordinates encodedQubit0 = logicalQubit;
    QubitCoordinates encodedQubit2 = logicalQubit;
    encodedQubit0.push_back(0);  // Block 0
    encodedQubit2.push_back(2);  // Block 2

    swapCircuit[0]["SWAP"].push_back(encodedQubit0);
    swapCircuit[0]["SWAP"].push_back(encodedQubit2);
  }

  return swapCircuit;
}

std::vector<std::pair<PauliOperator, PauliOperator>> CliNR::ComputePropagatedTeleportCorrectionPaulis(
    const std::vector<QubitCoordinates>& logicalQubits,
    const CircuitLayout& cliffordCircuitLayout) const {
  std::vector<std::pair<PauliOperator, PauliOperator>> propagatedPaulisPerQubit;
  propagatedPaulisPerQubit.reserve(logicalQubits.size());
  std::vector<PauliOperator> barePaulis;
  barePaulis.reserve(2 * logicalQubits.size());

  for (const auto& logicalQubit : logicalQubits) {
    QubitCoordinates block2Qubit = logicalQubit;
    block2Qubit.push_back(2);

    barePaulis.push_back({false, {{block2Qubit, 'Z'}}});
    barePaulis.push_back({false, {{block2Qubit, 'X'}}});
  }
  if (!barePaulis.empty()) {
    const auto conjugatedPaulis = StabilizerState::ConjugatePauliOperators(barePaulis, cliffordCircuitLayout, false);
    for (std::size_t qubitIndex = 0; qubitIndex < logicalQubits.size(); ++qubitIndex) {
      propagatedPaulisPerQubit.emplace_back(conjugatedPaulis[2 * qubitIndex], conjugatedPaulis[2 * qubitIndex + 1]);
    }
  }
  return propagatedPaulisPerQubit;
}

CircuitLayout CliNR::ConstructCorrectionCircuit(
    std::size_t subcircuitIndex,
    const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>& teleportRoundRegister) {
  CircuitLayout correctionCircuit;
  const auto& propagatedPaulis = propagatedTeleportCorrectionPaulis.at(subcircuitIndex);

  for (std::size_t qubitIndex = 0; qubitIndex < logicalQubits.size(); ++qubitIndex) {
    const auto& qubit = logicalQubits[qubitIndex];
    auto block0Qubit = qubit;
    auto block1Qubit = qubit;
    block0Qubit.push_back(0);
    block1Qubit.push_back(1);

    const auto block0MeasurementOutcome = teleportRoundRegister.at(block0Qubit);
    const auto block1MeasurementOutcome = teleportRoundRegister.at(block1Qubit);
    const auto& [propagatedZ, propagatedX] = propagatedPaulis[qubitIndex];

    const bool block0MeasuredOne = (block0MeasurementOutcome < 0);
    const bool block1MeasuredOne = (block1MeasurementOutcome < 0);
    if (block0MeasuredOne || block1MeasuredOne) {
      correctionCircuit.emplace_back();
    }
    if (block0MeasuredOne) {
      for (const auto& [coord, pauliLetter] : propagatedZ.second) {
        correctionCircuit.back()[std::string(1, pauliLetter)].push_back(coord);
      }
    }
    if (block1MeasuredOne) {
      for (const auto& [coord, pauliLetter] : propagatedX.second) {
        correctionCircuit.back()[std::string(1, pauliLetter)].push_back(coord);
      }
    }
  }

  return correctionCircuit;
}

CircuitLayout CliNR::ConstructStabilizerCheckCircuit(const std::vector<PauliOperator>& stabilizers) {
  std::size_t totalScheduleDepth = 0;
  for (const auto& randomStabilizer : stabilizers) {
    totalScheduleDepth += randomStabilizer.second.size();
    totalScheduleDepth += 3;
  }

  CircuitLayout stabilizerCheckCircuit(totalScheduleDepth);
  std::size_t scheduleCycle = 0;
  const QubitCoordinates checkQubit = {0};
  for (const auto& randomStabilizer : stabilizers) {
    stabilizerCheckCircuit[scheduleCycle++]["RX"].push_back(checkQubit);

    for (const auto& [qubit, pauli] : randomStabilizer.second) {
      if (pauli == 'X') {
        stabilizerCheckCircuit[scheduleCycle]["CX"].push_back(checkQubit);
        stabilizerCheckCircuit[scheduleCycle]["CX"].push_back(qubit);
      } else if (pauli == 'Y') {
        stabilizerCheckCircuit[scheduleCycle]["CY"].push_back(checkQubit);
        stabilizerCheckCircuit[scheduleCycle]["CY"].push_back(qubit);
      } else if (pauli == 'Z') {
        stabilizerCheckCircuit[scheduleCycle]["CZ"].push_back(checkQubit);
        stabilizerCheckCircuit[scheduleCycle]["CZ"].push_back(qubit);
      }
      scheduleCycle++;
    }

    stabilizerCheckCircuit[scheduleCycle++]["H"].push_back(checkQubit);
    stabilizerCheckCircuit[scheduleCycle++]["MZ"].push_back(checkQubit);
  }
  return stabilizerCheckCircuit;
}

CircuitLayout CliNR::ConstructStabilizerCheckCircuit(std::size_t subcircuitIndex) {
  std::vector<PauliOperator> randomSubcircuitStabilizers = GetRandomStabilizers(subcircuitIndex);
  postEntangledRandomStabilizers[subcircuitIndex] = randomSubcircuitStabilizers;
  return ConstructStabilizerCheckCircuit(randomSubcircuitStabilizers);
}

void CliNR::SaveReplayChecks(const std::filesystem::path& directory) const {
  for (const auto& [index, checks] : postEntangledRandomStabilizers) {
    WriteStabilizersToFile(directory / ("checks_" + std::to_string(index) + ".bin"), checks);
  }
}

void CliNR::LoadReplayChecks(const std::filesystem::path& directory) {
  std::unordered_map<std::size_t, std::vector<PauliOperator>> checks;
  for (std::size_t index = 0; index < numSubcircuits; ++index) {
    checks[index] = ReadStabilizersFromFile(directory / ("checks_" + std::to_string(index) + ".bin"));
  }
  replayStabilizers = std::move(checks);
}

std::vector<PauliOperator> CliNR::GetRandomStabilizers(std::size_t subcircuitIndex) {
  if (postEntangledRandomStabilizers.contains(subcircuitIndex)) {
    return postEntangledRandomStabilizers.at(subcircuitIndex);
  }

  if (replayStabilizers) {
    postEntangledRandomStabilizers[subcircuitIndex] = replayStabilizers->at(subcircuitIndex);
    return postEntangledRandomStabilizers.at(subcircuitIndex);
  }
  const std::string circuitIdentifier = circuitConfigurations.begin()->second[0].second;
  const std::filesystem::path stabilizerFilePath = GetEncodingsPath() / "CliNR" /
      FilesystemPathSanitizer(circuitIdentifier) / ("NumSubcircuits_" + std::to_string(numSubcircuits)) /
      ("RandomStabilizerSet_" + std::to_string(stabilizerSetIndex)) /
      ("Subcircuit_" + std::to_string(subcircuitIndex) + ".bin");

  try {
    if (ShouldInvalidateDataCache("Encoding", GetEncodingIdentifier(false))) {
      ClearCachePath(stabilizerFilePath);
    }
    if (std::filesystem::exists(stabilizerFilePath)) {
      auto randomStabilizers = ReadStabilizersFromFile(
          stabilizerFilePath, postEntangledStabilizerGenerators.at(subcircuitIndex));
      if (randomStabilizers.size() != numRandomStabilizers) {
        throw std::runtime_error(
            "CliNR::GetRandomStabilizers: cached stabilizer count does not match "
            "the current configuration");
      }
      postEntangledRandomStabilizers[subcircuitIndex] = std::move(randomStabilizers);
      return postEntangledRandomStabilizers.at(subcircuitIndex);
    }
  } catch (const std::exception& e) {
    // Corrupt cache; fall through to regenerate.
  }
  const auto randomStabilizers = GenerateRandomStabilizers(subcircuitIndex);
  WriteStabilizersToFile(stabilizerFilePath, randomStabilizers, postEntangledStabilizerGenerators.at(subcircuitIndex));
  postEntangledRandomStabilizers[subcircuitIndex] = std::move(randomStabilizers);
  return postEntangledRandomStabilizers.at(subcircuitIndex);
}

std::vector<PauliOperator> CliNR::ReadStabilizersFromFile(
    const std::filesystem::path& path,
    const std::vector<PauliOperator>& generators) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return {};
  }
  const auto n = ReadBinaryPod<std::uint32_t>(in, path);
  const auto generatorCount = generators.size();
  if (generatorCount > n) {
    throw std::runtime_error("CliNR::ReadStabilizersFromFile: invalid generator count: " + path.string());
  }
  ValidateBinaryPayloadSize(in, n, sizeof(std::uint8_t) + sizeof(std::uint32_t), path);
  std::vector<PauliOperator> out;
  out.resize(n);
  for (uint32_t i = 0; i < n; i++) {
    PauliOperator& p = out[i];
    const auto signByte = ReadBinaryPod<std::uint8_t>(in, path);
    if (signByte > 1) {
      throw std::runtime_error("CliNR::ReadStabilizersFromFile: invalid sign: " + path.string());
    }
    p.first = (signByte != 0);
    const auto m = ReadBinaryPod<std::uint32_t>(in, path);
    ValidateBinaryPayloadSize(in, m, sizeof(std::uint32_t) + sizeof(char), path);
    for (uint32_t j = 0; j < m; j++) {
      const auto d = ReadBinaryPod<std::uint32_t>(in, path);
      ValidateBinaryPayloadSize(in, d, sizeof(std::uint16_t), path);
      QubitCoordinates q;
      q.resize(d);
      for (uint32_t k = 0; k < d; k++) {
        q[k] = ReadBinaryPod<std::uint16_t>(in, path);
      }
      const auto ch = ReadBinaryPod<char>(in, path);
      if ((ch != 'X' && ch != 'Y' && ch != 'Z') || !p.second.emplace(std::move(q), ch).second) {
        throw std::runtime_error("CliNR::ReadStabilizersFromFile: invalid or duplicate Pauli term: " + path.string());
      }
    }
  }
  if (in.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error("CliNR::ReadStabilizersFromFile: truncated or corrupt: " + path.string());
  }
  if (!std::equal(generators.begin(), generators.end(), out.begin())) {
    throw std::runtime_error("CliNR::ReadStabilizersFromFile: circuit basis changed: " + path.string());
  }
  out.erase(out.begin(), out.begin() + generatorCount);
  return out;
}

void CliNR::WriteStabilizersToFile(
    const std::filesystem::path& path,
    const std::vector<PauliOperator>& data,
    const std::vector<PauliOperator>& generators) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("CliNR::WriteStabilizersToFile: could not open " + path.string());
  }
  const std::uint32_t n =
      CheckedIntegerCast<std::uint32_t>(data.size() + generators.size(), "CliNR::WriteStabilizersToFile record count");
  WriteBinaryPod(out, n);
  for (std::size_t index = 0; index < n; ++index) {
    const auto& p = index < generators.size() ? generators[index] : data[index - generators.size()];
    const std::uint8_t signByte = (p.first ? 1 : 0);
    out.write(reinterpret_cast<const char*>(&signByte), sizeof(signByte));
    const std::uint32_t m =
        CheckedIntegerCast<std::uint32_t>(p.second.size(), "CliNR::WriteStabilizersToFile Pauli term count");
    out.write(reinterpret_cast<const char*>(&m), sizeof(m));
    for (const auto& [coord, ch] : p.second) {
      const std::uint32_t d =
          CheckedIntegerCast<std::uint32_t>(coord.size(), "CliNR::WriteStabilizersToFile coordinate dimension");
      out.write(reinterpret_cast<const char*>(&d), sizeof(d));
      for (std::uint16_t c : coord) {
        out.write(reinterpret_cast<const char*>(&c), sizeof(c));
      }
      out.write(&ch, 1);
    }
  }
  out.flush();
  if (!out) {
    throw std::runtime_error("CliNR::WriteStabilizersToFile: write failed: " + path.string());
  }
}

std::vector<PauliOperator> CliNR::GenerateRandomStabilizers(std::size_t subcircuitIndex) {
  if (!postEntangledStabilizerGenerators.contains(subcircuitIndex)) {
    throw std::runtime_error("CliNR::GenerateRandomStabilizers: Stabilizer generators not found");
  }
  const auto& stabilizerGenerators = postEntangledStabilizerGenerators.at(subcircuitIndex);
  const std::size_t numR = numRandomStabilizers;
  if (numR > 0 && stabilizerGenerators.empty()) {
    throw std::runtime_error("CliNR::GenerateRandomStabilizers: empty stabilizer generator list");
  }

  std::map<QubitCoordinates, std::pair<const PauliOperator*, const PauliOperator*>> generatorPairs;
  for (const auto& generator : stabilizerGenerators) {
    const auto block1Term = std::find_if(generator.second.begin(), generator.second.end(), [](const auto& term) {
      return !term.first.empty() && term.first.back() == 1;
    });
    if (block1Term == generator.second.end() || (block1Term->second != 'X' && block1Term->second != 'Z')) {
      throw std::runtime_error("CliNR::GenerateRandomStabilizers: invalid Bell stabilizer generator");
    }

    QubitCoordinates logicalQubit = block1Term->first;
    logicalQubit.pop_back();
    auto& generatorPair = generatorPairs[logicalQubit];
    if (block1Term->second == 'X') {
      if (generatorPair.first != nullptr) {
        throw std::runtime_error("CliNR::GenerateRandomStabilizers: duplicate X Bell generator");
      }
      generatorPair.first = &generator;
    } else {
      if (generatorPair.second != nullptr) {
        throw std::runtime_error("CliNR::GenerateRandomStabilizers: duplicate Z Bell generator");
      }
      generatorPair.second = &generator;
    }
  }

  std::mt19937 gen(std::random_device{}());
  std::uniform_int_distribution<std::size_t> basisDistribution(0, 2);
  std::vector<PauliOperator> randomizedBasis;
  randomizedBasis.reserve(stabilizerGenerators.size());
  for (const auto& [logicalQubit, generatorPair] : generatorPairs) {
    (void)logicalQubit;
    const auto* xGenerator = generatorPair.first;
    const auto* zGenerator = generatorPair.second;
    if (xGenerator == nullptr || zGenerator == nullptr) {
      throw std::runtime_error("CliNR::GenerateRandomStabilizers: incomplete Bell generator pair");
    }

    const PauliOperator productGenerator = MultiplyPauliOperators(*xGenerator, *zGenerator);
    switch (basisDistribution(gen)) {
      case 0:
        randomizedBasis.push_back(*xGenerator);
        randomizedBasis.push_back(*zGenerator);
        break;
      case 1:
        randomizedBasis.push_back(productGenerator);
        randomizedBasis.push_back(*zGenerator);
        break;
      case 2:
        randomizedBasis.push_back(*xGenerator);
        randomizedBasis.push_back(productGenerator);
        break;
    }
  }

  return PickRandomStabilizers(randomizedBasis, numR, gen);
}

void CliNR::SetOutcomeAnalysisEnabled(bool enabled) {
  analyzeMeasurementOutcomes = enabled;
}

FidelityPredictor CliNR::GetFidelityPredictor(
    const std::string& args, const FidelityFitRequest& request) {
  (void)args;
  return GetStretchedExponentialFidelityPredictor(request);
}
