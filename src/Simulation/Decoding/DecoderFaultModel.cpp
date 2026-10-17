////////////////////////////////////////////////////////////
/// @file DecoderFaultModel.cpp
/// @brief Implements fixed MWPM priors and equivalent-effect aggregation.
///
/// Reduces the uniform Clifford mixture while retaining literal reset maps.
/// Canonical endpoint distributions preserve categorical and joint effects.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/DecoderFaultModel.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>

DecoderFaultModelMode ParseDecoderFaultModel(const std::string& identifier) {
  const auto [name, argument] = ParseParameterizedIdentifier(identifier);
  if (name == "MWPM") {
    if (argument.empty() || argument == "Adaptive")
      return DecoderFaultModelMode::adaptive;
    if (argument == "UniformGeneral")
      return DecoderFaultModelMode::uniformGeneral;
    if (argument == "UniformPauli")
      return DecoderFaultModelMode::uniformPauli;
  }
  throw std::invalid_argument("Unsupported MWPM mode: " + identifier);
}

std::string DecoderFaultModelIdentifier(DecoderFaultModelMode mode) {
  switch (mode) {
    case DecoderFaultModelMode::adaptive:
      return "MWPM";
    case DecoderFaultModelMode::uniformGeneral:
      return "MWPM(UniformGeneral)";
    case DecoderFaultModelMode::uniformPauli:
      return "MWPM(UniformPauli)";
  }
  throw std::invalid_argument("Unknown decoder fault model.");
}

std::map<std::string, double> DecoderUniformEndpoint(DecoderFaultModelMode mode, int arity, bool fullCatalogue) {
  if ((arity != 1 && arity != 2) || mode == DecoderFaultModelMode::adaptive)
    throw std::invalid_argument("Uniform decoder catalogue requires one or two qubits and a uniform mode.");
  const double paulis = (arity == 1 ? 4.0 : 16.0);
  const double cliffords = (arity == 1 ? 24.0 : 11520.0);
  const double resets = (arity == 1 ? 6.0 : 30.0);
  const double count = cliffords - 1.0 + resets;
  std::map<std::string, double> result;
  if (fullCatalogue && mode == DecoderFaultModelMode::uniformGeneral) {
    for (const auto& [label, layout] : GetStabilizerChannelCircuitLayouts(arity))
      result[label] = (label == "I" ? 0.0 : 1.0 / count);
    return result;
  }
  for (const auto& [label, matrix] : GetOrderedPauliBasis(arity)) {
    result[label] =
        (mode == DecoderFaultModelMode::uniformPauli
             ? (label == "I" ? 0.0 : 1.0 / (paulis - 1.0))
             : (label == "I" ? (cliffords / paulis - 1.0) / count : cliffords / paulis / count));
  }
  if (mode == DecoderFaultModelMode::uniformGeneral) {
    // Keep exactly the reset catalogue's axis/sign convention, including its 2Q translation.
    if (arity == 1) {
      for (const auto& axis : {"X", "Y", "Z"})
        for (const auto& prefix : {"R", "R_"})
          result[std::string(prefix) + axis] = 1.0 / count;
    } else {
      for (const auto& first : {"I", "X", "Y", "Z"})
        for (const auto& second : {"I", "X", "Y", "Z"})
          if (std::string(first) != "I" || std::string(second) != "I")
            for (const auto& prefix : {"R", "R_"})
              result[std::string(prefix) + first + second] = 1.0 / count;
    }
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Computes the fixed endpoint metric once per policy and arity.
///
/// @param mode Uniform policy.
/// @param arity Local noise arity.
/// @param worst Whether to minimize pure-state fidelity.
/// @return Infidelity at the original mixture endpoint q=1.
////////////////////////////////////////////////////////////
static double UniformEndpointInfidelity(DecoderFaultModelMode mode, int arity, bool worst) {
  ////////////////////////////////////////////////////////////
  /// @brief Serializes the small shared endpoint metric table.
  ////////////////////////////////////////////////////////////
  static std::mutex mutex;

  ////////////////////////////////////////////////////////////
  /// @brief Endpoint infidelity keyed by policy, arity and worst/average convention.
  ////////////////////////////////////////////////////////////
  static std::map<std::tuple<DecoderFaultModelMode, int, bool>, double> values;
  const std::lock_guard lock(mutex);
  const auto key = std::make_tuple(mode, arity, worst);
  if (values.contains(key))
    return values.at(key);
  const auto probabilities = DecoderUniformEndpoint(mode, arity);
  const int dimension = 1 << arity;
  Eigen::MatrixXd ptm = Eigen::MatrixXd::Zero(dimension * dimension, dimension * dimension);
  const auto& catalogue = GetStabilizerChannelPTMs(arity);
  for (const auto& [label, probability] : probabilities)
    ptm += probability * catalogue.at(label);
  const double value =
      (worst ? CalculateChannelInfidelity(ptm)
             : (dimension * dimension - ptm.trace()) / (dimension * (dimension + 1.0)));
  values.emplace(key, value);
  return value;
}

double DecoderUniformMixtureParameter(
    DecoderFaultModelMode mode,
    int arity,
    double infidelity,
    const std::string& metric) {
  if (metric != "ChannelInfidelity(AVG)" && metric != "ChannelInfidelity(WRST)")
    throw std::invalid_argument("Uniform MWPM requires ChannelInfidelity(AVG) or ChannelInfidelity(WRST).");
  if ((std::bit_cast<std::uint64_t>(infidelity) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL || infidelity < 0.0)
    throw std::invalid_argument("Uniform MWPM requires finite nonnegative local infidelity.");
  const double endpoint = UniformEndpointInfidelity(mode, arity, metric == "ChannelInfidelity(WRST)");
  // For (1-q)I+qE, pure-state infidelity and its average/maximum scale exactly with q.
  const double parameter = infidelity / endpoint;
  if (parameter > 1.0 + 1e-12)
    throw std::invalid_argument("Uniform MWPM target exceeds the fixed catalogue's physical range.");
  return std::min(parameter, 1.0);
}

std::vector<FaultEvent> CanonicalizeDecoderFaults(const DecoderFaultCalibration& calibration, const Noise& noise) {
  std::map<std::string, std::vector<const FaultEvent*>> sites;
  std::vector<FaultEvent> result;
  for (const auto& event : calibration.events) {
    if (event.synthetic)
      result.push_back(event);
    else
      sites[FaultOutcomeLocationKey(event.circuitLocation)].push_back(&event);
  }
  for (const auto& [site, events] : sites) {
    const auto& location = events.front()->circuitLocation;
    const auto priors =
        DecoderUniformEndpoint(calibration.mode, FaultOutcomeChannelArity(noise, location), calibration.fullCatalogue);
    std::set<std::string> seen;
    ////////////////////////////////////////////////////////////
    /// @brief Canonical detector parity and per-logical-qubit Pauli-frame parity.
    ////////////////////////////////////////////////////////////
    using Signature = std::pair<std::set<std::string>, std::map<QubitCoordinates, std::set<char>>>;
    std::map<std::string, Detector> detectors;
    std::map<Signature, double> effects;
    for (const auto* event : events) {
      if (!seen.insert(event->faultOperationType).second || !priors.contains(event->faultOperationType))
        throw std::invalid_argument("Uniform calibration has duplicate or unexpected literal operations.");
      double mass = 0.0;
      for (const auto& outcome : event->outcomes) {
        if ((std::bit_cast<std::uint64_t>(outcome.probability) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL ||
            outcome.probability < 0.0)
          throw std::invalid_argument("Invalid uniform calibration branch probability.");
        Signature signature;
        for (const auto& detector : outcome.detectors) {
          const auto key = FaultOutcomeDetectorKey(detector);
          detectors.emplace(key, detector);
          if (!signature.first.insert(key).second)
            signature.first.erase(key);
        }
        for (const auto& [qubit, letters] : outcome.observables)
          for (char letter : letters)
            if (!signature.second[qubit].insert(letter).second)
              signature.second[qubit].erase(letter);
        std::erase_if(signature.second, [](const auto& entry) { return entry.second.empty(); });
        effects[signature] += priors.at(event->faultOperationType) * outcome.probability;
        mass += outcome.probability;
      }
      if (std::abs(mass - 1.0) > 1e-10)
        throw std::invalid_argument("Uniform calibration loses conditional probability mass.");
    }
    if (seen.size() != priors.size())
      throw std::invalid_argument("Uniform calibration has incomplete operation support.");
    FaultEvent combined;
    combined.circuitLocation = location;
    combined.faultOperationType = "UniformEffects";
    for (const auto& [signature, probability] : effects) {
      if (probability == 0.0)
        continue;
      FaultOutcome outcome;
      // Normalized categorical alternatives have total mass one; bound summation roundoff
      // when thousands of full-catalogue branches collapse to a deterministic outcome.
      outcome.probability = std::min(probability, 1.0);
      for (const auto& key : signature.first)
        outcome.detectors.push_back(detectors.at(key));
      for (const auto& [qubit, letters] : signature.second)
        outcome.observables[qubit] = {letters.begin(), letters.end()};
      outcome.branchId = combined.outcomes.size();
      combined.outcomes.push_back(std::move(outcome));
    }
    result.push_back(std::move(combined));
  }
  return result;
}
