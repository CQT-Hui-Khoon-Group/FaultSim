////////////////////////////////////////////////////////////
/// @file PauliTwirling.cpp
/// @brief Implementation of the PauliTwirling channel wrapper.
///
/// Wraps an existing channel and removes its off-diagonal Pauli-transfer terms.
/// The wrapper participates in the ordinary channel factory and calibration API
/// while retaining the wrapped channel identifier and noise-range configuration.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "PauliTwirling.hpp"

#include <cmath>
#include <complex>
#include <stdexcept>

PauliTwirling::PauliTwirling(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(ConstructParameterizedIdentifier("PauliTwirling", NormalizeArgumentFormat(channelArgs)), noiseRange),
      innerChannel(NormalizeArgumentFormat(channelArgs), noiseRange) {
}

std::string PauliTwirling::NormalizeArgumentFormat(const std::string& channelArgs) {
  if (RemoveWhitespace(channelArgs).empty()) {
    throw std::invalid_argument("PauliTwirling::NormalizeArgumentFormat: expected one wrapped channel.");
  }

  return Channel::ConstructChannelIdentifier(RemoveWhitespace(channelArgs));
}

double PauliTwirling::ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  return innerChannel().ResolveChannelInfidelity(noiseParameter, numQubits, physicalMetric);
}

std::vector<Eigen::MatrixXcd> PauliTwirling::GetKrausOperators(double channelInfidelity, std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& cachedOperatorsForQubitCount = cachedKrausOperators[numQubits];

  if (cachedOperatorsForQubitCount.contains(infidelityLane)) {
    return cachedOperatorsForQubitCount.at(infidelityLane);
  }

  if (HasCachedIndex(CacheIndex::Kraus, numQubits, infidelityLane)) {
    try {
      auto krausOperators = LoadKrausFromFile(channelInfidelity, numQubits);
      cachedOperatorsForQubitCount[infidelityLane] = krausOperators;
      return krausOperators;
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::Kraus, numQubits, infidelityLane, false);
    }
  }

  const auto innerKraus = innerChannel().GetKrausOperators(channelInfidelity, numQubits);
  const auto distribution = CalculateTwirledPauliDistribution(innerKraus, numQubits);
  auto krausOperators = BuildTwirledKrausOperators(distribution, numQubits);

  SaveKrausToFile(channelInfidelity, numQubits, krausOperators);
  SetCachedIndex(CacheIndex::Kraus, numQubits, infidelityLane, true);
  cachedOperatorsForQubitCount[infidelityLane] = krausOperators;

  return krausOperators;
}

std::unordered_map<std::string, double> PauliTwirling::GetQuasiDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (approximationTolerance != 0.0) {
    return ChannelBase::GetQuasiDistribution(channelInfidelity, numQubits, approximationTolerance);
  }
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);

  if (HasCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane)) {
    try {
      return LoadQuasiDistributionFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, false);
    }
  }

  const auto innerKraus = innerChannel().GetKrausOperators(channelInfidelity, numQubits);
  auto distribution = CalculateTwirledPauliDistribution(innerKraus, numQubits);

  SaveQuasiDistributionToFile(channelInfidelity, numQubits, distribution);
  SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, true);

  return distribution;
}

bool PauliTwirling::ComputesQuasiDistributionDirectly(std::size_t numQubits) const {
  (void)numQubits;
  return true;
}

std::vector<Eigen::MatrixXcd> PauliTwirling::GenerateKrausOperators(double channelStrength, std::size_t numQubits)
    const {
  const auto innerKraus = innerChannel().GenerateKrausOperators(channelStrength, numQubits);
  const auto distribution = CalculateTwirledPauliDistribution(innerKraus, numQubits);

  return BuildTwirledKrausOperators(distribution, numQubits);
}

std::unordered_map<std::string, double> PauliTwirling::CalculateTwirledPauliDistribution(
    const std::vector<Eigen::MatrixXcd>& krausOperators,
    std::size_t numQubits) {
  if (krausOperators.empty()) {
    throw std::runtime_error("PauliTwirling::CalculateTwirledPauliDistribution: no Kraus operators provided.");
  }

  const auto pauliBasis = GetOrderedPauliBasis(numQubits);
  const auto dimension = pauliBasis.front().second.rows();
  const double normalization = dimension;

  std::vector<std::pair<std::string, double>> entries;
  entries.reserve(pauliBasis.size());

  double total = 0.0;
  for (const auto& [label, pauli] : pauliBasis) {
    double probability = 0.0;

    for (const auto& kraus : krausOperators) {
      if (kraus.rows() != dimension || kraus.cols() != dimension) {
        throw std::invalid_argument("PauliTwirling::CalculateTwirledPauliDistribution: Kraus dimension mismatch.");
      }

      const std::complex<double> coefficient = (pauli * kraus).trace() / normalization;
      probability += std::norm(coefficient);
    }

    if (!std::isfinite(probability)) {
      throw std::runtime_error("PauliTwirling::CalculateTwirledPauliDistribution: non-finite Pauli probability.");
    }

    if (std::abs(probability) <= PAULI_TWIRLING_ZERO_TOLERANCE) {
      probability = 0.0;
    }

    entries.emplace_back(label, probability);
    total += probability;
  }

  if (!std::isfinite(total) || total <= 0.0) {
    throw std::runtime_error("PauliTwirling::CalculateTwirledPauliDistribution: invalid probability sum.");
  }

  std::unordered_map<std::string, double> distribution;
  distribution.reserve(entries.size());

  for (const auto& [label, rawProbability] : entries) {
    double probability = rawProbability;
    if (std::abs(total - 1.0) > PAULI_TWIRLING_NORMALIZATION_TOLERANCE) {
      probability /= total;
    }

    if (probability > PAULI_TWIRLING_ZERO_TOLERANCE || label == "I") {
      distribution[label] = probability;
    }
  }

  if (!distribution.contains("I")) {
    distribution["I"] = 0.0;
  }

  return distribution;
}

std::vector<Eigen::MatrixXcd> PauliTwirling::BuildTwirledKrausOperators(
    const std::unordered_map<std::string, double>& distribution,
    std::size_t numQubits) const {
  const auto paulis = GetPauliOperators(numQubits);

  std::vector<Eigen::MatrixXcd> krausOperators;
  krausOperators.reserve(distribution.size());

  for (const auto& [label, probability] : distribution) {
    if (probability < -PAULI_TWIRLING_ZERO_TOLERANCE || !std::isfinite(probability)) {
      throw std::runtime_error("PauliTwirling::BuildTwirledKrausOperators: invalid Pauli probability.");
    }

    if (probability <= PAULI_TWIRLING_ZERO_TOLERANCE) {
      continue;
    }

    const auto pauliIt = paulis.find(label);
    if (pauliIt == paulis.end()) {
      throw std::runtime_error("PauliTwirling::BuildTwirledKrausOperators: unknown Pauli label '" + label + "'.");
    }

    krausOperators.push_back(std::sqrt(probability) * pauliIt->second);
  }

  if (krausOperators.empty()) {
    throw std::runtime_error("PauliTwirling::BuildTwirledKrausOperators: no positive-probability Kraus operators.");
  }

  return krausOperators;
}

std::unique_ptr<ChannelBase> PauliTwirling::Clone() const {
  return std::make_unique<PauliTwirling>(*this);
}
