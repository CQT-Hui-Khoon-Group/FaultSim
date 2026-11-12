////////////////////////////////////////////////////////////
/// @file StochasticStabilizer.cpp
/// @brief Implements an identifier-generated stochastic mixture of stabilizer channels.
///
/// WRST denotes the worst-case channel infidelity.
///
/// This file implements canonical ratio parsing, identifier-derived ensemble generation,
/// exact nonnegative distributions, direct sampling, linear metric resolution,
/// and completely positive and trace-preserving (CPTP) Kraus construction for @c StochasticStabilizer.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "StochasticStabilizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Allowed deviation from one of the summed probabilities of a direct or cached distribution.
////////////////////////////////////////////////////////////
static constexpr double PROBABILITY_NORMALIZATION_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative precision with which a generated Kraus set must satisfy completeness.
////////////////////////////////////////////////////////////
static constexpr double KRAUS_COMPLETENESS_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Rounding allowance above one for a resolved channel strength.
////////////////////////////////////////////////////////////
static constexpr double REACHABLE_STRENGTH_TOLERANCE = 1e-12;

StochasticStabilizer::StochasticStabilizer(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier("StochasticStabilizer", NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  const std::string normalizedArgs = NormalizeArgumentFormat(channelArgs);
  ParseArgs(normalizedArgs);
  ClearRequestedFamilyCaches(GetBaseIdentifier());
  GenerateRandomStabilizerRatios();
}

std::string StochasticStabilizer::NormalizeArgumentFormat(const std::string& channelArgs) {
  const std::string normalizedArgs = RemoveWhitespace(channelArgs);
  if (normalizedArgs.contains(',')) {
    throw std::invalid_argument("StochasticStabilizer::NormalizeArgumentFormat: commas are not supported.");
  }

  const std::vector<std::string> tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument(
        "StochasticStabilizer::NormalizeArgumentFormat: expected 'n|index' or 'n|index|left|right|correlated'.");
  }

  const std::size_t count = ParseSize(tokens[0], "StochasticStabilizer stabilizer count");
  const std::size_t index = ParseSize(tokens[1], "StochasticStabilizer ensemble index");
  if (count == 0 || count > MAXIMUM_STABILIZER_COUNT) {
    throw std::invalid_argument("StochasticStabilizer::NormalizeArgumentFormat: stabilizer count must lie in [1, 29].");
  }

  const std::string baseArgs = std::to_string(count) + "|" + std::to_string(index);
  if (tokens.size() == 2) {
    return baseArgs;
  }

  std::array<std::size_t, 3> ratios = {0, 0, 0};
  std::size_t ratioTotal = 0;
  std::size_t ratioGcd = 0;
  for (std::size_t ratioIndex = 0; ratioIndex < ratios.size(); ++ratioIndex) {
    ratios[ratioIndex] = ParseSize(tokens[ratioIndex + 2], "StochasticStabilizer two-qubit family ratio");
    if (ratios[ratioIndex] > std::numeric_limits<std::size_t>::max() - ratioTotal) {
      throw std::invalid_argument(
          "StochasticStabilizer::NormalizeArgumentFormat: two-qubit family ratio total overflows.");
    }
    ratioTotal += ratios[ratioIndex];
    ratioGcd = std::gcd(ratioGcd, ratios[ratioIndex]);
  }
  if (ratioTotal == 0) {
    throw std::invalid_argument(
        "StochasticStabilizer::NormalizeArgumentFormat: two-qubit family ratios cannot all be zero.");
  }
  if (ratioGcd > 1) {
    for (std::size_t& ratio : ratios) {
      ratio /= ratioGcd;
    }
  }
  if (ratios == std::array<std::size_t, 3>{1, 1, 1}) {
    return baseArgs;
  }

  return baseArgs + "|" + std::to_string(ratios[0]) + "|" + std::to_string(ratios[1]) + "|" + std::to_string(ratios[2]);
}

void StochasticStabilizer::ParseArgs(const std::string& channelArgs) {
  const std::vector<std::string> tokens = SplitStringEveryDelimiter(channelArgs, '|');
  stabilizerCount = ParseSize(tokens[0], "StochasticStabilizer stabilizer count");
  identifier = ParseSize(tokens[1], "StochasticStabilizer ensemble index");

  localLeftWeight = 1.0 / 3.0;
  localRightWeight = 1.0 / 3.0;
  correlatedWeight = 1.0 / 3.0;
  twoQubitWeightKey = "1_1_1";
  if (tokens.size() == 5) {
    const std::size_t leftRatio = ParseSize(tokens[2], "StochasticStabilizer left family ratio");
    const std::size_t rightRatio = ParseSize(tokens[3], "StochasticStabilizer right family ratio");
    const std::size_t correlatedRatio = ParseSize(tokens[4], "StochasticStabilizer correlated family ratio");
    const double total =
        static_cast<double>(leftRatio) + static_cast<double>(rightRatio) + static_cast<double>(correlatedRatio);
    localLeftWeight = static_cast<double>(leftRatio) / total;
    localRightWeight = static_cast<double>(rightRatio) / total;
    correlatedWeight = static_cast<double>(correlatedRatio) / total;
    twoQubitWeightKey = tokens[2] + "_" + tokens[3] + "_" + tokens[4];
  }
}

std::string StochasticStabilizer::GetBaseIdentifier() const {
  return ConstructParameterizedIdentifier(
      "StochasticStabilizer", std::to_string(stabilizerCount) + "|" + std::to_string(identifier));
}

void StochasticStabilizer::GenerateRandomStabilizerRatios() {
  std::vector<std::string> availableLabels;
  for (const auto& [label, channelPTM] : GetStabilizerChannelPTMs(1)) {
    (void)channelPTM;
    if (label != "I") {
      availableLabels.push_back(label);
    }
  }
  std::sort(availableLabels.begin(), availableLabels.end());
  if (availableLabels.size() < stabilizerCount) {
    throw std::runtime_error(
        "StochasticStabilizer::GenerateRandomStabilizerRatios: requested more nonidentity channels than are "
        "registered.");
  }

  std::mt19937_64 engine(DeriveSeed(GetBaseIdentifier()));
  ChannelBaseShuffleLabels(availableLabels, engine);

  const std::vector<double> weights = ChannelBaseDrawSimplexWeights(stabilizerCount, engine);

  stabilizerRatios.clear();
  infidelityPerStrengthByQubitCount.clear();
  for (std::size_t labelIndex = 0; labelIndex < stabilizerCount; ++labelIndex) {
    stabilizerRatios.emplace(availableLabels[labelIndex], weights[labelIndex]);
  }
  twoQubitCorrelatedLabels.clear();
}

void StochasticStabilizer::GenerateTwoQubitCorrelatedLabels(std::mt19937_64& engine) const {
  std::unordered_set<std::string> selectedLabels;
  for (const auto& [label, weight] : stabilizerRatios) {
    (void)weight;
    selectedLabels.insert(label);
  }

  const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
  std::unordered_map<std::string, std::vector<std::string>> candidatesByLabel;
  for (const auto& [twoQubitLabel, layout] : layouts) {
    std::unordered_set<std::string> containedSelectedLabels;
    bool allowed = true;
    for (const auto& cycle : layout) {
      for (const auto& [operation, qubits] : cycle) {
        (void)qubits;
        if (operation == "I" || operation == "CNOT" || operation == "SWAP") {
          continue;
        }
        if (!selectedLabels.contains(operation)) {
          allowed = false;
          break;
        }
        containedSelectedLabels.insert(operation);
      }
      if (!allowed) {
        break;
      }
    }
    if (!allowed) {
      continue;
    }
    for (const std::string& label : containedSelectedLabels) {
      candidatesByLabel[label].push_back(twoQubitLabel);
    }
  }

  twoQubitCorrelatedLabels.clear();
  infidelityPerStrengthByQubitCount.erase(2);
  std::vector<std::string> orderedLabels(selectedLabels.begin(), selectedLabels.end());
  std::sort(orderedLabels.begin(), orderedLabels.end());
  for (const std::string& label : orderedLabels) {
    std::vector<std::string>& candidates = candidatesByLabel[label];
    std::sort(candidates.begin(), candidates.end());
    if (candidates.empty()) {
      throw std::runtime_error(
          "StochasticStabilizer::GenerateTwoQubitCorrelatedLabels: no compatible two-qubit label for " + label);
    }
    twoQubitCorrelatedLabels[label] = candidates[DrawIndex(engine, candidates.size())];
  }
}

void StochasticStabilizer::EnsureTwoQubitCorrelatedLabels() const {
  if (!twoQubitCorrelatedLabels.empty()) {
    return;
  }

  std::mt19937_64 engine(
      DeriveSeed(GetBaseIdentifier() + std::string(CHANNEL_TWO_QUBIT_IDENTITY_SUFFIX) + twoQubitWeightKey));
  GenerateTwoQubitCorrelatedLabels(engine);
  if (!ValidateTwoQubitCorrelatedLabels()) {
    twoQubitCorrelatedLabels.clear();
    throw std::runtime_error(
        "StochasticStabilizer::EnsureTwoQubitCorrelatedLabels: generated an invalid correlated-label map for " +
        GetChannelIdentifier() + ".");
  }
}

bool StochasticStabilizer::ValidateTwoQubitCorrelatedLabels() const {
  if (twoQubitCorrelatedLabels.size() != stabilizerRatios.size()) {
    return false;
  }

  std::unordered_set<std::string> selectedLabels;
  for (const auto& [label, weight] : stabilizerRatios) {
    (void)weight;
    selectedLabels.insert(label);
  }
  const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
  for (const auto& [label, twoQubitLabel] : twoQubitCorrelatedLabels) {
    if (!selectedLabels.contains(label) || !layouts.contains(twoQubitLabel)) {
      return false;
    }

    bool containsMatchingLabel = false;
    for (const auto& cycle : layouts.at(twoQubitLabel)) {
      for (const auto& [operation, qubits] : cycle) {
        (void)qubits;
        if (operation == "I" || operation == "CNOT" || operation == "SWAP") {
          continue;
        }
        if (!selectedLabels.contains(operation)) {
          return false;
        }
        containsMatchingLabel = (containsMatchingLabel || operation == label);
      }
    }
    if (!containsMatchingLabel) {
      return false;
    }
  }
  return true;
}

std::string StochasticStabilizer::BuildLocalLabel(const std::string& label, bool left) {
  if (!label.empty() && label.front() == 'R') {
    const char axis = label.back();
    const bool negative = (label.size() > 1 && label[1] == '_');
    if (left) {
      return std::string(negative ? "R_" : "R") + axis + "I";
    }
    return std::string(negative ? "R_I" : "RI") + axis;
  }
  return left ? label + "|I" : "I|" + label;
}

std::unordered_map<std::string, double> StochasticStabilizer::BuildStrengthDistribution(
    double channelStrength,
    std::size_t numQubits) const {
  if (channelStrength < 0.0 || channelStrength > 1.0) {
    throw std::invalid_argument(
        "StochasticStabilizer::BuildStrengthDistribution: channel strength must lie in [0, 1].");
  }
  if (numQubits != 1 && numQubits != 2) {
    throw std::invalid_argument(
        "StochasticStabilizer::BuildStrengthDistribution: direct distributions support only one and two qubits.");
  }
  if (stabilizerRatios.size() != stabilizerCount) {
    throw std::runtime_error(
        "StochasticStabilizer::BuildStrengthDistribution: stabilizer ensemble is not initialized.");
  }

  std::unordered_map<std::string, double> distribution;
  distribution["I"] = 1.0 - channelStrength;
  if (channelStrength == 0.0) {
    return distribution;
  }

  if (numQubits == 1) {
    for (const auto& [label, ratio] : stabilizerRatios) {
      distribution[label] += channelStrength * ratio;
    }
  } else {
    if (correlatedWeight > 0.0) {
      EnsureTwoQubitCorrelatedLabels();
    }
    for (const auto& [label, ratio] : stabilizerRatios) {
      const double weightedRatio = channelStrength * ratio;
      if (localLeftWeight > 0.0) {
        distribution[BuildLocalLabel(label, true)] += weightedRatio * localLeftWeight;
      }
      if (localRightWeight > 0.0) {
        distribution[BuildLocalLabel(label, false)] += weightedRatio * localRightWeight;
      }
      if (correlatedWeight > 0.0) {
        distribution[twoQubitCorrelatedLabels.at(label)] += weightedRatio * correlatedWeight;
      }
    }
  }

  double probabilitySum = 0.0;
  for (const auto& [label, probability] : distribution) {
    (void)label;
    if (probability < 0.0) {
      throw std::runtime_error("StochasticStabilizer::BuildStrengthDistribution: generated an invalid probability.");
    }
    probabilitySum += probability;
  }
  if (std::abs(probabilitySum - 1.0) > PROBABILITY_NORMALIZATION_TOLERANCE) {
    throw std::runtime_error("StochasticStabilizer::BuildStrengthDistribution: probabilities are not normalized.");
  }
  return distribution;
}

Eigen::MatrixXd StochasticStabilizer::GenerateChannelPTM(double channelStrength, std::size_t numQubits) const {
  if (numQubits == 0) {
    throw std::invalid_argument("StochasticStabilizer::GenerateChannelPTM: channel arity must be positive.");
  }
  if (numQubits > 2) {
    return ExtendChannel(GenerateChannelPTM(channelStrength, 1), numQubits);
  }

  const auto distribution = BuildStrengthDistribution(channelStrength, numQubits);
  const auto& stabilizerChannelPTMs = GetStabilizerChannelPTMs(numQubits);
  const Eigen::Index dimension = stabilizerChannelPTMs.at("I").rows();
  Eigen::MatrixXd channelPTM = Eigen::MatrixXd::Zero(dimension, dimension);
  for (const auto& [label, probability] : distribution) {
    if (!stabilizerChannelPTMs.contains(label)) {
      throw std::runtime_error("StochasticStabilizer::GenerateChannelPTM: unknown stabilizer label '" + label + "'.");
    }
    channelPTM += probability * stabilizerChannelPTMs.at(label);
  }
  return channelPTM;
}

std::vector<Eigen::MatrixXcd> StochasticStabilizer::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  const Eigen::MatrixXd channelPTM = GenerateChannelPTM(channelStrength, numQubits);
  const Eigen::MatrixXcd choiMatrix = ConstructChoiFromPTM(channelPTM);
  std::vector<Eigen::MatrixXcd> krausOperators = ConstructKrausFromChoi(choiMatrix);
  if (krausOperators.empty()) {
    throw std::runtime_error(
        "StochasticStabilizer::GenerateKrausOperators: Choi conversion returned no Kraus operators.");
  }

  const Eigen::Index dimension = krausOperators.front().rows();
  Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(dimension, dimension);
  for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
    if (krausOperator.rows() != dimension || krausOperator.cols() != dimension) {
      throw std::runtime_error("StochasticStabilizer::GenerateKrausOperators: invalid Kraus dimensions.");
    }
    completeness += krausOperator.adjoint() * krausOperator;
  }
  if (!completeness.isApprox(Eigen::MatrixXcd::Identity(dimension, dimension), KRAUS_COMPLETENESS_TOLERANCE)) {
    throw std::runtime_error("StochasticStabilizer::GenerateKrausOperators: Kraus operators are incomplete.");
  }
  return krausOperators;
}

std::unordered_map<std::string, double> StochasticStabilizer::GetQuasiDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (approximationTolerance != 0.0) {
    return ChannelBase::GetQuasiDistribution(channelInfidelity, numQubits, approximationTolerance);
  }
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::GetQuasiDistribution(channelInfidelity, numQubits, approximationTolerance);
  }

  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  if (HasCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane)) {
    try {
      const auto cachedDistribution = LoadQuasiDistributionFromFile(channelInfidelity, numQubits);
      double probabilitySum = 0.0;
      bool valid = (!cachedDistribution.empty());
      for (const auto& [label, probability] : cachedDistribution) {
        valid = (valid && !label.empty() && probability >= 0.0);
        probabilitySum += probability;
      }
      if (valid && std::abs(probabilitySum - 1.0) <= PROBABILITY_NORMALIZATION_TOLERANCE) {
        return cachedDistribution;
      }
      SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, false);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, false);
    }
  }

  const double channelStrength = GetStrength(channelInfidelity, numQubits);
  auto distribution = BuildStrengthDistribution(channelStrength, numQubits);
  SaveQuasiDistributionToFile(channelInfidelity, numQubits, distribution);
  SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, true);
  return distribution;
}

const std::unordered_map<std::string, double>& StochasticStabilizer::GetSamplingDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (approximationTolerance != 0.0) {
    return ChannelBase::GetSamplingDistribution(channelInfidelity, numQubits, approximationTolerance);
  }
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::GetSamplingDistribution(channelInfidelity, numQubits, approximationTolerance);
  }

  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& arityCache = cachedSamplingDistributions[numQubits];
  const auto cachedIt = arityCache.find(infidelityLane);
  if (cachedIt != arityCache.end()) {
    return cachedIt->second;
  }

  const auto quasiDistribution = GetQuasiDistribution(channelInfidelity, numQubits);
  if (HasCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, infidelityLane)) {
    try {
      auto storedDistribution = LoadSamplingDistributionFromFile(channelInfidelity, numQubits);
      if (storedDistribution == quasiDistribution) {
        return arityCache.insert_or_assign(infidelityLane, std::move(storedDistribution)).first->second;
      }
    } catch (const std::runtime_error&) {
    }
    SetCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, infidelityLane, false);
  }

  SaveSamplingDistributionToFile(channelInfidelity, numQubits, quasiDistribution);
  SetCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, infidelityLane, true);
  return arityCache.insert_or_assign(infidelityLane, quasiDistribution).first->second;
}

bool StochasticStabilizer::HasParameterIndependentConditionalDistribution(std::size_t numQubits) const {
  return numQubits == 1 || numQubits == 2;
}

bool StochasticStabilizer::ComputesQuasiDistributionDirectly(std::size_t numQubits) const {
  return numQubits == 1 || numQubits == 2;
}

std::pair<double, double> StochasticStabilizer::GetInfidelityPerStrength(std::size_t numQubits) const {
  const auto cachedIt = infidelityPerStrengthByQubitCount.find(numQubits);
  if (cachedIt != infidelityPerStrengthByQubitCount.end()) {
    return cachedIt->second;
  }
  if (numQubits != 1 && numQubits != 2) {
    throw std::invalid_argument(
        "StochasticStabilizer::GetInfidelityPerStrength: direct calibration supports only one and two qubits.");
  }

  const std::vector<Eigen::MatrixXcd> endpointKraus = GenerateKrausOperators(1.0, numQubits);
  const double wrstSlope = CalculateChannelInfidelity(endpointKraus);
  const double averageSlope = CalculateAverageChannelInfidelity(endpointKraus);
  if (wrstSlope <= 0.0 || averageSlope <= 0.0) {
    throw std::runtime_error(
        "StochasticStabilizer::GetInfidelityPerStrength: endpoint calibration produced an invalid slope.");
  }

  const auto slopes = std::make_pair(wrstSlope, averageSlope);
  infidelityPerStrengthByQubitCount[numQubits] = slopes;
  return slopes;
}

double StochasticStabilizer::ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits)
    const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, numQubits);
  }
  if (targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetInfidelity: target must lie in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstSlope, averageSlope] = GetInfidelityPerStrength(numQubits);
  (void)averageSlope;
  const double channelStrength = targetInfidelity / wrstSlope;
  if (channelStrength < 0.0 || channelStrength > 1.0 + REACHABLE_STRENGTH_TOLERANCE) {
    throw std::runtime_error(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetInfidelity: target exceeds the reachable WRST range.");
  }
  return std::clamp(channelStrength, 0.0, 1.0);
}

double StochasticStabilizer::ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(targetInfidelity, numQubits);
  }
  if (targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetAverageInfidelity: target must lie in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstSlope, averageSlope] = GetInfidelityPerStrength(numQubits);
  (void)wrstSlope;
  const double channelStrength = targetInfidelity / averageSlope;
  if (channelStrength < 0.0 || channelStrength > 1.0 + REACHABLE_STRENGTH_TOLERANCE) {
    throw std::runtime_error(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetAverageInfidelity: target exceeds the reachable "
        "average-infidelity range.");
  }
  return std::clamp(channelStrength, 0.0, 1.0);
}

double StochasticStabilizer::ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ResolveChannelInfidelity(noiseParameter, numQubits, physicalMetric);
  }
  if (physicalMetric == "ChannelInfidelity" || physicalMetric == "ChannelInfidelity(WRST)") {
    return noiseParameter;
  }
  if (physicalMetric != "ChannelInfidelity(AVG)") {
    return ChannelBase::ResolveChannelInfidelity(noiseParameter, numQubits, physicalMetric);
  }
  if (noiseParameter == 0.0) {
    cachedResolvedChannelInfidelities[physicalMetric][numQubits][QuantizeDouble(noiseParameter)] = 0.0;
    cachedChannelStrengths[numQubits][QuantizeDouble(0.0)] = 0.0;
    return 0.0;
  }

  const double channelStrength = ComputeChannelStrengthAtTargetAverageInfidelity(noiseParameter, numQubits);
  const auto [wrstSlope, averageSlope] = GetInfidelityPerStrength(numQubits);
  (void)averageSlope;
  const double resolvedWrstInfidelity = channelStrength * wrstSlope;
  cachedResolvedChannelInfidelities[physicalMetric][numQubits][QuantizeDouble(noiseParameter)] = resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits][QuantizeDouble(resolvedWrstInfidelity)] = channelStrength;
  return resolvedWrstInfidelity;
}

std::unique_ptr<ChannelBase> StochasticStabilizer::Clone() const {
  return std::make_unique<StochasticStabilizer>(*this);
}
