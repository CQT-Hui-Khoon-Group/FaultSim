////////////////////////////////////////////////////////////
/// @file StochasticStabilizer.cpp
/// @brief Implements a persisted stochastic mixture of stabilizer channels.
///
/// This file implements canonical ratio parsing, indexed ensemble persistence,
/// exact nonnegative distributions, direct sampling, linear metric resolution,
/// and CPTP Kraus construction for @c StochasticStabilizer.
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

StochasticStabilizer::StochasticStabilizer(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier(
              "StochasticStabilizer",
              NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  const std::string normalizedArgs =
      NormalizeArgumentFormat(channelArgs);
  ParseArgs(normalizedArgs);
  SetStabilizerRatios();
}

std::string StochasticStabilizer::NormalizeArgumentFormat(
    const std::string& channelArgs) {
  const std::string normalizedArgs =
      RemoveWhitespace(channelArgs);
  if (normalizedArgs.contains(',')) {
    throw std::invalid_argument(
        "StochasticStabilizer::NormalizeArgumentFormat: commas are not supported.");
  }

  const std::vector<std::string> tokens =
      SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 &&
      tokens.size() != 5) {
    throw std::invalid_argument(
        "StochasticStabilizer::NormalizeArgumentFormat: expected 'n|index' or 'n|index|left|right|correlated'.");
  }

  const std::size_t count = ParseSize(
      tokens[0],
      "StochasticStabilizer stabilizer count");
  const std::size_t index = ParseSize(
      tokens[1],
      "StochasticStabilizer ensemble index");
  if (count == 0 ||
      count > MAXIMUM_STABILIZER_COUNT) {
    throw std::invalid_argument(
        "StochasticStabilizer::NormalizeArgumentFormat: stabilizer count must lie in [1, 29].");
  }

  const std::string baseArgs =
      std::to_string(count) + "|" +
      std::to_string(index);
  if (tokens.size() == 2) {
    return baseArgs;
  }

  std::array<std::size_t, 3> ratios = {0, 0, 0};
  std::size_t ratioTotal = 0;
  std::size_t ratioGcd = 0;
  for (std::size_t ratioIndex = 0;
       ratioIndex < ratios.size();
       ++ratioIndex) {
    ratios[ratioIndex] = ParseSize(
        tokens[ratioIndex + 2],
        "StochasticStabilizer two-qubit family ratio");
    if (ratios[ratioIndex] >
        std::numeric_limits<std::size_t>::max() -
            ratioTotal) {
      throw std::invalid_argument(
          "StochasticStabilizer::NormalizeArgumentFormat: two-qubit family ratio total overflows.");
    }
    ratioTotal += ratios[ratioIndex];
    ratioGcd = std::gcd(
        ratioGcd,
        ratios[ratioIndex]);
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
  if (ratios ==
      std::array<std::size_t, 3>{1, 1, 1}) {
    return baseArgs;
  }

  return baseArgs + "|" +
      std::to_string(ratios[0]) + "|" +
      std::to_string(ratios[1]) + "|" +
      std::to_string(ratios[2]);
}

void StochasticStabilizer::ParseArgs(
    const std::string& channelArgs) {
  const std::vector<std::string> tokens =
      SplitStringEveryDelimiter(channelArgs, '|');
  stabilizerCount = ParseSize(
      tokens[0],
      "StochasticStabilizer stabilizer count");
  identifier = ParseSize(
      tokens[1],
      "StochasticStabilizer ensemble index");

  localLeftWeight = 1.0 / 3.0;
  localRightWeight = 1.0 / 3.0;
  correlatedWeight = 1.0 / 3.0;
  twoQubitSeedKey = "1_1_1";
  if (tokens.size() == 5) {
    const std::size_t leftRatio = ParseSize(
        tokens[2],
        "StochasticStabilizer left family ratio");
    const std::size_t rightRatio = ParseSize(
        tokens[3],
        "StochasticStabilizer right family ratio");
    const std::size_t correlatedRatio = ParseSize(
        tokens[4],
        "StochasticStabilizer correlated family ratio");
    const long double total =
        static_cast<long double>(leftRatio) +
        static_cast<long double>(rightRatio) +
        static_cast<long double>(correlatedRatio);
    localLeftWeight =
        static_cast<double>(leftRatio / total);
    localRightWeight =
        static_cast<double>(rightRatio / total);
    correlatedWeight =
        static_cast<double>(correlatedRatio / total);
    twoQubitSeedKey =
        tokens[2] + "_" + tokens[3] + "_" + tokens[4];
  }
}

void StochasticStabilizer::SetStabilizerRatios() {
  const std::string baseArgs =
      std::to_string(stabilizerCount) + "|" +
      std::to_string(identifier);
  const std::string seedIdentifier =
      ConstructParameterizedIdentifier(
          "StochasticStabilizer",
          baseArgs);
  const std::filesystem::path seedDirectory =
      GetChannelDir() /
      ConstructParameterizedIdentifier(
          "StochasticStabilizer",
          baseArgs,
          "()",
          true);
  const std::filesystem::path seedFile =
      seedDirectory / "StabilizerRatios.bin";

  if (ShouldInvalidateDataCache(
          "Channel",
          GetChannelIdentifier(false)) ||
      ShouldInvalidateDataCache(
          "Channel",
          seedIdentifier)) {
    InvalidateEnsembleCaches();
  }

  if (std::filesystem::exists(seedFile)) {
    try {
      LoadStabilizerRatiosFromFile(seedFile);
      return;
    } catch (const std::runtime_error&) {
      InvalidateEnsembleCaches();
    }
  }

  std::filesystem::create_directories(seedDirectory);
  GenerateRandomStabilizerRatios();
  SaveStabilizerRatiosToFile(seedFile);
}

void StochasticStabilizer::InvalidateEnsembleCaches() const {
  ClearKrausCaches();
  ClearCacheIndexes();
  cachedApproximateQuasiDistributions.clear();
  cachedApproximateSamplingDistributions.clear();
  cachedSamplingDistributions.clear();
  cachedStableChannelDistributionRegions.clear();
  cachedResolvedChannelInfidelities.clear();
  infidelityPerStrengthByQubitCount.clear();
  twoQubitCorrelatedLabels.clear();

  const std::string baseArgs =
      std::to_string(stabilizerCount) + "|" +
      std::to_string(identifier);
  const std::string ensembleName =
      ConstructParameterizedIdentifier(
          "StochasticStabilizer",
          baseArgs,
          "()",
          true);
  const std::filesystem::path channelDirectory =
      GetChannelDir();
  if (!std::filesystem::exists(channelDirectory)) {
    return;
  }

  std::vector<std::filesystem::path> matchingPaths;
  for (const auto& entry :
       std::filesystem::directory_iterator(channelDirectory)) {
    const std::string entryName =
        entry.path().filename().string();
    if (entryName.starts_with(ensembleName)) {
      matchingPaths.push_back(entry.path());
    }
  }
  for (const std::filesystem::path& path : matchingPaths) {
    ClearCachePath(path);
  }
}

void StochasticStabilizer::GenerateRandomStabilizerRatios() {
  std::vector<std::string> availableLabels;
  for (const auto& [label, channelPTM] :
       GetStabilizerChannelPTMs(1)) {
    (void)channelPTM;
    if (label != "I") {
      availableLabels.push_back(label);
    }
  }
  std::sort(
      availableLabels.begin(),
      availableLabels.end());
  if (availableLabels.size() < stabilizerCount) {
    throw std::runtime_error(
        "StochasticStabilizer::GenerateRandomStabilizerRatios: requested more nonidentity channels than are registered.");
  }

  std::random_device randomDevice;
  std::mt19937 generator(randomDevice());
  std::shuffle(
      availableLabels.begin(),
      availableLabels.end(),
      generator);

  std::vector<double> weights(stabilizerCount, 1.0);
  if (stabilizerCount > 1) {
    std::exponential_distribution<double> exponential(1.0);
    long double total = 0.0;
    for (double& weight : weights) {
      do {
        weight = exponential(generator);
      } while (!std::isfinite(weight) ||
               weight <= 0.0);
      total += weight;
    }

    double normalizedTotal = 0.0;
    for (std::size_t weightIndex = 0;
         weightIndex + 1 < weights.size();
         ++weightIndex) {
      weights[weightIndex] =
          static_cast<double>(weights[weightIndex] / total);
      normalizedTotal += weights[weightIndex];
    }
    weights.back() = 1.0 - normalizedTotal;
    if (!std::isfinite(weights.back()) ||
        weights.back() <= 0.0) {
      throw std::runtime_error(
          "StochasticStabilizer::GenerateRandomStabilizerRatios: failed to generate strictly positive normalized weights.");
    }
  }

  stabilizerRatios.clear();
  infidelityPerStrengthByQubitCount.clear();
  for (std::size_t labelIndex = 0;
       labelIndex < stabilizerCount;
       ++labelIndex) {
    stabilizerRatios.emplace(
        availableLabels[labelIndex],
        weights[labelIndex]);
  }
  twoQubitCorrelatedLabels.clear();
}

void StochasticStabilizer::SaveStabilizerRatiosToFile(
    const std::filesystem::path& filePath) const {
  std::vector<std::pair<std::string, double>> sortedRatios(
      stabilizerRatios.begin(),
      stabilizerRatios.end());
  std::sort(
      sortedRatios.begin(),
      sortedRatios.end());

  std::ofstream file(
      filePath,
      std::ios::binary | std::ios::trunc);
  if (!file) {
    throw std::runtime_error(
        "StochasticStabilizer::SaveStabilizerRatiosToFile: unable to open " +
        filePath.string());
  }
  for (const auto& [label, weight] : sortedRatios) {
    const std::size_t labelLength = label.size();
    file.write(
        reinterpret_cast<const char*>(&labelLength),
        sizeof(labelLength));
    file.write(
        label.data(),
        CheckedIntegerCast<std::streamsize>(
            labelLength,
            "StochasticStabilizer ratio label length"));
    file.write(
        reinterpret_cast<const char*>(&weight),
        sizeof(weight));
  }
  if (!file) {
    throw std::runtime_error(
        "StochasticStabilizer::SaveStabilizerRatiosToFile: failed while writing " +
        filePath.string());
  }
}

void StochasticStabilizer::LoadStabilizerRatiosFromFile(
    const std::filesystem::path& filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    throw std::runtime_error(
        "StochasticStabilizer::LoadStabilizerRatiosFromFile: unable to open " +
        filePath.string());
  }

  constexpr std::size_t maximumLabelLength = 1U << 20U;
  std::unordered_map<std::string, double> loadedRatios;
  while (file.peek() != std::char_traits<char>::eof()) {
    std::size_t labelLength = 0;
    if (!file.read(
            reinterpret_cast<char*>(&labelLength),
            sizeof(labelLength)) ||
        labelLength == 0 ||
        labelLength > maximumLabelLength) {
      throw std::runtime_error(
          "StochasticStabilizer::LoadStabilizerRatiosFromFile: invalid label length.");
    }
    std::string label(labelLength, ' ');
    double weight = 0.0;
    if (!file.read(
            label.data(),
            CheckedIntegerCast<std::streamsize>(
                labelLength,
                "StochasticStabilizer ratio label bytes")) ||
        !file.read(
            reinterpret_cast<char*>(&weight),
            sizeof(weight)) ||
        !std::isfinite(weight) ||
        weight <= 0.0 ||
        label == "I" ||
        !GetStabilizerChannelPTMs(1).contains(label) ||
        !loadedRatios.emplace(label, weight).second) {
      throw std::runtime_error(
          "StochasticStabilizer::LoadStabilizerRatiosFromFile: invalid ratio entry.");
    }
  }
  if (!file.eof() ||
      loadedRatios.size() != stabilizerCount) {
    throw std::runtime_error(
        "StochasticStabilizer::LoadStabilizerRatiosFromFile: invalid entry count or trailing data.");
  }

  double weightSum = 0.0;
  for (const auto& [label, weight] : loadedRatios) {
    (void)label;
    weightSum += weight;
  }
  if (!std::isfinite(weightSum) ||
      std::abs(weightSum - 1.0) > 1e-12) {
    throw std::runtime_error(
        "StochasticStabilizer::LoadStabilizerRatiosFromFile: weights do not form a normalized simplex.");
  }

  stabilizerRatios = std::move(loadedRatios);
  twoQubitCorrelatedLabels.clear();
  infidelityPerStrengthByQubitCount.clear();
}

void StochasticStabilizer::GenerateTwoQubitCorrelatedLabels(
    std::mt19937& generator) const {
  std::unordered_set<std::string> selectedLabels;
  for (const auto& [label, weight] : stabilizerRatios) {
    (void)weight;
    selectedLabels.insert(label);
  }

  const auto& layouts =
      GetStabilizerChannelCircuitLayouts(2);
  std::unordered_map<
      std::string,
      std::vector<std::string>>
      candidatesByLabel;
  for (const auto& [twoQubitLabel, layout] : layouts) {
    std::unordered_set<std::string>
        containedSelectedLabels;
    bool allowed = true;
    for (const auto& cycle : layout) {
      for (const auto& [operation, qubits] : cycle) {
        (void)qubits;
        if (operation == "I" ||
            operation == "CNOT" ||
            operation == "iSWAP" ||
            operation == "SWAP") {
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
    for (const std::string& label :
         containedSelectedLabels) {
      candidatesByLabel[label].push_back(
          twoQubitLabel);
    }
  }

  twoQubitCorrelatedLabels.clear();
  infidelityPerStrengthByQubitCount.erase(2);
  std::vector<std::string> orderedLabels(
      selectedLabels.begin(),
      selectedLabels.end());
  std::sort(
      orderedLabels.begin(),
      orderedLabels.end());
  for (const std::string& label : orderedLabels) {
    std::vector<std::string>& candidates =
        candidatesByLabel[label];
    std::sort(
        candidates.begin(),
        candidates.end());
    if (candidates.empty()) {
      throw std::runtime_error(
          "StochasticStabilizer::GenerateTwoQubitCorrelatedLabels: no compatible two-qubit label for " +
          label);
    }
    const std::size_t candidateIndex =
        std::uniform_int_distribution<std::size_t>(
            0,
            candidates.size() - 1)(generator);
    twoQubitCorrelatedLabels[label] =
        candidates[candidateIndex];
  }
}

void StochasticStabilizer::EnsureTwoQubitCorrelatedLabels() const {
  if (!twoQubitCorrelatedLabels.empty() &&
      ValidateTwoQubitCorrelatedLabels()) {
    return;
  }

  const std::string baseArgs =
      std::to_string(stabilizerCount) + "|" +
      std::to_string(identifier);
  const std::string seedIdentifier =
      ConstructParameterizedIdentifier(
          "StochasticStabilizer",
          baseArgs);
  const std::filesystem::path seedDirectory =
      GetChannelDir() /
      ConstructParameterizedIdentifier(
          "StochasticStabilizer",
          baseArgs,
          "()",
          true);
  const std::filesystem::path correlatedDirectory =
      seedDirectory / "TwoQubitSeeds";
  const std::filesystem::path correlatedFile =
      correlatedDirectory /
      ("TwoQubitCorrelatedLabels_" +
       twoQubitSeedKey + ".bin");

  if (ShouldInvalidateDataCache(
          "Channel",
          GetChannelIdentifier(false)) ||
      ShouldInvalidateDataCache(
          "Channel",
          seedIdentifier)) {
    ClearCachePath(correlatedFile);
  }

  if (std::filesystem::exists(correlatedFile)) {
    try {
      LoadTwoQubitCorrelatedLabelsFromFile(
          correlatedFile);
      if (ValidateTwoQubitCorrelatedLabels()) {
        return;
      }
    } catch (const std::runtime_error&) {
    }
    ClearCachePath(correlatedFile);
  }

  std::filesystem::create_directories(
      correlatedDirectory);
  std::random_device randomDevice;
  std::mt19937 generator(randomDevice());
  GenerateTwoQubitCorrelatedLabels(generator);
  if (!ValidateTwoQubitCorrelatedLabels()) {
    twoQubitCorrelatedLabels.clear();
    throw std::runtime_error(
        "StochasticStabilizer::EnsureTwoQubitCorrelatedLabels: generated an invalid correlated-label map.");
  }
  SaveTwoQubitCorrelatedLabelsToFile(
      correlatedFile);
}

bool StochasticStabilizer::ValidateTwoQubitCorrelatedLabels() const {
  if (twoQubitCorrelatedLabels.size() !=
      stabilizerRatios.size()) {
    return false;
  }

  std::unordered_set<std::string> selectedLabels;
  for (const auto& [label, weight] : stabilizerRatios) {
    (void)weight;
    selectedLabels.insert(label);
  }
  const auto& layouts =
      GetStabilizerChannelCircuitLayouts(2);
  for (const auto& [label, twoQubitLabel] :
       twoQubitCorrelatedLabels) {
    if (!selectedLabels.contains(label) ||
        !layouts.contains(twoQubitLabel)) {
      return false;
    }

    bool containsMatchingLabel = false;
    for (const auto& cycle : layouts.at(twoQubitLabel)) {
      for (const auto& [operation, qubits] : cycle) {
        (void)qubits;
        if (operation == "I" ||
            operation == "CNOT" ||
            operation == "iSWAP" ||
            operation == "SWAP") {
          continue;
        }
        if (!selectedLabels.contains(operation)) {
          return false;
        }
        containsMatchingLabel =
            containsMatchingLabel ||
            operation == label;
      }
    }
    if (!containsMatchingLabel) {
      return false;
    }
  }
  return true;
}

void StochasticStabilizer::SaveTwoQubitCorrelatedLabelsToFile(
    const std::filesystem::path& filePath) const {
  std::vector<std::pair<std::string, std::string>>
      sortedLabels(
          twoQubitCorrelatedLabels.begin(),
          twoQubitCorrelatedLabels.end());
  std::sort(
      sortedLabels.begin(),
      sortedLabels.end());

  std::ofstream file(
      filePath,
      std::ios::binary | std::ios::trunc);
  if (!file) {
    throw std::runtime_error(
        "StochasticStabilizer::SaveTwoQubitCorrelatedLabelsToFile: unable to open " +
        filePath.string());
  }
  for (const auto& [label, twoQubitLabel] :
       sortedLabels) {
    const std::size_t labelLength = label.size();
    const std::size_t twoQubitLabelLength =
        twoQubitLabel.size();
    file.write(
        reinterpret_cast<const char*>(&labelLength),
        sizeof(labelLength));
    file.write(
        label.data(),
        CheckedIntegerCast<std::streamsize>(
            labelLength,
            "StochasticStabilizer correlated key bytes"));
    file.write(
        reinterpret_cast<const char*>(&twoQubitLabelLength),
        sizeof(twoQubitLabelLength));
    file.write(
        twoQubitLabel.data(),
        CheckedIntegerCast<std::streamsize>(
            twoQubitLabelLength,
            "StochasticStabilizer correlated value bytes"));
  }
  if (!file) {
    throw std::runtime_error(
        "StochasticStabilizer::SaveTwoQubitCorrelatedLabelsToFile: failed while writing " +
        filePath.string());
  }
}

void StochasticStabilizer::LoadTwoQubitCorrelatedLabelsFromFile(
    const std::filesystem::path& filePath) const {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    throw std::runtime_error(
        "StochasticStabilizer::LoadTwoQubitCorrelatedLabelsFromFile: unable to open " +
        filePath.string());
  }

  constexpr std::size_t maximumLabelLength = 1U << 20U;
  std::unordered_map<std::string, std::string>
      loadedLabels;
  while (file.peek() != std::char_traits<char>::eof()) {
    std::size_t labelLength = 0;
    if (!file.read(
            reinterpret_cast<char*>(&labelLength),
            sizeof(labelLength)) ||
        labelLength == 0 ||
        labelLength > maximumLabelLength) {
      throw std::runtime_error(
          "StochasticStabilizer::LoadTwoQubitCorrelatedLabelsFromFile: invalid key length.");
    }
    std::string label(labelLength, ' ');
    std::size_t valueLength = 0;
    if (!file.read(
            label.data(),
            CheckedIntegerCast<std::streamsize>(
                labelLength,
                "StochasticStabilizer correlated key bytes")) ||
        !file.read(
            reinterpret_cast<char*>(&valueLength),
            sizeof(valueLength)) ||
        valueLength == 0 ||
        valueLength > maximumLabelLength) {
      throw std::runtime_error(
          "StochasticStabilizer::LoadTwoQubitCorrelatedLabelsFromFile: invalid entry.");
    }
    std::string twoQubitLabel(valueLength, ' ');
    if (!file.read(
            twoQubitLabel.data(),
            CheckedIntegerCast<std::streamsize>(
                valueLength,
                "StochasticStabilizer correlated value bytes")) ||
        !loadedLabels.emplace(
            label,
            twoQubitLabel).second) {
      throw std::runtime_error(
          "StochasticStabilizer::LoadTwoQubitCorrelatedLabelsFromFile: invalid correlated-label entry.");
    }
  }
  if (!file.eof() ||
      loadedLabels.size() != stabilizerCount) {
    throw std::runtime_error(
        "StochasticStabilizer::LoadTwoQubitCorrelatedLabelsFromFile: invalid entry count or trailing data.");
  }

  twoQubitCorrelatedLabels =
      std::move(loadedLabels);
  infidelityPerStrengthByQubitCount.erase(2);
}

std::string StochasticStabilizer::BuildLocalLabel(
    const std::string& label,
    bool left) {
  if (!label.empty() &&
      label.front() == 'R') {
    const char axis = label.back();
    const bool negative =
        label.size() > 1 &&
        label[1] == '_';
    if (left) {
      return std::string(negative ? "R_" : "R") +
          axis + "I";
    }
    return std::string(negative ? "R_I" : "RI") +
        axis;
  }
  return left
      ? label + "|I"
      : "I|" + label;
}

std::unordered_map<std::string, double>
StochasticStabilizer::BuildStrengthDistribution(
    double channelStrength,
    std::size_t numQubits) const {
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > 1.0) {
    throw std::invalid_argument(
        "StochasticStabilizer::BuildStrengthDistribution: channel strength must lie in [0, 1].");
  }
  if (numQubits != 1 &&
      numQubits != 2) {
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
    for (const auto& [label, ratio] :
         stabilizerRatios) {
      distribution[label] +=
          channelStrength * ratio;
    }
  } else {
    if (correlatedWeight > 0.0) {
      EnsureTwoQubitCorrelatedLabels();
    }
    for (const auto& [label, ratio] :
         stabilizerRatios) {
      const double weightedRatio =
          channelStrength * ratio;
      if (localLeftWeight > 0.0) {
        distribution[BuildLocalLabel(label, true)] +=
            weightedRatio * localLeftWeight;
      }
      if (localRightWeight > 0.0) {
        distribution[BuildLocalLabel(label, false)] +=
            weightedRatio * localRightWeight;
      }
      if (correlatedWeight > 0.0) {
        distribution[twoQubitCorrelatedLabels.at(label)] +=
            weightedRatio * correlatedWeight;
      }
    }
  }

  double probabilitySum = 0.0;
  for (const auto& [label, probability] : distribution) {
    (void)label;
    if (!std::isfinite(probability) ||
        probability < 0.0) {
      throw std::runtime_error(
          "StochasticStabilizer::BuildStrengthDistribution: generated an invalid probability.");
    }
    probabilitySum += probability;
  }
  if (!std::isfinite(probabilitySum) ||
      std::abs(probabilitySum - 1.0) > 1e-12) {
    throw std::runtime_error(
        "StochasticStabilizer::BuildStrengthDistribution: probabilities are not normalized.");
  }
  return distribution;
}

Eigen::MatrixXd StochasticStabilizer::GenerateChannelPTM(
    double channelStrength,
    std::size_t numQubits) const {
  if (numQubits == 0) {
    throw std::invalid_argument(
        "StochasticStabilizer::GenerateChannelPTM: channel arity must be positive.");
  }
  if (numQubits > 2) {
    return ExtendChannel(
        GenerateChannelPTM(channelStrength, 1),
        numQubits);
  }

  const auto distribution =
      BuildStrengthDistribution(
          channelStrength,
          numQubits);
  const auto& stabilizerChannelPTMs =
      GetStabilizerChannelPTMs(numQubits);
  const Eigen::Index dimension =
      stabilizerChannelPTMs.at("I").rows();
  Eigen::MatrixXd channelPTM =
      Eigen::MatrixXd::Zero(
          dimension,
          dimension);
  for (const auto& [label, probability] :
       distribution) {
    if (!stabilizerChannelPTMs.contains(label)) {
      throw std::runtime_error(
          "StochasticStabilizer::GenerateChannelPTM: unknown stabilizer label '" +
          label + "'.");
    }
    channelPTM +=
        probability *
        stabilizerChannelPTMs.at(label);
  }
  return channelPTM;
}

std::vector<Eigen::MatrixXcd>
StochasticStabilizer::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  const Eigen::MatrixXd channelPTM =
      GenerateChannelPTM(
          channelStrength,
          numQubits);
  const Eigen::MatrixXcd choiMatrix =
      ConstructChoiFromPTM(channelPTM);
  std::vector<Eigen::MatrixXcd> krausOperators =
      ConstructKrausFromChoi(choiMatrix);
  if (krausOperators.empty()) {
    throw std::runtime_error(
        "StochasticStabilizer::GenerateKrausOperators: Choi conversion returned no Kraus operators.");
  }

  const Eigen::Index dimension =
      krausOperators.front().rows();
  Eigen::MatrixXcd completeness =
      Eigen::MatrixXcd::Zero(
          dimension,
          dimension);
  for (const Eigen::MatrixXcd& krausOperator :
       krausOperators) {
    if (krausOperator.rows() != dimension ||
        krausOperator.cols() != dimension ||
        !krausOperator.allFinite()) {
      throw std::runtime_error(
          "StochasticStabilizer::GenerateKrausOperators: invalid Kraus dimensions or entries.");
    }
    completeness +=
        krausOperator.adjoint() *
        krausOperator;
  }
  if (!completeness.isApprox(
          Eigen::MatrixXcd::Identity(
              dimension,
              dimension),
          1e-9)) {
    throw std::runtime_error(
        "StochasticStabilizer::GenerateKrausOperators: Kraus operators are incomplete.");
  }
  return krausOperators;
}

std::unordered_map<std::string, double>
StochasticStabilizer::GetQuasiDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (approximationTolerance != 0.0) {
    return ChannelBase::GetQuasiDistribution(
        channelInfidelity,
        numQubits,
        approximationTolerance);
  }
  if (numQubits != 1 &&
      numQubits != 2) {
    return ChannelBase::GetQuasiDistribution(
        channelInfidelity,
        numQubits,
        approximationTolerance);
  }

  const std::int64_t infidelityLane =
      QuantizeDouble(channelInfidelity);
  if (HasCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane)) {
    try {
      const auto cachedDistribution =
          LoadQuasiDistributionFromFile(
              channelInfidelity,
              numQubits);
      double probabilitySum = 0.0;
      bool valid = !cachedDistribution.empty();
      for (const auto& [label, probability] :
           cachedDistribution) {
        valid = valid &&
            !label.empty() &&
            std::isfinite(probability) &&
            probability >= 0.0;
        probabilitySum += probability;
      }
      if (valid &&
          std::isfinite(probabilitySum) &&
          std::abs(probabilitySum - 1.0) <= 1e-12) {
        return cachedDistribution;
      }
      SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, false);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, false);
    }
  }

  const double channelStrength =
      GetStrength(
          channelInfidelity,
          numQubits);
  auto distribution =
      BuildStrengthDistribution(
          channelStrength,
          numQubits);
  SaveQuasiDistributionToFile(
      channelInfidelity,
      numQubits,
      distribution);
  SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, true);
  return distribution;
}

const std::unordered_map<std::string, double>&
StochasticStabilizer::GetSamplingDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (approximationTolerance != 0.0) {
    return ChannelBase::GetSamplingDistribution(
        channelInfidelity,
        numQubits,
        approximationTolerance);
  }
  if (numQubits != 1 &&
      numQubits != 2) {
    return ChannelBase::GetSamplingDistribution(
        channelInfidelity,
        numQubits,
        approximationTolerance);
  }

  const std::int64_t infidelityLane =
      QuantizeDouble(channelInfidelity);
  auto& arityCache =
      cachedSamplingDistributions[numQubits];
  const auto cachedIt =
      arityCache.find(infidelityLane);
  if (cachedIt != arityCache.end()) {
    return cachedIt->second;
  }

  const auto quasiDistribution =
      GetQuasiDistribution(
          channelInfidelity,
          numQubits);
  if (HasCachedIndex(CacheIndex::SamplingDistribution, numQubits, infidelityLane)) {
    try {
      auto storedDistribution =
          LoadSamplingDistributionFromFile(
              channelInfidelity,
              numQubits);
      if (storedDistribution == quasiDistribution) {
        return arityCache.insert_or_assign(
            infidelityLane,
            std::move(storedDistribution)).first->second;
      }
    } catch (const std::runtime_error&) {
    }
    SetCachedIndex(CacheIndex::SamplingDistribution, numQubits, infidelityLane, false);
  }

  SaveSamplingDistributionToFile(
      channelInfidelity,
      numQubits,
      quasiDistribution);
  SetCachedIndex(CacheIndex::SamplingDistribution, numQubits, infidelityLane, true);
  return arityCache.insert_or_assign(
      infidelityLane,
      quasiDistribution).first->second;
}

bool StochasticStabilizer::
HasParameterIndependentConditionalDistribution(
    std::size_t numQubits) const {
  return numQubits == 1 ||
      numQubits == 2;
}

std::pair<double, double>
StochasticStabilizer::GetInfidelityPerStrength(
    std::size_t numQubits) const {
  const auto cachedIt =
      infidelityPerStrengthByQubitCount.find(
          numQubits);
  if (cachedIt !=
      infidelityPerStrengthByQubitCount.end()) {
    return cachedIt->second;
  }
  if (numQubits != 1 &&
      numQubits != 2) {
    throw std::invalid_argument(
        "StochasticStabilizer::GetInfidelityPerStrength: direct calibration supports only one and two qubits.");
  }

  const std::vector<Eigen::MatrixXcd> endpointKraus =
      GenerateKrausOperators(1.0, numQubits);
  const double wrstSlope =
      CalculateChannelInfidelity(endpointKraus);
  const double averageSlope =
      CalculateAverageChannelInfidelity(endpointKraus);
  if (!std::isfinite(wrstSlope) ||
      wrstSlope <= 0.0 ||
      !std::isfinite(averageSlope) ||
      averageSlope <= 0.0) {
    throw std::runtime_error(
        "StochasticStabilizer::GetInfidelityPerStrength: endpoint calibration produced an invalid slope.");
  }

  const auto slopes =
      std::make_pair(
          wrstSlope,
          averageSlope);
  infidelityPerStrengthByQubitCount[numQubits] =
      slopes;
  return slopes;
}

double StochasticStabilizer::
ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 &&
      numQubits != 2) {
    return ChannelBase::
        ComputeChannelStrengthAtTargetInfidelity(
            targetInfidelity,
            numQubits);
  }
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetInfidelity: target must lie in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstSlope, averageSlope] =
      GetInfidelityPerStrength(numQubits);
  (void)averageSlope;
  const double channelStrength =
      targetInfidelity / wrstSlope;
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > 1.0 + 1e-12) {
    throw std::runtime_error(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetInfidelity: target exceeds the reachable WRST range.");
  }
  return std::clamp(
      channelStrength,
      0.0,
      1.0);
}

double StochasticStabilizer::
ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 &&
      numQubits != 2) {
    return ChannelBase::
        ComputeChannelStrengthAtTargetAverageInfidelity(
            targetInfidelity,
            numQubits);
  }
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetAverageInfidelity: target must lie in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstSlope, averageSlope] =
      GetInfidelityPerStrength(numQubits);
  (void)wrstSlope;
  const double channelStrength =
      targetInfidelity / averageSlope;
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > 1.0 + 1e-12) {
    throw std::runtime_error(
        "StochasticStabilizer::ComputeChannelStrengthAtTargetAverageInfidelity: target exceeds the reachable average-infidelity range.");
  }
  return std::clamp(
      channelStrength,
      0.0,
      1.0);
}

double StochasticStabilizer::ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  if (numQubits != 1 &&
      numQubits != 2) {
    return ChannelBase::ResolveChannelInfidelity(
        noiseParameter,
        numQubits,
        physicalMetric);
  }
  if (physicalMetric == "ChannelInfidelity" ||
      physicalMetric == "ChannelInfidelity(WRST)") {
    return noiseParameter;
  }
  if (physicalMetric != "ChannelInfidelity(AVG)") {
    return ChannelBase::ResolveChannelInfidelity(
        noiseParameter,
        numQubits,
        physicalMetric);
  }
  if (noiseParameter == 0.0) {
    cachedResolvedChannelInfidelities[physicalMetric]
        [numQubits][QuantizeDouble(noiseParameter)] = 0.0;
    cachedChannelStrengths[numQubits]
        [QuantizeDouble(0.0)] = 0.0;
    return 0.0;
  }

  const double channelStrength =
      ComputeChannelStrengthAtTargetAverageInfidelity(
          noiseParameter,
          numQubits);
  const auto [wrstSlope, averageSlope] =
      GetInfidelityPerStrength(numQubits);
  (void)averageSlope;
  const double resolvedWrstInfidelity =
      channelStrength * wrstSlope;
  cachedResolvedChannelInfidelities[physicalMetric]
      [numQubits][QuantizeDouble(noiseParameter)] =
      resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits]
      [QuantizeDouble(resolvedWrstInfidelity)] =
      channelStrength;
  return resolvedWrstInfidelity;
}

std::unique_ptr<ChannelBase>
StochasticStabilizer::Clone() const {
  return std::make_unique<StochasticStabilizer>(*this);
}
