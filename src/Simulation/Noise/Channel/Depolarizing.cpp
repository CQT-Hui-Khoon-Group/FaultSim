////////////////////////////////////////////////////////////
/// @file Depolarizing.cpp
/// @brief Implementation of the Depolarizing class for customizable depolarizing noise model.
///
/// This file contains the implementation of the Depolarizing class methods,
/// which implements a customizable depolarizing noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Depolarizing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

Depolarizing::Depolarizing(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(ConstructParameterizedIdentifier("Depolarizing", NormalizeArgumentFormat(channelArgs)), noiseRange) {
  pauliRatios = ParsePauliRatios(NormalizeArgumentFormat(channelArgs));
}

std::unordered_map<std::string, std::size_t> Depolarizing::ParsePauliRatios(
    const std::string& channelArgs) {
  std::unordered_map<std::string, std::size_t> pauliRatios = {{"X", 1}, {"Y", 1}, {"Z", 1}};

  const std::string normalizedChannelArgs = RemoveWhitespace(channelArgs);

  if (!normalizedChannelArgs.empty()) {
    pauliRatios = {{"X", 0}, {"Y", 0}, {"Z", 0}};

    std::size_t theGCD = 0;
    auto pauliArgs = SplitStringEveryDelimiter(normalizedChannelArgs, '|');
    for (const auto& pauliArg : pauliArgs) {
      auto [pauli, ratio] = SplitStringFirstDelimiter(pauliArg, ':');
      std::size_t ratioValue = 1;
      if (!ratio.empty()) {
        ratioValue = ParseSize(ratio, "Depolarizing::ParsePauliRatios ratio");
      }
      if (pauliRatios.contains(std::string(1, std::toupper(pauli[0])))) {
        pauliRatios[std::string(1, std::toupper(pauli[0]))] = ratioValue;
      } else {
        throw std::invalid_argument("Depolarizing::ParsePauliRatios: Unrecognized Pauli operator: " + pauli);
      }
      theGCD = std::gcd(theGCD, ratioValue);
    }

    bool allZero = true;
    for (auto& [pauli, ratio] : pauliRatios) {
      if (theGCD != 0 && ratio != 0) {
        ratio /= theGCD;
      }
      if (ratio != 0) {
        allZero = false;
      }
    }
    if (allZero) {
      throw std::invalid_argument("Depolarizing::ParsePauliRatios: All Pauli ratios cannot be zero");
    }
  }

  return pauliRatios;
}

std::string Depolarizing::NormalizeArgumentFormat(
    const std::string& channelArgs) {
  const auto pauliRatios = ParsePauliRatios(channelArgs);
  std::string normalizedArgs;
  if (pauliRatios.at("X") != 0) {
    normalizedArgs += "X:" + std::to_string(pauliRatios.at("X"));
  }
  if (pauliRatios.at("Y") != 0) {
    if (!normalizedArgs.empty()) {
      normalizedArgs += "|";
    }
    normalizedArgs += "Y:" + std::to_string(pauliRatios.at("Y"));
  }
  if (pauliRatios.at("Z") != 0) {
    if (!normalizedArgs.empty()) {
      normalizedArgs += "|";
    }
    normalizedArgs += "Z:" + std::to_string(pauliRatios.at("Z"));
  }
  return normalizedArgs;
}

std::vector<Eigen::MatrixXcd> Depolarizing::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  double probIdentity = 1.0 - channelStrength;  // Probability of no error

  // Check if all Pauli ratios are equal (1:1:1 case)
  bool allRatiosEqual = (pauliRatios.at("X") == pauliRatios.at("Y") && 
                        pauliRatios.at("X") == pauliRatios.at("Z"));

  if (allRatiosEqual) {
    // For single and multi-qubit channels with equal ratios, use the standard depolarizing channel
    // which equally weights all non-identity Pauli operators
    const auto pauliBasis = GetOrderedPauliBasis(numQubits);
    std::vector<Eigen::MatrixXcd> krausOperators;
    krausOperators.reserve(pauliBasis.size());
    for (const auto& [pauliLabel, pauliOperator] : pauliBasis) {
      if (pauliLabel == "I") {
        krausOperators.push_back(std::sqrt(probIdentity) * pauliOperator);
      } else {
        // Equal weight for all non-identity Pauli operators
        krausOperators.push_back(std::sqrt(channelStrength / (pauliBasis.size() - 1)) * pauliOperator);
      }
    }
    return krausOperators;
  } else {
    // For single-qubit channels or unequal ratios, use the channel extension approach
    // Calculate individual probabilities for X, Y, Z based on the ratios
    double totalWeight = pauliRatios.at("X") + pauliRatios.at("Y") + pauliRatios.at("Z");
    double probX = channelStrength * (pauliRatios.at("X") / totalWeight);
    double probY = channelStrength * (pauliRatios.at("Y") / totalWeight);
    double probZ = channelStrength * (pauliRatios.at("Z") / totalWeight);

    std::vector<Eigen::MatrixXcd> krausOperators = {std::sqrt(probIdentity) * I};
    if (probX > 0) {
      krausOperators.push_back(std::sqrt(probX) * X);
    }
    if (probY > 0) {
      krausOperators.push_back(std::sqrt(probY) * Y);
    }
    if (probZ > 0) {
      krausOperators.push_back(std::sqrt(probZ) * Z);
    }
    
    return ExtendChannel(krausOperators, numQubits);
  }
}

std::unordered_map<std::string, double> Depolarizing::GetQuasiDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (approximationTolerance != 0.0) {
    return ChannelBase::GetQuasiDistribution(
        channelInfidelity,
        numQubits,
        approximationTolerance);
  }
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  if (HasCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane)) {
    try {
      return LoadQuasiDistributionFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, false);
    }
  }

  std::unordered_map<std::string, double> distribution;

  // Check if all Pauli ratios are equal (1:1:1 case)
  bool allRatiosEqual = (pauliRatios.at("X") == pauliRatios.at("Y") && 
                        pauliRatios.at("X") == pauliRatios.at("Z"));

  if (allRatiosEqual) {
    // For multi-qubit channels with equal ratios, use the standard depolarizing distribution
    double channelStrength = GetStrength(channelInfidelity, numQubits);
    distribution["I"] = (1.0 - channelStrength);

    // Add equal probability for all non-identity Pauli operators
    const auto pauliBasis = GetOrderedPauliBasis(numQubits);
    for (const auto& [pauliLabel, pauliOperator] : pauliBasis) {
      if (pauliLabel != "I") {
        distribution[pauliLabel] = channelStrength / (pauliBasis.size() - 1);
      }
    }
  } else {
    // For single-qubit channels or unequal ratios, use the channel extension approach
    double channelStrength = GetStrength(channelInfidelity, numQubits);
    distribution["I"] = (1.0 - channelStrength);

    if (numQubits == 1) {
      // Single-qubit case with potentially unequal ratios
      double totalWeight = pauliRatios.at("X") + pauliRatios.at("Y") + pauliRatios.at("Z");
      double probX = channelStrength * (pauliRatios.at("X") / totalWeight);
      double probY = channelStrength * (pauliRatios.at("Y") / totalWeight);
      double probZ = channelStrength * (pauliRatios.at("Z") / totalWeight);
      if (probX > 0) {
        distribution["X"] = probX;
      }
      if (probY > 0) {
        distribution["Y"] = probY;
      }
      if (probZ > 0) {
        distribution["Z"] = probZ;
      }
    } else {
      // Multi-qubit unequal ratios use a Pauli-restricted numerical decomposition.
      double lowerBound = 1e-9;
      const auto pauliBasis = GetOrderedPauliBasis(numQubits);
      std::unordered_map<std::string, Eigen::MatrixXd> pauliBasisChannelPTMs;
      for (const auto& [pauliLabel, pauliOperator] : pauliBasis) {
        pauliBasisChannelPTMs[pauliLabel] = ComputePauliTransferMatrix({pauliOperator});
      }
      auto [baseKrausOperators, channelStrength] = ComputeKrausOperators(lowerBound, numQubits);
      auto baseChannelPTM = ComputePauliTransferMatrix(baseKrausOperators);
      auto baseDistribution = CalculateChannelDistribution(baseChannelPTM, lowerBound, pauliBasisChannelPTMs);
    
      Eigen::MatrixXd channelPTM = GetPauliTransferMatrix(channelInfidelity, numQubits);
      distribution = CalculateRestrictedChannelDistribution(channelPTM, channelInfidelity, baseDistribution, pauliBasisChannelPTMs);
    }
  }

  SaveQuasiDistributionToFile(channelInfidelity, numQubits, distribution);
  SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, true);

  return distribution;
}

bool Depolarizing::HasParameterIndependentConditionalDistribution(
    std::size_t numQubits) const {
  return numQubits == 1 ||
      (pauliRatios.at("X") == pauliRatios.at("Y") &&
       pauliRatios.at("X") == pauliRatios.at("Z"));
}

double Depolarizing::ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  const bool allRatiosEqual =
      pauliRatios.at("X") == pauliRatios.at("Y") &&
      pauliRatios.at("X") == pauliRatios.at("Z");
  if (!allRatiosEqual) {
    return ChannelBase::ComputeChannelStrengthAtTargetInfidelity(
        targetInfidelity,
        numQubits);
  }

  const double dimension = std::pow(2.0, numQubits);
  const double maximumInfidelity = dimension / (dimension + 1.0);
  if (targetInfidelity < 0.0 ||
      targetInfidelity > maximumInfidelity + 1e-12) {
    throw std::runtime_error(
        "Depolarizing::ComputeChannelStrengthAtTargetInfidelity: target infidelity is outside the reachable range.");
  }
  return std::clamp(
      targetInfidelity * (dimension + 1.0) / dimension,
      0.0,
      1.0);
}

double Depolarizing::ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  const bool allRatiosEqual =
      pauliRatios.at("X") == pauliRatios.at("Y") &&
      pauliRatios.at("X") == pauliRatios.at("Z");
  if (!allRatiosEqual) {
    return ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(
        targetInfidelity,
        numQubits);
  }
  return ComputeChannelStrengthAtTargetInfidelity(
      targetInfidelity,
      numQubits);
}

double Depolarizing::ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  const bool allRatiosEqual =
      pauliRatios.at("X") == pauliRatios.at("Y") &&
      pauliRatios.at("X") == pauliRatios.at("Z");
  if (allRatiosEqual &&
      physicalMetric == "ChannelInfidelity(AVG)") {
    const double channelStrength =
        ComputeChannelStrengthAtTargetAverageInfidelity(noiseParameter, numQubits);
    cachedChannelStrengths[numQubits][QuantizeDouble(noiseParameter)] =
        channelStrength;
    return noiseParameter;
  }
  return ChannelBase::ResolveChannelInfidelity(
      noiseParameter,
      numQubits,
      physicalMetric);
}

std::unique_ptr<ChannelBase> Depolarizing::Clone() const {
  return std::make_unique<Depolarizing>(*this);
}
