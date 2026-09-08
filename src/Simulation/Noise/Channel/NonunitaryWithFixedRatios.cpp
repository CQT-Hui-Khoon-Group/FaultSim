////////////////////////////////////////////////////////////
/// @file NonunitaryWithFixedRatios.cpp
/// @brief Implementation of the NonunitaryWithFixedRatios class for customizable non-unitary noise model with fixed ratios.
///
/// This file contains the implementation of the NonunitaryWithFixedRatios class methods,
/// which implements a customizable non-unitary noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "NonunitaryWithFixedRatios.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <unordered_set>

NonunitaryWithFixedRatios::NonunitaryWithFixedRatios(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(ConstructParameterizedIdentifier("NonunitaryWithFixedRatios", NormalizeArgumentFormat(channelArgs)), noiseRange) {
  ParseArgs(NormalizeArgumentFormat(channelArgs));
  SetNonidentityRatios();
}

std::string NonunitaryWithFixedRatios::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const std::string normalizedArgs = RemoveWhitespace(encodingArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument("NonunitaryWithFixedRatios::NormalizeArgumentFormat: Invalid format. Expected 'a|b' or 'a|b|d|e|f'.");
  }
  
  try {
    const std::size_t numNonidentityTerms = ParseSize(
        tokens[0],
        "NonunitaryWithFixedRatios::NormalizeArgumentFormat non-identity term count");
    const std::size_t index = ParseSize(
        tokens[1],
        "NonunitaryWithFixedRatios::NormalizeArgumentFormat identifier");

    if (numNonidentityTerms <= 1) {
      throw std::invalid_argument("NonunitaryWithFixedRatios::NormalizeArgumentFormat: Number of non-identity terms must be greater than 1.");
    }

    if (tokens.size() == 2) {
      return std::to_string(numNonidentityTerms) + "|" + std::to_string(index);
    }

    std::size_t weights[3] = {0, 0, 0};
    std::size_t total = 0;
    std::size_t gcd = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string& token = tokens[i + 2];
      weights[i] = ParseSize(
          token,
          "NonunitaryWithFixedRatios::NormalizeArgumentFormat weight");
      total += weights[i];
      gcd = std::gcd(gcd, weights[i]);
    }
    if (total == 0) {
      throw std::invalid_argument("NonunitaryWithFixedRatios::NormalizeArgumentFormat: weights cannot all be zero.");
    }
    if (gcd > 1) {
      for (std::size_t& weight : weights) {
        weight /= gcd;
      }
    }
    if (weights[0] == 1 && weights[1] == 1 && weights[2] == 1) {
      return std::to_string(numNonidentityTerms) + "|" + std::to_string(index);
    }

    return std::to_string(numNonidentityTerms) + "|" + std::to_string(index) + "|" +
        std::to_string(weights[0]) + "|" + std::to_string(weights[1]) + "|" + std::to_string(weights[2]);
  } catch (const std::exception& e) {
    throw std::invalid_argument("NonunitaryWithFixedRatios::NormalizeArgumentFormat: Invalid argument format: " + encodingArgs);
  }
}

std::unordered_map<std::string, double> NonunitaryWithFixedRatios::GetQuasiDistribution(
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
  
  if (numQubits == 1) {
    auto channelStrength = GetStrength(channelInfidelity, numQubits);
    distribution["I"] = (1.0 - channelStrength);
    for (const auto& [Si, ai] : nonidentityRatios) {
      distribution[Si] = channelStrength * ai;
    }
  } else if (numQubits == 2) {
    EnsureTwoQubitCorrelatedLabels();
    auto channelStrength = GetStrength(channelInfidelity, numQubits);
    distribution["I"] = (1.0 - channelStrength);
    const auto LocalLabel = [](const std::string& label, bool left) {
      if (!label.empty() && label[0] == 'R') {
        const char axis = label.back();
        const bool minus = label.size() > 1 && label[1] == '_';
        if (left) {
          return std::string(minus ? "R_" : "R") + axis + "I";
        }
        return std::string(minus ? "R_I" : "RI") + axis;
      }
      return left ? label + "|I" : "I|" + label;
    };
    for (const auto& [Si, ai] : nonidentityRatios) {
      distribution[LocalLabel(Si, true)] += channelStrength * ai * localLeftWeight;
      distribution[LocalLabel(Si, false)] += channelStrength * ai * localRightWeight;
      distribution[twoQubitCorrelatedLabels.at(Si)] += channelStrength * ai * correlatedWeight;
    }
  } else {
    double lowerBound = 1e-9;
    auto [baseKrausOperators, channelStrength] = ComputeKrausOperators(lowerBound, numQubits);
    auto baseChannelPTM = ComputePauliTransferMatrix(baseKrausOperators);
    auto baseDistribution = CalculateChannelDistribution(baseChannelPTM, lowerBound);

    Eigen::MatrixXd channelPTM = GetPauliTransferMatrix(channelInfidelity, numQubits);
    distribution = CalculateRestrictedChannelDistribution(channelPTM, channelInfidelity, baseDistribution);
  }

  SaveQuasiDistributionToFile(channelInfidelity, numQubits, distribution);
  SetCachedIndex(CacheIndex::QuasiDistribution, numQubits, infidelityLane, true);

  return distribution;
}

bool NonunitaryWithFixedRatios::
HasParameterIndependentConditionalDistribution(
    std::size_t numQubits) const {
  (void)numQubits;
  return true;
}

std::pair<double, double>
NonunitaryWithFixedRatios::GetInfidelityPerStrength(
    std::size_t numQubits) const {
  const auto cachedIt =
      infidelityPerStrengthByQubitCount.find(numQubits);
  if (cachedIt != infidelityPerStrengthByQubitCount.end()) {
    return cachedIt->second;
  }

  double referenceStrength = 1.0;
  std::vector<Eigen::MatrixXcd> referenceKrausOperators;
  while (referenceStrength >= 1e-6) {
    try {
      referenceKrausOperators =
          GenerateKrausOperators(referenceStrength, numQubits);
      if (referenceKrausOperators.empty()) {
        referenceStrength *= 0.5;
        continue;
      }

      const Eigen::Index dimension =
          referenceKrausOperators.front().rows();
      Eigen::MatrixXcd completeness =
          Eigen::MatrixXcd::Zero(dimension, dimension);
      for (const auto& krausOperator :
           referenceKrausOperators) {
        completeness +=
            krausOperator.adjoint() * krausOperator;
      }

      if (completeness.isApprox(
              Eigen::MatrixXcd::Identity(
                  dimension,
                  dimension),
              1e-8)) {
        break;
      }
    } catch (const std::exception&) {
    }

    referenceKrausOperators.clear();
    referenceStrength *= 0.5;
  }

  if (referenceKrausOperators.empty() ||
      referenceStrength < 1e-6) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::GetInfidelityPerStrength: failed to find a stable calibration strength for " +
        std::to_string(numQubits) + " qubits.");
  }

  double wrstInfidelity = 0.0;
  for (std::size_t evaluation = 0;
       evaluation < 3;
       ++evaluation) {
    wrstInfidelity = std::max(
        wrstInfidelity,
        CalculateChannelInfidelity(
            referenceKrausOperators));
  }

  const double wrstInfidelityPerStrength =
      wrstInfidelity / referenceStrength;
  const double averageInfidelityPerStrength =
      CalculateAverageChannelInfidelity(
          referenceKrausOperators) /
      referenceStrength;

  if (!std::isfinite(wrstInfidelityPerStrength) ||
      wrstInfidelityPerStrength <= 0.0 ||
      !std::isfinite(averageInfidelityPerStrength) ||
      averageInfidelityPerStrength <= 0.0) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::GetInfidelityPerStrength: calibration produced an invalid infidelity slope for " +
        std::to_string(numQubits) + " qubits.");
  }

  const auto scaling = std::make_pair(
      wrstInfidelityPerStrength,
      averageInfidelityPerStrength);
  infidelityPerStrengthByQubitCount[numQubits] =
      scaling;
  return scaling;
}

double NonunitaryWithFixedRatios::
ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::
        ComputeChannelStrengthAtTargetInfidelity(
            targetInfidelity,
            numQubits);
  }
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetInfidelity: target infidelity must be in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstInfidelityPerStrength,
              averageInfidelityPerStrength] =
      GetInfidelityPerStrength(numQubits);
  (void)averageInfidelityPerStrength;
  const double channelStrength =
      targetInfidelity /
      wrstInfidelityPerStrength;
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > 1.0 + 1e-12) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetInfidelity: target infidelity is outside the reachable range.");
  }

  try {
    const auto krausOperators =
        GenerateKrausOperators(
            std::clamp(channelStrength, 0.0, 1.0),
            numQubits);
    if (krausOperators.empty()) {
      throw std::runtime_error(
          "empty Kraus representation");
    }
    const Eigen::Index dimension =
        krausOperators.front().rows();
    Eigen::MatrixXcd completeness =
        Eigen::MatrixXcd::Zero(dimension, dimension);
    for (const auto& krausOperator : krausOperators) {
      completeness +=
          krausOperator.adjoint() * krausOperator;
    }
    if (!completeness.isApprox(
            Eigen::MatrixXcd::Identity(
                dimension,
                dimension),
            1e-8)) {
      throw std::runtime_error(
          "incomplete Kraus representation");
    }
  } catch (const std::exception&) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetInfidelity: target infidelity does not produce a physical channel.");
  }

  return std::clamp(channelStrength, 0.0, 1.0);
}

double NonunitaryWithFixedRatios::
ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::
        ComputeChannelStrengthAtTargetAverageInfidelity(
            targetInfidelity,
            numQubits);
  }
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity must be in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstInfidelityPerStrength,
              averageInfidelityPerStrength] =
      GetInfidelityPerStrength(numQubits);
  (void)wrstInfidelityPerStrength;
  const double channelStrength =
      targetInfidelity /
      averageInfidelityPerStrength;
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > 1.0 + 1e-12) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity is outside the reachable range.");
  }

  try {
    const auto krausOperators =
        GenerateKrausOperators(
            std::clamp(channelStrength, 0.0, 1.0),
            numQubits);
    if (krausOperators.empty()) {
      throw std::runtime_error(
          "empty Kraus representation");
    }
    const Eigen::Index dimension =
        krausOperators.front().rows();
    Eigen::MatrixXcd completeness =
        Eigen::MatrixXcd::Zero(dimension, dimension);
    for (const auto& krausOperator : krausOperators) {
      completeness +=
          krausOperator.adjoint() * krausOperator;
    }
    if (!completeness.isApprox(
            Eigen::MatrixXcd::Identity(
                dimension,
                dimension),
            1e-8)) {
      throw std::runtime_error(
          "incomplete Kraus representation");
    }
  } catch (const std::exception&) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity does not produce a physical channel.");
  }

  return std::clamp(channelStrength, 0.0, 1.0);
}

double NonunitaryWithFixedRatios::
ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  if (numQubits != 1 && numQubits != 2) {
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
        [numQubits][QuantizeDouble(noiseParameter)] =
        0.0;
    cachedChannelStrengths[numQubits]
        [QuantizeDouble(0.0)] =
        0.0;
    return 0.0;
  }

  const double channelStrength =
      ComputeChannelStrengthAtTargetAverageInfidelity(
          noiseParameter,
          numQubits);
  const auto [wrstInfidelityPerStrength,
              averageInfidelityPerStrength] =
      GetInfidelityPerStrength(numQubits);
  (void)averageInfidelityPerStrength;
  const double resolvedWrstInfidelity =
      channelStrength *
      wrstInfidelityPerStrength;

  cachedResolvedChannelInfidelities[physicalMetric]
      [numQubits][QuantizeDouble(noiseParameter)] =
      resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits]
      [QuantizeDouble(resolvedWrstInfidelity)] =
      channelStrength;
  return resolvedWrstInfidelity;
}

void NonunitaryWithFixedRatios::ParseArgs(
    const std::string& args) {
  const auto tokens = SplitStringEveryDelimiter(args, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument("Invalid format for NonunitaryWithFixedRatios channel args. Expected 'a|b'.");
  }

  numNonidentityTerms = ParseSize(
      tokens[0],
      "NonunitaryWithFixedRatios::ParseArgs non-identity term count");
  identifier = ParseSize(
      tokens[1],
      "NonunitaryWithFixedRatios::ParseArgs identifier");
  localLeftWeight = 1.0 / 3.0;
  localRightWeight = 1.0 / 3.0;
  correlatedWeight = 1.0 / 3.0;
  twoQubitSeedKey = "1_1_1";
  if (tokens.size() == 5) {
    const std::size_t leftRatio = ParseSize(
        tokens[2],
        "NonunitaryWithFixedRatios::ParseArgs left weight");
    const std::size_t rightRatio = ParseSize(
        tokens[3],
        "NonunitaryWithFixedRatios::ParseArgs right weight");
    const std::size_t correlatedRatio = ParseSize(
        tokens[4],
        "NonunitaryWithFixedRatios::ParseArgs correlated weight");
    const double totalWeight = leftRatio + rightRatio + correlatedRatio;
    localLeftWeight = leftRatio / totalWeight;
    localRightWeight = rightRatio / totalWeight;
    correlatedWeight = correlatedRatio / totalWeight;
    twoQubitSeedKey = tokens[2] + "_" + tokens[3] + "_" + tokens[4];
  }
  
  if (numNonidentityTerms <= 1) {
    throw std::invalid_argument("NonunitaryWithFixedRatios::ParseArgs: Number of non-identity terms must be greater than 1.");
  }
}

void NonunitaryWithFixedRatios::SetNonidentityRatios() {
  const std::string baseArgs = std::to_string(numNonidentityTerms) + "|" + std::to_string(identifier);
  const std::string seedIdentifier =
      ConstructParameterizedIdentifier("NonunitaryWithFixedRatios", baseArgs);
  const std::filesystem::path seedDir =
      GetChannelDir() / ConstructParameterizedIdentifier("NonunitaryWithFixedRatios", baseArgs, "()", true);
  std::filesystem::path filePath = seedDir / "NonidentityRatios.bin";
  std::filesystem::path correlatedSeedDir = seedDir / "TwoQubitSeeds";
  std::filesystem::path correlatedLabelPath =
      correlatedSeedDir / ("TwoQubitCorrelatedLabels_" + twoQubitSeedKey + ".bin");
  std::filesystem::create_directories(seedDir);
  std::filesystem::create_directories(correlatedSeedDir);
  if (ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false)) ||
      ShouldInvalidateDataCache("Channel", seedIdentifier)) {
    ClearCachePath(filePath);
    ClearCachePath(correlatedLabelPath);
  }
  if (std::filesystem::exists(filePath)) {
    LoadNonidentityRatiosFromFile(filePath);
    if (std::filesystem::exists(correlatedLabelPath)) {
      LoadTwoQubitCorrelatedLabelsFromFile(correlatedLabelPath);
    }
  } else {
    GenerateRandomNonidentityRatios();
    SaveNonidentityRatiosToFile(filePath);
    SaveTwoQubitCorrelatedLabelsToFile(correlatedLabelPath);
  }
}

void NonunitaryWithFixedRatios::GenerateRandomNonidentityRatios() {
  std::random_device rd;
  std::mt19937 gen(rd());

  // Define the target infidelity grid used to validate each candidate.
  std::size_t resolution = 9;
  double upperBound = 1e-1;
  double lowerBound = 1e-9;
  std::vector<double> infidelities = GenerateRange(lowerBound, upperBound, resolution, true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());

  if (Verbose()) {
    std::cout << "NonunitaryWithFixedRatios Channel Generation [" << numNonidentityTerms << "]: \n";
  }

  const auto& singleQubitStabilizerChannelPTMs = GetStabilizerChannelPTMs(1);
  bool valid = false;
  while (!valid) {
    try {
      nonidentityRatios.clear();
      infidelityPerStrengthByQubitCount.clear();
      std::vector<std::string> availableKeys;
      for (const auto& [channelName, channelPTM] : singleQubitStabilizerChannelPTMs) {
        if (channelName != "I") {
          availableKeys.push_back(channelName);
        }
      }
      if (availableKeys.size() < numNonidentityTerms) {
        throw std::runtime_error("Not enough stabilizer channels to assign terms.");
      }
      std::shuffle(availableKeys.begin(), availableKeys.end(), gen);

      const std::size_t negativeCount =
          std::uniform_int_distribution<std::size_t>(1, numNonidentityTerms - 1)(gen);
      const std::size_t positiveCount = numNonidentityTerms - negativeCount;

      const double negativityExponent =
          std::uniform_real_distribution<double>(
              std::log10(1e-2),
              std::log10(0.99))(gen);
      const double totalNegativity = std::pow(10.0, negativityExponent);

      std::exponential_distribution<double> simplexDist(1.0);
      auto SampleSimplex = [&](std::size_t count) {
        std::vector<double> weights(count);
        double total = 0.0;
        for (double& weight : weights) {
          weight = simplexDist(gen);
          total += weight;
        }
        for (double& weight : weights) {
          weight /= total;
        }
        return weights;
      };

      const auto negativeWeights = SampleSimplex(negativeCount);
      const auto positiveWeights = SampleSimplex(positiveCount);

      double coefficientSum = 0.0;
      for (std::size_t i = 0; i < negativeCount; ++i) {
        const double coefficient = -totalNegativity * negativeWeights[i];
        nonidentityRatios[availableKeys[i]] = coefficient;
        coefficientSum += coefficient;
      }

      for (std::size_t i = 0; i < positiveCount; ++i) {
        const std::size_t keyIndex = negativeCount + i;
        double coefficient = (1.0 + totalNegativity) * positiveWeights[i];

        if (i == positiveCount - 1) {
          coefficient = 1.0 - coefficientSum;
        }

        nonidentityRatios[availableKeys[keyIndex]] = coefficient;
        coefficientSum += coefficient;
      }

      GenerateTwoQubitCorrelatedLabels(gen);

      valid = true;
      for (const auto& infidelity : infidelities) {
        auto channelStrength = ComputeChannelStrengthAtTargetInfidelity(infidelity, 1);
        Eigen::Matrix4d channelPTM = GenerateChannelPTM(channelStrength, 1);

        Eigen::MatrixXcd choiMatrix = ConstructChoiFromPTM(channelPTM);
        Eigen::ComplexEigenSolver<Eigen::MatrixXcd> ces;
        ces.compute(choiMatrix, false);
        const auto eigenValues = ces.eigenvalues();
        for (Eigen::Index i = 0; i < choiMatrix.rows(); ++i) {
          if (std::abs(eigenValues(i).imag()) > 1e-12) {
            valid = false;
            break;
          }
          if (eigenValues(i).real() <= -1 * infidelity / 100) {
            valid = false;
            break;
          }
        }
        if (!valid) {
          break;
        }

        const double channelStrengthTwoQubit = ComputeChannelStrengthAtTargetInfidelity(infidelity, 2);
        const std::vector<Eigen::MatrixXcd> krausTwoQubit = GenerateKrausOperators(channelStrengthTwoQubit, 2);
        if (krausTwoQubit.empty()) {
          valid = false;
          break;
        }
        const Eigen::Index krausDim = krausTwoQubit[0].rows();
        Eigen::MatrixXcd sumKrausConjugateProducts = Eigen::MatrixXcd::Zero(krausDim, krausDim);
        for (const auto& K : krausTwoQubit) {
          sumKrausConjugateProducts += K.adjoint() * K;
        }
        constexpr double krausCompletenessTol = 1e-7;
        if (!sumKrausConjugateProducts.isApprox(Eigen::MatrixXcd::Identity(krausDim, krausDim), krausCompletenessTol)) {
          valid = false;
          break;
        }

        const Eigen::MatrixXd analyticTwoQubitPTM =
            GenerateChannelPTM(
                channelStrengthTwoQubit,
                2);
        const Eigen::MatrixXd krausTwoQubitPTM =
            ComputePauliTransferMatrix(
                krausTwoQubit);
        if (!analyticTwoQubitPTM.isApprox(
                krausTwoQubitPTM,
                1e-8)) {
          valid = false;
          break;
        }

        std::unordered_map<std::string, double> distribution;
        distribution["I"] = (1.0 - channelStrength);
        for (const auto& [Si, ai] : nonidentityRatios)
        {
          distribution[Si] = channelStrength * ai;
        }
        auto samplingDist = CalculateSamplingDistribution(distribution);

        double negativity = 0;
        double maxWeight = 0;
        double exactSum = 0.0;
        for (const auto& [stabilizerOpName, qprob] : distribution) {
          exactSum += qprob;
          if (qprob < 0) {
            negativity += std::abs(qprob);
          }
          maxWeight = std::max(maxWeight, std::abs(qprob) / samplingDist.at(stabilizerOpName));
        }
        if (std::abs(1.0 - exactSum) > infidelity / 100 ||
            negativity < infidelity / 100) {
          valid = false;
        }
        if (Verbose()) {
          std::cout << std::scientific << "\tInfidelity: " << infidelity
                    << " | Negativity: " << negativity
                    << " | Exact Dist. Precision: " << std::abs(1.0 - exactSum)
                    << std::fixed << "\n";
        }
        if (!valid) {
          break;
        }
      }
    } catch (const std::exception& e) {
      if (Verbose()) {
        std::cerr << "Exception caught: " << e.what() << ". Retrying...\n";
      }
      valid = false;
    } catch (...) {
      if (Verbose()) {
        std::cerr << "Unknown exception caught. Retrying...\n";
      }
      valid = false;
    }
  }
  if (Verbose()) {
    std::cout << "\n";
  }
}

Eigen::MatrixXd NonunitaryWithFixedRatios::GenerateChannelPTM(
    double channelStrength,
    std::size_t numQubits) const {
  Eigen::MatrixXd channelPTM = (1.0 - channelStrength) * Eigen::MatrixXd::Identity(4, 4);
  const auto& singleQubitStabilizerChannelPTMs = GetStabilizerChannelPTMs(1);
  for (const auto& [Si, ai] : nonidentityRatios) {
    channelPTM += channelStrength * ai * singleQubitStabilizerChannelPTMs.at(Si);
  }
  if (numQubits == 1) {
    return channelPTM;
  }
  if (numQubits == 2) {
    EnsureTwoQubitCorrelatedLabels();
    Eigen::MatrixXd twoQubitPTM = (1.0 - channelStrength) * Eigen::MatrixXd::Identity(16, 16);
    const Eigen::MatrixXd identityPTM = Eigen::MatrixXd::Identity(4, 4);
    const auto& twoQubitStabilizerChannelPTMs = GetStabilizerChannelPTMs(2);
    for (const auto& [Si, ai] : nonidentityRatios) {
      const Eigen::MatrixXd localLeft =
          Eigen::kroneckerProduct(singleQubitStabilizerChannelPTMs.at(Si), identityPTM).eval();
      const Eigen::MatrixXd localRight =
          Eigen::kroneckerProduct(identityPTM, singleQubitStabilizerChannelPTMs.at(Si)).eval();
      const Eigen::MatrixXd& correlated =
          twoQubitStabilizerChannelPTMs.at(twoQubitCorrelatedLabels.at(Si));
      twoQubitPTM += channelStrength * ai *
          (localLeftWeight * localLeft +
           localRightWeight * localRight +
           correlatedWeight * correlated);
    }
    return twoQubitPTM;
  }
  return ExtendChannel(channelPTM, numQubits);
}

std::vector<Eigen::MatrixXcd> NonunitaryWithFixedRatios::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  Eigen::MatrixXd channelPTM = GenerateChannelPTM(channelStrength, numQubits);
  Eigen::MatrixXcd choiMatrix = ConstructChoiFromPTM(channelPTM);
  return ConstructKrausFromChoi(choiMatrix);
}

void NonunitaryWithFixedRatios::SaveTwoQubitCorrelatedLabelsToFile(
    const std::filesystem::path& filePath) const {
  std::ofstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filePath.string());
  }
  for (const auto& [key, value] : twoQubitCorrelatedLabels) {
    const std::size_t keyLength = key.size();
    const std::size_t valueLength = value.size();
    file.write(reinterpret_cast<const char*>(&keyLength), sizeof(keyLength));
    file.write(key.data(), static_cast<std::streamsize>(keyLength));
    file.write(reinterpret_cast<const char*>(&valueLength), sizeof(valueLength));
    file.write(value.data(), static_cast<std::streamsize>(valueLength));
  }
}

void NonunitaryWithFixedRatios::SaveNonidentityRatiosToFile(
    const std::filesystem::path& filePath) const {
  std::ofstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filePath.string());
  }
  for (const auto& [key, value] : nonidentityRatios) {
    const std::size_t keyLength = key.size();
    file.write(reinterpret_cast<const char*>(&keyLength), sizeof(keyLength));
    file.write(key.data(), static_cast<std::streamsize>(keyLength));
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
  }
}

void NonunitaryWithFixedRatios::LoadTwoQubitCorrelatedLabelsFromFile(
    const std::filesystem::path& filePath) const {
  std::ifstream file(filePath, std::ios::binary);
  file.seekg(0, std::ios::end);
  const std::streamsize fileSize = file.tellg();
  file.seekg(0, std::ios::beg);

  twoQubitCorrelatedLabels.clear();
  infidelityPerStrengthByQubitCount.erase(2);

  std::streamsize bytesRead = 0;
  while (bytesRead < fileSize) {
    std::size_t keyLength;
    file.read(reinterpret_cast<char*>(&keyLength), sizeof(keyLength));
    bytesRead += sizeof(keyLength);

    std::string key(keyLength, '\0');
    file.read(key.data(), static_cast<std::streamsize>(keyLength));
    bytesRead += keyLength;

    std::size_t valueLength;
    file.read(reinterpret_cast<char*>(&valueLength), sizeof(valueLength));
    bytesRead += sizeof(valueLength);

    std::string value(valueLength, '\0');
    file.read(value.data(), static_cast<std::streamsize>(valueLength));
    bytesRead += valueLength;

    twoQubitCorrelatedLabels.emplace(std::move(key), std::move(value));
  }
}

void NonunitaryWithFixedRatios::GenerateTwoQubitCorrelatedLabels(
    std::mt19937& gen) const {
  std::unordered_set<std::string> selectedLabels;
  for (const auto& [label, _] : nonidentityRatios) {
    selectedLabels.insert(label);
  }

  const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
  std::unordered_map<std::string, std::vector<std::string>> candidatesByLabel;
  for (const auto& [twoQubitLabel, layout] : layouts) {
    std::unordered_set<std::string> containedSelectedLabels;
    bool allowed = true;
    for (const auto& cycle : layout) {
      for (const auto& [operation, qubits] : cycle) {
        (void)(qubits);
        if (operation == "I" || operation == "CNOT" || operation == "iSWAP" || operation == "SWAP") {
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
    for (const auto& label : containedSelectedLabels) {
      candidatesByLabel[label].push_back(twoQubitLabel);
    }
  }

  twoQubitCorrelatedLabels.clear();
  infidelityPerStrengthByQubitCount.erase(2);
  for (const auto& label : selectedLabels) {
    auto& candidates = candidatesByLabel[label];
    if (candidates.empty()) {
      throw std::runtime_error(
          "NonunitaryWithFixedRatios::GenerateTwoQubitCorrelatedLabels: no two-qubit candidates for " + label);
    }
    const std::size_t index =
        std::uniform_int_distribution<std::size_t>(0, candidates.size() - 1)(gen);
    twoQubitCorrelatedLabels[label] = candidates[index];
  }
}

void NonunitaryWithFixedRatios::EnsureTwoQubitCorrelatedLabels() const {
  if (!twoQubitCorrelatedLabels.empty()) {
    return;
  }

  const std::string baseArgs = std::to_string(numNonidentityTerms) + "|" + std::to_string(identifier);
  const std::string seedIdentifier =
      ConstructParameterizedIdentifier("NonunitaryWithFixedRatios", baseArgs);
  const std::filesystem::path seedDir =
      GetChannelDir() / ConstructParameterizedIdentifier("NonunitaryWithFixedRatios", baseArgs, "()", true);
  const std::filesystem::path correlatedSeedDir = seedDir / "TwoQubitSeeds";
  const std::filesystem::path correlatedLabelPath =
      correlatedSeedDir / ("TwoQubitCorrelatedLabels_" + twoQubitSeedKey + ".bin");
  std::filesystem::create_directories(correlatedSeedDir);

  if (ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false)) ||
      ShouldInvalidateDataCache("Channel", seedIdentifier)) {
    ClearCachePath(correlatedLabelPath);
  }

  if (std::filesystem::exists(correlatedLabelPath)) {
    LoadTwoQubitCorrelatedLabelsFromFile(correlatedLabelPath);
    return;
  }

  std::random_device rd;
  std::mt19937 gen(rd());
  constexpr std::size_t maxAttempts = 200;
  for (std::size_t attempt = 0; attempt < maxAttempts; ++attempt) {
    GenerateTwoQubitCorrelatedLabels(gen);
    if (ValidateTwoQubitCorrelatedLabels()) {
      SaveTwoQubitCorrelatedLabelsToFile(correlatedLabelPath);
      return;
    }
  }

  twoQubitCorrelatedLabels.clear();
  throw std::runtime_error(
      "NonunitaryWithFixedRatios::EnsureTwoQubitCorrelatedLabels: failed to generate a valid two-qubit correlated-label map for " +
      twoQubitSeedKey);
}

bool NonunitaryWithFixedRatios::ValidateTwoQubitCorrelatedLabels() const {
  std::size_t resolution = 9;
  double upperBound = 1e-1;
  double lowerBound = 1e-9;
  std::vector<double> infidelities = GenerateRange(lowerBound, upperBound, resolution, true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());

  try {
    for (const auto& infidelity : infidelities) {
      const double channelStrengthTwoQubit = ComputeChannelStrengthAtTargetInfidelity(infidelity, 2);
      const std::vector<Eigen::MatrixXcd> krausTwoQubit = GenerateKrausOperators(channelStrengthTwoQubit, 2);
      if (krausTwoQubit.empty()) {
        return false;
      }
      const Eigen::Index krausDim = krausTwoQubit[0].rows();
      Eigen::MatrixXcd sumKrausConjugateProducts = Eigen::MatrixXcd::Zero(krausDim, krausDim);
      for (const auto& K : krausTwoQubit) {
        sumKrausConjugateProducts += K.adjoint() * K;
      }
      if (!sumKrausConjugateProducts.isApprox(Eigen::MatrixXcd::Identity(krausDim, krausDim), 1e-7)) {
        return false;
      }

      const Eigen::MatrixXd analyticPTM = GenerateChannelPTM(channelStrengthTwoQubit, 2);
      const Eigen::MatrixXd krausPTM = ComputePauliTransferMatrix(krausTwoQubit);
      if (!analyticPTM.isApprox(krausPTM, 1e-8)) {
        return false;
      }
    }
  } catch (...) {
    return false;
  }
  return true;
}

void NonunitaryWithFixedRatios::LoadNonidentityRatiosFromFile(
    const std::filesystem::path& filePath) const {
  std::ifstream file(filePath, std::ios::binary);
  file.seekg(0, std::ios::end);
  const std::streamsize fileSize = file.tellg();
  file.seekg(0, std::ios::beg);

  nonidentityRatios.clear();
  infidelityPerStrengthByQubitCount.clear();

  std::streamsize bytesRead = 0;
  while (bytesRead < fileSize) {
    std::size_t keyLength;
    file.read(reinterpret_cast<char*>(&keyLength), sizeof(keyLength));
    bytesRead += sizeof(keyLength);

    std::string key(keyLength, '\0');
    file.read(key.data(), static_cast<std::streamsize>(keyLength));
    bytesRead += keyLength;

    double value;
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    bytesRead += sizeof(value);

    nonidentityRatios.emplace(std::move(key), value);
  }
}

std::unique_ptr<ChannelBase> NonunitaryWithFixedRatios::Clone() const {
  return std::make_unique<NonunitaryWithFixedRatios>(*this);
}
