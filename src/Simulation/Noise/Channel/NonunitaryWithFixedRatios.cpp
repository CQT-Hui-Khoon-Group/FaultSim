////////////////////////////////////////////////////////////
/// @file NonunitaryWithFixedRatios.cpp
/// @brief Implementation of the NonunitaryWithFixedRatios class for customizable non-unitary noise model with fixed
/// ratios.
///
/// WRST denotes the worst-case channel infidelity and PTM the Pauli transfer matrix.
///
/// This file contains the implementation of the NonunitaryWithFixedRatios class methods,
/// which implements a customizable non-unitary noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "NonunitaryWithFixedRatios.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <numeric>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief WRST infidelity at which the restricted basis of a channel on more than two qubits is solved.
////////////////////////////////////////////////////////////
static constexpr double HIGHER_ARITY_REFERENCE_INFIDELITY = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Smallest calibration strength tried before the infidelity-per-strength calibration gives up.
////////////////////////////////////////////////////////////
static constexpr double MINIMUM_CALIBRATION_STRENGTH = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Relative precision with which calibration and resolved-strength Kraus sets must satisfy completeness.
////////////////////////////////////////////////////////////
static constexpr double KRAUS_COMPLETENESS_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Rounding allowance above one for a resolved channel strength.
////////////////////////////////////////////////////////////
static constexpr double REACHABLE_STRENGTH_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Largest imaginary part of a Choi eigenvalue accepted as rounding during candidate validation.
////////////////////////////////////////////////////////////
static constexpr double CHOI_EIGENVALUE_IMAGINARY_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative precision with which a two-qubit candidate's Kraus set must satisfy completeness.
////////////////////////////////////////////////////////////
static constexpr double TWO_QUBIT_COMPLETENESS_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Relative precision with which a two-qubit candidate's Kraus PTM must match its analytic PTM.
////////////////////////////////////////////////////////////
static constexpr double ANALYTIC_PTM_AGREEMENT_TOLERANCE = 1e-8;

NonunitaryWithFixedRatios::NonunitaryWithFixedRatios(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier("NonunitaryWithFixedRatios", NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  ParseArgs(NormalizeArgumentFormat(channelArgs));
  ClearRequestedFamilyCaches(GetBaseIdentifier());
  SetNonidentityRatios();
}

std::string NonunitaryWithFixedRatios::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const std::string normalizedArgs = RemoveWhitespace(encodingArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument(
        "NonunitaryWithFixedRatios::NormalizeArgumentFormat: Invalid format. Expected 'a|b' or 'a|b|d|e|f'.");
  }

  try {
    const std::size_t numNonidentityTerms =
        ParseSize(tokens[0], "NonunitaryWithFixedRatios::NormalizeArgumentFormat non-identity term count");
    const std::size_t index = ParseSize(tokens[1], "NonunitaryWithFixedRatios::NormalizeArgumentFormat identifier");

    if (numNonidentityTerms <= 1 || numNonidentityTerms > MAXIMUM_NONIDENTITY_TERM_COUNT) {
      throw std::invalid_argument(
          "NonunitaryWithFixedRatios::NormalizeArgumentFormat: Number of non-identity terms must lie in [2, " +
          std::to_string(MAXIMUM_NONIDENTITY_TERM_COUNT) + "].");
    }

    if (tokens.size() == 2) {
      return std::to_string(numNonidentityTerms) + "|" + std::to_string(index);
    }

    std::size_t weights[3] = {0, 0, 0};
    std::size_t total = 0;
    std::size_t gcd = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string& token = tokens[i + 2];
      weights[i] = ParseSize(token, "NonunitaryWithFixedRatios::NormalizeArgumentFormat weight");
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

    return std::to_string(numNonidentityTerms) + "|" + std::to_string(index) + "|" + std::to_string(weights[0]) + "|" +
        std::to_string(weights[1]) + "|" + std::to_string(weights[2]);
  } catch (const std::exception& e) {
    throw std::invalid_argument(
        "NonunitaryWithFixedRatios::NormalizeArgumentFormat: Invalid argument format: " + encodingArgs + " (" +
        e.what() + ")");
  }
}

std::unordered_map<std::string, double> NonunitaryWithFixedRatios::GetQuasiDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (approximationTolerance != 0.0) {
    return ChannelBase::GetQuasiDistribution(channelInfidelity, numQubits, approximationTolerance);
  }
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  if (HasCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane)) {
    try {
      return LoadQuasiDistributionFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, false);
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
        const bool minus = (label.size() > 1 && label[1] == '_');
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
    auto [baseKrausOperators, channelStrength] = ComputeKrausOperators(HIGHER_ARITY_REFERENCE_INFIDELITY, numQubits);
    auto baseChannelPTM = ComputePauliTransferMatrix(baseKrausOperators);
    auto baseDistribution = CalculateChannelDistribution(baseChannelPTM, HIGHER_ARITY_REFERENCE_INFIDELITY);

    Eigen::MatrixXd channelPTM = GetPauliTransferMatrix(channelInfidelity, numQubits);
    distribution = CalculateRestrictedChannelDistribution(channelPTM, channelInfidelity, baseDistribution);
  }

  SaveQuasiDistributionToFile(channelInfidelity, numQubits, distribution);
  SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, true);

  return distribution;
}

bool NonunitaryWithFixedRatios::HasParameterIndependentConditionalDistribution(std::size_t numQubits) const {
  (void)numQubits;
  return true;
}

bool NonunitaryWithFixedRatios::ComputesQuasiDistributionDirectly(std::size_t numQubits) const {
  (void)numQubits;
  return true;
}

std::pair<double, double> NonunitaryWithFixedRatios::GetInfidelityPerStrength(std::size_t numQubits) const {
  const auto cachedIt = infidelityPerStrengthByQubitCount.find(numQubits);
  if (cachedIt != infidelityPerStrengthByQubitCount.end()) {
    return cachedIt->second;
  }

  double referenceStrength = 1.0;
  std::vector<Eigen::MatrixXcd> referenceKrausOperators;
  while (referenceStrength >= MINIMUM_CALIBRATION_STRENGTH) {
    try {
      referenceKrausOperators = GenerateKrausOperators(referenceStrength, numQubits);
      if (referenceKrausOperators.empty()) {
        referenceStrength *= 0.5;
        continue;
      }

      const Eigen::Index dimension = referenceKrausOperators.front().rows();
      Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(dimension, dimension);
      for (const auto& krausOperator : referenceKrausOperators) {
        completeness += krausOperator.adjoint() * krausOperator;
      }

      if (completeness.isApprox(Eigen::MatrixXcd::Identity(dimension, dimension), KRAUS_COMPLETENESS_TOLERANCE)) {
        break;
      }
    } catch (const std::exception&) {
    }

    referenceKrausOperators.clear();
    referenceStrength *= 0.5;
  }

  if (referenceKrausOperators.empty() || referenceStrength < MINIMUM_CALIBRATION_STRENGTH) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::GetInfidelityPerStrength: failed to find a stable calibration strength for " +
        std::to_string(numQubits) + " qubits.");
  }

  const double wrstInfidelityPerStrength = CalculateChannelInfidelity(referenceKrausOperators) / referenceStrength;
  const double averageInfidelityPerStrength =
      CalculateAverageChannelInfidelity(referenceKrausOperators) / referenceStrength;

  if (wrstInfidelityPerStrength <= 0.0 || averageInfidelityPerStrength <= 0.0) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::GetInfidelityPerStrength: calibration produced an invalid infidelity slope for " +
        std::to_string(numQubits) + " qubits.");
  }

  const auto scaling = std::make_pair(wrstInfidelityPerStrength, averageInfidelityPerStrength);
  infidelityPerStrengthByQubitCount[numQubits] = scaling;
  return scaling;
}

double NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, numQubits);
  }
  if (targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetInfidelity: target infidelity must be in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstInfidelityPerStrength, averageInfidelityPerStrength] = GetInfidelityPerStrength(numQubits);
  (void)averageInfidelityPerStrength;
  const double channelStrength = targetInfidelity / wrstInfidelityPerStrength;
  if (channelStrength < 0.0 || channelStrength > 1.0 + REACHABLE_STRENGTH_TOLERANCE) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetInfidelity: target infidelity is outside the "
        "reachable range.");
  }

  try {
    const auto krausOperators = GenerateKrausOperators(std::clamp(channelStrength, 0.0, 1.0), numQubits);
    if (krausOperators.empty()) {
      throw std::runtime_error("empty Kraus representation");
    }
    const Eigen::Index dimension = krausOperators.front().rows();
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(dimension, dimension);
    for (const auto& krausOperator : krausOperators) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    if (!completeness.isApprox(Eigen::MatrixXcd::Identity(dimension, dimension), KRAUS_COMPLETENESS_TOLERANCE)) {
      throw std::runtime_error("incomplete Kraus representation");
    }
  } catch (const std::exception&) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetInfidelity: target infidelity does not produce a "
        "physical channel.");
  }

  return std::clamp(channelStrength, 0.0, 1.0);
}

double NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(targetInfidelity, numQubits);
  }
  if (targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity must be in [0, "
        "1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const auto [wrstInfidelityPerStrength, averageInfidelityPerStrength] = GetInfidelityPerStrength(numQubits);
  (void)wrstInfidelityPerStrength;
  const double channelStrength = targetInfidelity / averageInfidelityPerStrength;
  if (channelStrength < 0.0 || channelStrength > 1.0 + REACHABLE_STRENGTH_TOLERANCE) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity is outside the "
        "reachable range.");
  }

  try {
    const auto krausOperators = GenerateKrausOperators(std::clamp(channelStrength, 0.0, 1.0), numQubits);
    if (krausOperators.empty()) {
      throw std::runtime_error("empty Kraus representation");
    }
    const Eigen::Index dimension = krausOperators.front().rows();
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(dimension, dimension);
    for (const auto& krausOperator : krausOperators) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    if (!completeness.isApprox(Eigen::MatrixXcd::Identity(dimension, dimension), KRAUS_COMPLETENESS_TOLERANCE)) {
      throw std::runtime_error("incomplete Kraus representation");
    }
  } catch (const std::exception&) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity does not "
        "produce a physical channel.");
  }

  return std::clamp(channelStrength, 0.0, 1.0);
}

double NonunitaryWithFixedRatios::ResolveChannelInfidelity(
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
  const auto [wrstInfidelityPerStrength, averageInfidelityPerStrength] = GetInfidelityPerStrength(numQubits);
  (void)averageInfidelityPerStrength;
  const double resolvedWrstInfidelity = channelStrength * wrstInfidelityPerStrength;

  cachedResolvedChannelInfidelities[physicalMetric][numQubits][QuantizeDouble(noiseParameter)] = resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits][QuantizeDouble(resolvedWrstInfidelity)] = channelStrength;
  return resolvedWrstInfidelity;
}

void NonunitaryWithFixedRatios::ParseArgs(const std::string& args) {
  const auto tokens = SplitStringEveryDelimiter(args, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument("Invalid format for NonunitaryWithFixedRatios channel args. Expected 'a|b'.");
  }

  numNonidentityTerms = ParseSize(tokens[0], "NonunitaryWithFixedRatios::ParseArgs non-identity term count");
  identifier = ParseSize(tokens[1], "NonunitaryWithFixedRatios::ParseArgs identifier");
  localLeftWeight = 1.0 / 3.0;
  localRightWeight = 1.0 / 3.0;
  correlatedWeight = 1.0 / 3.0;
  twoQubitWeightKey = "1_1_1";
  if (tokens.size() == 5) {
    const std::size_t leftRatio = ParseSize(tokens[2], "NonunitaryWithFixedRatios::ParseArgs left weight");
    const std::size_t rightRatio = ParseSize(tokens[3], "NonunitaryWithFixedRatios::ParseArgs right weight");
    const std::size_t correlatedRatio = ParseSize(tokens[4], "NonunitaryWithFixedRatios::ParseArgs correlated weight");
    const double totalWeight = leftRatio + rightRatio + correlatedRatio;
    localLeftWeight = leftRatio / totalWeight;
    localRightWeight = rightRatio / totalWeight;
    correlatedWeight = correlatedRatio / totalWeight;
    twoQubitWeightKey = tokens[2] + "_" + tokens[3] + "_" + tokens[4];
  }

  if (numNonidentityTerms <= 1) {
    throw std::invalid_argument(
        "NonunitaryWithFixedRatios::ParseArgs: Number of non-identity terms must be greater than 1.");
  }
}

std::string NonunitaryWithFixedRatios::GetBaseIdentifier() const {
  return ConstructParameterizedIdentifier(
      "NonunitaryWithFixedRatios", std::to_string(numNonidentityTerms) + "|" + std::to_string(identifier));
}

void NonunitaryWithFixedRatios::SetNonidentityRatios() {
  if (GetChannelIdentifier(false) == GetBaseIdentifier()) {
    GenerateRandomNonidentityRatios();
    return;
  }
  const NonunitaryWithFixedRatios baseChannel(
      std::to_string(numNonidentityTerms) + "|" + std::to_string(identifier), channelInfidelityRange);
  nonidentityRatios = baseChannel.nonidentityRatios;
}

void NonunitaryWithFixedRatios::GenerateRandomNonidentityRatios() {
  std::mt19937_64 engine(DeriveSeed(GetBaseIdentifier()));

  std::vector<double> infidelities = GenerateRange(
      RANDOM_CHANNEL_VALIDATION_MINIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_MAXIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_POINT_COUNT,
      true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());

  if (Verbose()) {
    std::cout << "NonunitaryWithFixedRatios Channel Generation [" << numNonidentityTerms << "]: \n";
  }

  std::vector<std::string> sortedKeys;
  for (const auto& [channelName, channelPTM] : GetStabilizerChannelPTMs(1)) {
    if (channelName != "I") {
      sortedKeys.push_back(channelName);
    }
  }
  if (sortedKeys.size() < numNonidentityTerms) {
    throw std::runtime_error(
        "NonunitaryWithFixedRatios::GenerateRandomNonidentityRatios: not enough stabilizer channels to assign " +
        std::to_string(numNonidentityTerms) + " terms.");
  }
  std::sort(sortedKeys.begin(), sortedKeys.end());

  std::string lastValidationFailure = "candidate failed validation without an exception";
  for (std::size_t attempt = 0; attempt < RANDOM_CHANNEL_MAXIMUM_ATTEMPTS; ++attempt) {
    bool valid = false;
    try {
      nonidentityRatios.clear();
      infidelityPerStrengthByQubitCount.clear();
      std::vector<std::string> availableKeys = sortedKeys;
      ChannelBaseShuffleLabels(availableKeys, engine);

      const std::size_t negativeCount = 1 + DrawIndex(engine, numNonidentityTerms - 1);
      const std::size_t positiveCount = numNonidentityTerms - negativeCount;

      const double minimumExponent = std::log10(MINIMUM_TOTAL_NEGATIVITY);
      const double maximumExponent = std::log10(MAXIMUM_TOTAL_NEGATIVITY);
      const double negativityExponent =
          minimumExponent + (maximumExponent - minimumExponent) * DrawUnitInterval(engine);
      const double totalNegativity = std::pow(10.0, negativityExponent);

      const auto negativeWeights = ChannelBaseDrawSimplexWeights(negativeCount, engine);
      const auto positiveWeights = ChannelBaseDrawSimplexWeights(positiveCount, engine);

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

      GenerateTwoQubitCorrelatedLabels(engine);

      valid = true;
      for (const auto& infidelity : infidelities) {
        auto channelStrength = ComputeChannelStrengthAtTargetInfidelity(infidelity, 1);
        Eigen::Matrix4d channelPTM = GenerateChannelPTM(channelStrength, 1);

        Eigen::MatrixXcd choiMatrix = ConstructChoiFromPTM(channelPTM);
        Eigen::ComplexEigenSolver<Eigen::MatrixXcd> ces;
        ces.compute(choiMatrix, false);
        const auto eigenValues = ces.eigenvalues();
        for (Eigen::Index i = 0; i < choiMatrix.rows(); ++i) {
          if (std::abs(eigenValues(i).imag()) > CHOI_EIGENVALUE_IMAGINARY_TOLERANCE) {
            valid = false;
            break;
          }
          if (eigenValues(i).real() <= -1 * infidelity / RANDOM_CHANNEL_VALIDATION_INFIDELITY_DIVISOR) {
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
        if (!sumKrausConjugateProducts.isApprox(
                Eigen::MatrixXcd::Identity(krausDim, krausDim), TWO_QUBIT_COMPLETENESS_TOLERANCE)) {
          valid = false;
          break;
        }

        const Eigen::MatrixXd analyticTwoQubitPTM = GenerateChannelPTM(channelStrengthTwoQubit, 2);
        const Eigen::MatrixXd krausTwoQubitPTM = ComputePauliTransferMatrix(krausTwoQubit);
        if (!analyticTwoQubitPTM.isApprox(krausTwoQubitPTM, ANALYTIC_PTM_AGREEMENT_TOLERANCE)) {
          valid = false;
          break;
        }

        std::unordered_map<std::string, double> distribution;
        distribution["I"] = (1.0 - channelStrength);
        for (const auto& [Si, ai] : nonidentityRatios) {
          distribution[Si] = channelStrength * ai;
        }
        double negativity = 0;
        double exactSum = 0.0;
        for (const auto& [stabilizerOpName, qprob] : distribution) {
          (void)stabilizerOpName;
          exactSum += qprob;
          if (qprob < 0) {
            negativity += std::abs(qprob);
          }
        }
        if (std::abs(1.0 - exactSum) > infidelity / RANDOM_CHANNEL_VALIDATION_INFIDELITY_DIVISOR ||
            negativity < infidelity / RANDOM_CHANNEL_VALIDATION_INFIDELITY_DIVISOR) {
          valid = false;
        }
        if (Verbose()) {
          std::cout << std::scientific << "\tInfidelity: " << infidelity << " | Negativity: " << negativity
                    << " | Exact Dist. Precision: " << std::abs(1.0 - exactSum) << std::fixed << "\n";
        }
        if (!valid) {
          break;
        }
      }
      if (!valid) {
        lastValidationFailure = "candidate failed Choi-eigenvalue, two-qubit Kraus, or negativity validation";
      }
    } catch (const std::exception& e) {
      valid = false;
      lastValidationFailure = e.what();
      if (Verbose()) {
        std::cerr << "Note: rejected a candidate (" << e.what() << "); retrying.\n";
      }
    } catch (...) {
      valid = false;
      lastValidationFailure = "unknown exception";
      if (Verbose()) {
        std::cerr << "Note: rejected a candidate (unknown exception); retrying.\n";
      }
    }
    if (valid) {
      if (Verbose()) {
        std::cout << "\n";
      }
      return;
    }
  }

  nonidentityRatios.clear();
  twoQubitCorrelatedLabels.clear();
  infidelityPerStrengthByQubitCount.clear();
  throw std::runtime_error(
      "NonunitaryWithFixedRatios::GenerateRandomNonidentityRatios: failed to generate valid ratios for " +
      GetBaseIdentifier() + " after " + std::to_string(RANDOM_CHANNEL_MAXIMUM_ATTEMPTS) +
      " attempts; last validation failure: " + lastValidationFailure + ".");
}

Eigen::MatrixXd NonunitaryWithFixedRatios::GenerateChannelPTM(double channelStrength, std::size_t numQubits) const {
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
      const Eigen::MatrixXd& correlated = twoQubitStabilizerChannelPTMs.at(twoQubitCorrelatedLabels.at(Si));
      twoQubitPTM += channelStrength * ai *
          (localLeftWeight * localLeft + localRightWeight * localRight + correlatedWeight * correlated);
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

void NonunitaryWithFixedRatios::GenerateTwoQubitCorrelatedLabels(std::mt19937_64& engine) const {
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
    for (const auto& label : containedSelectedLabels) {
      candidatesByLabel[label].push_back(twoQubitLabel);
    }
  }

  twoQubitCorrelatedLabels.clear();
  infidelityPerStrengthByQubitCount.erase(2);
  for (const auto& [label, ratio] : nonidentityRatios) {
    (void)ratio;
    auto& candidates = candidatesByLabel[label];
    if (candidates.empty()) {
      throw std::runtime_error(
          "NonunitaryWithFixedRatios::GenerateTwoQubitCorrelatedLabels: no two-qubit candidates for " + label);
    }
    std::sort(candidates.begin(), candidates.end());
    twoQubitCorrelatedLabels[label] = candidates[DrawIndex(engine, candidates.size())];
  }
}

void NonunitaryWithFixedRatios::EnsureTwoQubitCorrelatedLabels() const {
  if (!twoQubitCorrelatedLabels.empty()) {
    return;
  }

  std::mt19937_64 engine(
      DeriveSeed(GetBaseIdentifier() + std::string(CHANNEL_TWO_QUBIT_IDENTITY_SUFFIX) + twoQubitWeightKey));
  for (std::size_t attempt = 0; attempt < RANDOM_CHANNEL_MAXIMUM_ATTEMPTS; ++attempt) {
    GenerateTwoQubitCorrelatedLabels(engine);
    if (ValidateTwoQubitCorrelatedLabels()) {
      return;
    }
  }

  twoQubitCorrelatedLabels.clear();
  throw std::runtime_error(
      "NonunitaryWithFixedRatios::EnsureTwoQubitCorrelatedLabels: failed to generate a valid two-qubit "
      "correlated-label map for " +
      GetChannelIdentifier());
}

bool NonunitaryWithFixedRatios::ValidateTwoQubitCorrelatedLabels() const {
  std::vector<double> infidelities = GenerateRange(
      RANDOM_CHANNEL_VALIDATION_MINIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_MAXIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_POINT_COUNT,
      true);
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
      if (!sumKrausConjugateProducts.isApprox(
              Eigen::MatrixXcd::Identity(krausDim, krausDim), TWO_QUBIT_COMPLETENESS_TOLERANCE)) {
        return false;
      }

      const Eigen::MatrixXd analyticPTM = GenerateChannelPTM(channelStrengthTwoQubit, 2);
      const Eigen::MatrixXd krausPTM = ComputePauliTransferMatrix(krausTwoQubit);
      if (!analyticPTM.isApprox(krausPTM, ANALYTIC_PTM_AGREEMENT_TOLERANCE)) {
        return false;
      }
    }
  } catch (...) {
    return false;
  }
  return true;
}

std::unique_ptr<ChannelBase> NonunitaryWithFixedRatios::Clone() const {
  return std::make_unique<NonunitaryWithFixedRatios>(*this);
}
