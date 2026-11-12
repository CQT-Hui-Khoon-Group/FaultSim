////////////////////////////////////////////////////////////
/// @file Unitary.cpp
/// @brief Implementation of the Unitary class for customizable unitary noise model.
///
/// WRST and AVG denote worst-case and average channel infidelity.
///
/// This file contains the implementation of the Unitary class methods,
/// which implements a customizable unitary noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Unitary.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

////////////////////////////////////////////////////////////
/// @brief Rounding allowance in radians on rotation strengths and on the monotone-branch angle bound pi.
////////////////////////////////////////////////////////////
static constexpr double ANGLE_ROUNDING_TOLERANCE = 1e-12;

Unitary::Unitary(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(ConstructParameterizedIdentifier("Unitary", NormalizeArgumentFormat(channelArgs)), noiseRange) {
  ParseRotation(NormalizeArgumentFormat(channelArgs));
}

std::string Unitary::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const std::string normalizedArgs = RemoveWhitespace(encodingArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 1 && tokens.size() != 4) {
    throw std::invalid_argument("Unitary::NormalizeArgumentFormat: Expected 'A' or 'A|b|c|d'.");
  }

  std::string rotation = tokens[0];
  if (rotation == "x" || rotation == "y" || rotation == "z") {
    rotation = std::string(1, static_cast<char>(std::toupper(rotation[0])));
  }
  if (rotation != "X" && rotation != "Y" && rotation != "Z") {
    const std::uint64_t index = ParseUInt64(rotation, "Unitary::NormalizeArgumentFormat rotation index");
    rotation = std::to_string(index);
  }

  if (tokens.size() == 1) {
    return rotation;
  }

  std::size_t weights[3] = {0, 0, 0};
  std::size_t totalWeight = 0;
  std::size_t gcd = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    const std::string& token = tokens[i + 1];
    weights[i] = ParseSize(token, "Unitary::NormalizeArgumentFormat two-qubit weight");
    totalWeight += weights[i];
    gcd = std::gcd(gcd, weights[i]);
  }
  if (totalWeight == 0) {
    throw std::invalid_argument("Unitary::NormalizeArgumentFormat: two-qubit weights cannot all be zero.");
  }

  if (gcd > 1) {
    for (std::size_t& weight : weights) {
      weight /= gcd;
    }
  }
  if (weights[0] == 0 && weights[1] == 0 && weights[2] == 1) {
    return rotation;
  }

  return rotation + "|" + std::to_string(weights[0]) + "|" + std::to_string(weights[1]) + "|" +
      std::to_string(weights[2]);
}

std::vector<double> Unitary::CalculateGeneratorEigenvalues(std::size_t numQubits) const {
  if (numQubits == 1) {
    return {-1.0, 1.0};
  }
  if (numQubits != 2) {
    throw std::invalid_argument(
        "Unitary::CalculateGeneratorEigenvalues: only one- and two-qubit generators are supported.");
  }

  std::vector<double> eigenvalues;
  eigenvalues.reserve(4);
  for (const double firstEigenvalue : {-1.0, 1.0}) {
    for (const double secondEigenvalue : {-1.0, 1.0}) {
      eigenvalues.push_back(
          twoQubitAIWeight * firstEigenvalue + twoQubitIAWeight * secondEigenvalue +
          twoQubitAAWeight * firstEigenvalue * secondEigenvalue);
    }
  }
  return eigenvalues;
}

double Unitary::CalculateWrstInfidelityAtStrength(double channelStrength, std::size_t numQubits) const {
  if (!std::isfinite(channelStrength) || channelStrength < -ANGLE_ROUNDING_TOLERANCE ||
      channelStrength > M_PI + ANGLE_ROUNDING_TOLERANCE) {
    throw std::invalid_argument("Unitary::CalculateWrstInfidelityAtStrength: channel strength is outside [0, pi].");
  }

  const std::vector<double> eigenvalues = CalculateGeneratorEigenvalues(numQubits);
  const auto [minimumIt, maximumIt] = std::minmax_element(eigenvalues.begin(), eigenvalues.end());
  const double spectralDiameter = *maximumIt - *minimumIt;
  if (!std::isfinite(spectralDiameter) || spectralDiameter <= 0.0) {
    throw std::runtime_error(
        "Unitary::CalculateWrstInfidelityAtStrength: generator spectral diameter must be finite and positive.");
  }

  const double boundedStrength = std::clamp(channelStrength, 0.0, M_PI);
  if (boundedStrength * spectralDiameter / 2.0 > M_PI + ANGLE_ROUNDING_TOLERANCE) {
    throw std::runtime_error(
        "Unitary::CalculateWrstInfidelityAtStrength: generator leaves the monotone unit-circle branch.");
  }

  return std::clamp(std::pow(std::sin(boundedStrength * spectralDiameter / 4.0), 2), 0.0, 1.0);
}

double Unitary::CalculateAverageInfidelityAtStrength(double channelStrength, std::size_t numQubits) const {
  if (!std::isfinite(channelStrength) || channelStrength < -ANGLE_ROUNDING_TOLERANCE ||
      channelStrength > M_PI + ANGLE_ROUNDING_TOLERANCE) {
    throw std::invalid_argument("Unitary::CalculateAverageInfidelityAtStrength: channel strength is outside [0, pi].");
  }

  const std::vector<double> eigenvalues = CalculateGeneratorEigenvalues(numQubits);
  const double dimension = static_cast<double>(std::size_t{1} << numQubits);
  std::complex<double> trace = 0.0;
  const double boundedStrength = std::clamp(channelStrength, 0.0, M_PI);
  for (const double eigenvalue : eigenvalues) {
    trace += std::exp(std::complex<double>(0.0, -0.5 * boundedStrength * eigenvalue));
  }

  return std::clamp((dimension * dimension - std::norm(trace)) / (dimension * (dimension + 1.0)), 0.0, 1.0);
}

double Unitary::ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, numQubits);
  }
  if (!std::isfinite(targetInfidelity) || targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: target infidelity must be in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const std::vector<double> eigenvalues = CalculateGeneratorEigenvalues(numQubits);
  const auto [minimumIt, maximumIt] = std::minmax_element(eigenvalues.begin(), eigenvalues.end());
  const double spectralDiameter = *maximumIt - *minimumIt;
  if (!std::isfinite(spectralDiameter) || spectralDiameter <= 0.0) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: generator spectral diameter must be finite and positive.");
  }
  if (M_PI * spectralDiameter / 2.0 > M_PI + ANGLE_ROUNDING_TOLERANCE) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: generator leaves the monotone unit-circle branch before "
        "the maximum strength.");
  }

  const double maximumInfidelity = CalculateWrstInfidelityAtStrength(M_PI, numQubits);
  const double allowedError = std::max(
      CHANNEL_STRENGTH_ABSOLUTE_METRIC_TOLERANCE, targetInfidelity * CHANNEL_STRENGTH_RELATIVE_METRIC_TOLERANCE);
  if (targetInfidelity > maximumInfidelity + allowedError) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: requested WRST metric " + std::to_string(targetInfidelity) +
        " exceeds maximum achieved metric " + std::to_string(maximumInfidelity) + " at maximum physical strength " +
        std::to_string(M_PI) + " for " + GetChannelIdentifier() + " on " + std::to_string(numQubits) + " qubits.");
  }

  const double channelStrength =
      4.0 * std::asin(std::sqrt(std::clamp(targetInfidelity, 0.0, maximumInfidelity))) / spectralDiameter;
  const double achievedInfidelity = CalculateWrstInfidelityAtStrength(channelStrength, numQubits);
  if (!std::isfinite(channelStrength) || channelStrength < 0.0 || channelStrength > M_PI ||
      std::abs(achievedInfidelity - targetInfidelity) > allowedError) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: exact WRST inversion failed final validation.");
  }

  cachedChannelStrengths[numQubits][QuantizeDouble(targetInfidelity)] = channelStrength;
  return channelStrength;
}

double Unitary::ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(targetInfidelity, numQubits);
  }
  if (!std::isfinite(targetInfidelity) || targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "Unitary::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity must be in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const double maximumInfidelity = CalculateAverageInfidelityAtStrength(M_PI, numQubits);
  const double allowedError = std::max(
      CHANNEL_STRENGTH_ABSOLUTE_METRIC_TOLERANCE, targetInfidelity * CHANNEL_STRENGTH_RELATIVE_METRIC_TOLERANCE);
  if (targetInfidelity > maximumInfidelity + allowedError) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetAverageInfidelity: requested AVG metric " +
        std::to_string(targetInfidelity) + " exceeds maximum achieved metric " + std::to_string(maximumInfidelity) +
        " at maximum physical strength " + std::to_string(M_PI) + " for " + GetChannelIdentifier() + " on " +
        std::to_string(numQubits) + " qubits.");
  }

  double channelStrength = 0.0;
  if (numQubits == 1) {
    channelStrength = 2.0 * std::asin(std::sqrt(std::clamp(1.5 * targetInfidelity, 0.0, 1.0)));
  } else {
    std::vector<double> eigenvalues = CalculateGeneratorEigenvalues(numQubits);
    std::sort(eigenvalues.begin(), eigenvalues.end());

    std::vector<std::pair<double, std::size_t>> distinctEigenvalues;
    constexpr double eigenvalueTolerance = 1e-12;
    for (const double eigenvalue : eigenvalues) {
      if (distinctEigenvalues.empty() ||
          std::abs(eigenvalue - distinctEigenvalues.back().first) > eigenvalueTolerance) {
        distinctEigenvalues.push_back({eigenvalue, 1});
      } else {
        ++distinctEigenvalues.back().second;
      }
    }

    const bool hasBalancedTwoLevelSpectrum =
        (distinctEigenvalues.size() == 2 && distinctEigenvalues[0].second == 2 && distinctEigenvalues[1].second == 2);
    if (hasBalancedTwoLevelSpectrum) {
      const double spectralDiameter = distinctEigenvalues[1].first - distinctEigenvalues[0].first;
      channelStrength = 4.0 * std::asin(std::sqrt(std::clamp(1.25 * targetInfidelity, 0.0, 1.0))) / spectralDiameter;
    } else {
      channelStrength = SolveMonotoneChannelMetric(
          targetInfidelity,
          M_PI,
          allowedError,
          [&](double trialStrength) -> std::optional<double> {
            return CalculateAverageInfidelityAtStrength(trialStrength, numQubits);
          },
          "Unitary::ComputeChannelStrengthAtTargetAverageInfidelity for " + GetChannelIdentifier() + " on " +
              std::to_string(numQubits) + " qubits using ChannelInfidelity(AVG)");
    }
  }

  const double achievedInfidelity = CalculateAverageInfidelityAtStrength(channelStrength, numQubits);
  if (!std::isfinite(channelStrength) || channelStrength < 0.0 || channelStrength > M_PI ||
      std::abs(achievedInfidelity - targetInfidelity) > allowedError) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetAverageInfidelity: exact AVG inversion failed final validation.");
  }

  return channelStrength;
}

double Unitary::ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ResolveChannelInfidelity(noiseParameter, numQubits, physicalMetric);
  }
  if (physicalMetric == "ChannelInfidelity" || physicalMetric == "ChannelInfidelity(WRST)") {
    const double channelStrength = ComputeChannelStrengthAtTargetInfidelity(noiseParameter, numQubits);
    cachedChannelStrengths[numQubits][QuantizeDouble(noiseParameter)] = channelStrength;
    return noiseParameter;
  }
  if (physicalMetric != "ChannelInfidelity(AVG)") {
    throw std::invalid_argument("Unitary::ResolveChannelInfidelity: unsupported physicalMetric: " + physicalMetric);
  }

  const std::int64_t noiseParameterLane = QuantizeDouble(noiseParameter);
  const auto cachedMetricIt = cachedResolvedChannelInfidelities.find(physicalMetric);
  if (cachedMetricIt != cachedResolvedChannelInfidelities.end()) {
    const auto cachedQubitIt = cachedMetricIt->second.find(numQubits);
    if (cachedQubitIt != cachedMetricIt->second.end()) {
      const auto cachedInfidelityIt = cachedQubitIt->second.find(noiseParameterLane);
      if (cachedInfidelityIt != cachedQubitIt->second.end()) {
        return cachedInfidelityIt->second;
      }
    }
  }

  const std::filesystem::path cacheFilePath = LoadResolvedChannelInfidelityCache(physicalMetric);

  auto& resolvedByQubit = cachedResolvedChannelInfidelities[physicalMetric][numQubits];
  if (resolvedByQubit.contains(noiseParameterLane)) {
    return resolvedByQubit.at(noiseParameterLane);
  }

  const double channelStrength = ComputeChannelStrengthAtTargetAverageInfidelity(noiseParameter, numQubits);
  const double resolvedWrstInfidelity = CalculateWrstInfidelityAtStrength(channelStrength, numQubits);
  resolvedByQubit[noiseParameterLane] = resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits][QuantizeDouble(resolvedWrstInfidelity)] = channelStrength;
  SaveResolvedChannelInfidelityCacheEntryToFile(cacheFilePath, numQubits, noiseParameter, resolvedWrstInfidelity);

  return resolvedWrstInfidelity;
}

void Unitary::ParseRotation(const std::string& args) {
  const auto tokens = SplitStringEveryDelimiter(args, '|');
  const std::string rotation = tokens[0];
  rotationIndexArgs = rotation;
  twoQubitAIWeight = 0.0;
  twoQubitIAWeight = 0.0;
  twoQubitAAWeight = 1.0;
  if (tokens.size() == 4) {
    const std::size_t aiWeight = ParseSize(tokens[1], "Unitary::ParseRotation AI weight");
    const std::size_t iaWeight = ParseSize(tokens[2], "Unitary::ParseRotation IA weight");
    const std::size_t aaWeight = ParseSize(tokens[3], "Unitary::ParseRotation AA weight");
    const double totalWeight = aiWeight + iaWeight + aaWeight;
    twoQubitAIWeight = aiWeight / totalWeight;
    twoQubitIAWeight = iaWeight / totalWeight;
    twoQubitAAWeight = aaWeight / totalWeight;
  }

  if (rotation == "X") {
    theta = M_PI / 2.0;
    phi = 0;
  } else if (rotation == "Y") {
    theta = M_PI / 2.0;
    phi = M_PI / 2.0;
  } else if (rotation == "Z") {
    theta = 0;
    phi = 0;
  } else {
    SetRandomRotation();
  }
}

void Unitary::SetRandomRotation() {
  const std::string baseIdentifier = ConstructParameterizedIdentifier("Unitary", rotationIndexArgs);
  ClearRequestedFamilyCaches(baseIdentifier);
  if (GetChannelIdentifier(false) == baseIdentifier) {
    GenerateRandomRotation();
    return;
  }
  const Unitary baseChannel(rotationIndexArgs, channelInfidelityRange);
  theta = baseChannel.theta;
  phi = baseChannel.phi;
}

void Unitary::GenerateRandomRotation() {
  std::mt19937_64 engine(DeriveSeed(ConstructParameterizedIdentifier("Unitary", rotationIndexArgs)));

  std::vector<double> infidelities = GenerateRange(
      RANDOM_CHANNEL_VALIDATION_MINIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_MAXIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_POINT_COUNT,
      true);
  std::sort(infidelities.begin(), infidelities.end());

  if (Verbose()) {
    std::cout << "Unitary Channel Generation: \n";
  }

  std::string lastValidationFailure = "candidate failed validation without an exception";
  for (auto& [tolerance, regions] : cachedStableChannelDistributionRegions) {
    (void)tolerance;
    regions.erase(1);
  }
  for (auto& [tolerance, regions] : cachedStableChannelDistributionRegions) {
    (void)tolerance;
    regions.erase(2);
  }
  std::vector<StableChannelDistributionRegion> acceptedOneQubitRegions;
  std::vector<StableChannelDistributionRegion> acceptedTwoQubitRegions;
  bool oneQubitRegionsToSave = false;
  bool twoQubitRegionsToSave = false;
  bool accepted = false;
  for (std::size_t attempt = 0; attempt < RANDOM_CHANNEL_MAXIMUM_ATTEMPTS && !accepted; ++attempt) {
    try {
      theta = M_PI * DrawStandardNormal(engine);
      phi = 2 * M_PI * DrawStandardNormal(engine);

      const double xComponent = std::sin(theta) * std::cos(phi);
      const double yComponent = std::sin(theta) * std::sin(phi);
      const double zComponent = std::cos(theta);
      const Eigen::MatrixXcd sigma = xComponent * X + yComponent * Y + zComponent * Z;
      const Eigen::MatrixXcd twoQubitGenerator = twoQubitAIWeight * Eigen::kroneckerProduct(sigma, I).eval() +
          twoQubitIAWeight * Eigen::kroneckerProduct(I, sigma).eval() +
          twoQubitAAWeight * Eigen::kroneckerProduct(sigma, sigma).eval();
      constexpr double hermitianTolerance = 1e-12;
      if (!sigma.allFinite() || !twoQubitGenerator.allFinite() ||
          !sigma.isApprox(sigma.adjoint(), hermitianTolerance) ||
          !twoQubitGenerator.isApprox(twoQubitGenerator.adjoint(), hermitianTolerance)) {
        lastValidationFailure = "candidate generator is nonfinite or non-Hermitian";
        continue;
      }

      bool valid = true;
      for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
        const std::vector<double> eigenvalues = CalculateGeneratorEigenvalues(numQubits);
        const auto [minimumIt, maximumIt] = std::minmax_element(eigenvalues.begin(), eigenvalues.end());
        const double spectralDiameter = *maximumIt - *minimumIt;
        if (!std::isfinite(spectralDiameter) || spectralDiameter <= 0.0 ||
            M_PI * spectralDiameter / 2.0 > M_PI + ANGLE_ROUNDING_TOLERANCE) {
          valid = false;
          lastValidationFailure = "candidate generator has an invalid spectral diameter or monotone arc";
          break;
        }
      }
      if (!valid) {
        continue;
      }

      auto [oneQubitStableRegions, oneQubitRegionsConstructed] = LoadOrConstructStableChannelDistributionRegions(1);
      auto [twoQubitStableRegions, twoQubitRegionsConstructed] = LoadOrConstructStableChannelDistributionRegions(2);

      for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
        const auto& stableRegions = ((numQubits == 1) ? oneQubitStableRegions : twoQubitStableRegions);
        for (const auto& infidelity : infidelities) {
          if (QuantizeDouble(infidelity) < stableRegions.front().minimumChannelInfidelityLane) {
            continue;
          }

          auto [krausOperators, channelStrength] = ComputeKrausOperators(infidelity, numQubits);
          (void)(channelStrength);
          auto channelPTM = ComputePauliTransferMatrix(krausOperators);
          const std::int64_t infidelityLane = QuantizeDouble(infidelity);
          const auto regionIt = std::find_if(
              stableRegions.begin(),
              stableRegions.end(),
              [infidelityLane](const StableChannelDistributionRegion& region) {
                return infidelityLane >= region.minimumChannelInfidelityLane &&
                    infidelityLane < region.maximumChannelInfidelityLaneExclusive;
              });
          if (regionIt == stableRegions.end()) {
            throw std::runtime_error(
                "Unitary::GenerateRandomRotation: stable regions do not cover a validation target.");
          }
          auto distribution =
              CalculateRestrictedChannelDistribution(channelPTM, infidelity, regionIt->referenceDistribution);
          double negativity = 0;
          double exactSum = 0.0;
          for (const auto& [stabilizerOpName, qprob] : distribution) {
            (void)stabilizerOpName;
            if (qprob < 0.0) {
              negativity += std::abs(qprob);
            }
            exactSum += qprob;
          }
          if (std::abs(1.0 - exactSum) > infidelity / RANDOM_CHANNEL_VALIDATION_INFIDELITY_DIVISOR ||
              negativity < infidelity / RANDOM_CHANNEL_VALIDATION_INFIDELITY_DIVISOR) {
            valid = false;
          }
          if (Verbose()) {
            std::cout << std::scientific << "\tQubits: " << numQubits << " | Infidelity: " << infidelity
                      << " | Negativity: " << negativity << " | Exact Dist. Precision: " << std::abs(1.0 - exactSum)
                      << std::fixed << "\n";
          }
          if (!valid) {
            lastValidationFailure = "candidate failed Kraus, reconstruction, or negativity validation";
            break;
          }
        }
        if (!valid) {
          break;
        }
      }
      if (!valid) {
        continue;
      }

      acceptedOneQubitRegions = std::move(oneQubitStableRegions);
      acceptedTwoQubitRegions = std::move(twoQubitStableRegions);
      oneQubitRegionsToSave = oneQubitRegionsConstructed;
      twoQubitRegionsToSave = twoQubitRegionsConstructed;
      accepted = true;
    } catch (const std::exception& e) {
      lastValidationFailure = e.what();
      if (Verbose()) {
        std::cerr << "Note: rejected a candidate (" << e.what() << "); retrying.\n";
      }
    } catch (...) {
      lastValidationFailure = "unknown exception";
      if (Verbose()) {
        std::cerr << "Note: rejected a candidate (unknown exception); retrying.\n";
      }
    }
  }

  if (!accepted) {
    throw std::runtime_error(
        "Unitary::GenerateRandomRotation: failed to generate a valid random rotation for " + GetChannelIdentifier() +
        " after " + std::to_string(RANDOM_CHANNEL_MAXIMUM_ATTEMPTS) +
        " attempts; last validation failure: " + lastValidationFailure + ".");
  }
  // Saved outside the candidate loop so a write failure stops the run instead of rejecting the accepted candidate.
  if (oneQubitRegionsToSave) {
    SaveStableChannelDistributionRegionsToFile(1, acceptedOneQubitRegions);
  }
  if (twoQubitRegionsToSave) {
    SaveStableChannelDistributionRegionsToFile(2, acceptedTwoQubitRegions);
  }
  cachedStableChannelDistributionRegions[0][1] = std::move(acceptedOneQubitRegions);
  cachedStableChannelDistributionRegions[0][2] = std::move(acceptedTwoQubitRegions);
  if (Verbose()) {
    std::cout << "\n";
  }
}

std::vector<Eigen::MatrixXcd> Unitary::GenerateKrausOperators(double channelStrength, std::size_t numQubits) const {
  double a = std::sin(theta) * std::cos(phi);
  double b = std::sin(theta) * std::sin(phi);
  double c = std::cos(theta);
  Eigen::MatrixXcd Sigma = a * X + b * Y + c * Z;
  Eigen::MatrixXcd rotationOp = (-std::complex<double>(0, channelStrength) * Sigma / 2.0).exp();

  if (numQubits == 1) {
    return {rotationOp};
  }
  if (numQubits == 2) {
    const Eigen::MatrixXcd generator = twoQubitAIWeight * Eigen::kroneckerProduct(Sigma, I).eval() +
        twoQubitIAWeight * Eigen::kroneckerProduct(I, Sigma).eval() +
        twoQubitAAWeight * Eigen::kroneckerProduct(Sigma, Sigma).eval();
    return {(-std::complex<double>(0, channelStrength) * generator / 2.0).exp()};
  }

  std::vector<Eigen::MatrixXcd> krausOperators = {rotationOp};
  return ExtendChannel(krausOperators, numQubits);
}

bool Unitary::IsUnitary() const {
  return true;
}

std::unique_ptr<ChannelBase> Unitary::Clone() const {
  return std::make_unique<Unitary>(*this);
}
