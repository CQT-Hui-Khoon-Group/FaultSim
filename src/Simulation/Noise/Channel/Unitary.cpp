////////////////////////////////////////////////////////////
/// @file Unitary.cpp
/// @brief Implementation of the Unitary class for customizable unitary noise model.
///
/// This file contains the implementation of the Unitary class methods,
/// which implements a customizable unitary noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Unitary.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>

Unitary::Unitary(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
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
    const std::uint64_t index = ParseUInt64(
        rotation,
        "Unitary::NormalizeArgumentFormat rotation index");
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
    weights[i] = ParseSize(
        token,
        "Unitary::NormalizeArgumentFormat two-qubit weight");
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

  return rotation + "|" + std::to_string(weights[0]) + "|" +
      std::to_string(weights[1]) + "|" + std::to_string(weights[2]);
}

std::vector<double> Unitary::CalculateGeneratorEigenvalues(
    std::size_t numQubits) const {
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
          twoQubitAIWeight * firstEigenvalue +
          twoQubitIAWeight * secondEigenvalue +
          twoQubitAAWeight *
              firstEigenvalue * secondEigenvalue);
    }
  }
  return eigenvalues;
}

double Unitary::CalculateWrstInfidelityAtStrength(
    double channelStrength,
    std::size_t numQubits) const {
  constexpr double strengthTolerance = 1e-12;
  if (!std::isfinite(channelStrength) ||
      channelStrength < -strengthTolerance ||
      channelStrength > M_PI + strengthTolerance) {
    throw std::invalid_argument(
        "Unitary::CalculateWrstInfidelityAtStrength: channel strength is outside [0, pi].");
  }

  const std::vector<double> eigenvalues =
      CalculateGeneratorEigenvalues(numQubits);
  const auto [minimumIt, maximumIt] =
      std::minmax_element(
          eigenvalues.begin(),
          eigenvalues.end());
  const double spectralDiameter =
      *maximumIt - *minimumIt;
  if (!std::isfinite(spectralDiameter) ||
      spectralDiameter <= 0.0) {
    throw std::runtime_error(
        "Unitary::CalculateWrstInfidelityAtStrength: generator spectral diameter must be finite and positive.");
  }

  const double boundedStrength =
      std::clamp(channelStrength, 0.0, M_PI);
  if (boundedStrength * spectralDiameter / 2.0 >
      M_PI + strengthTolerance) {
    throw std::runtime_error(
        "Unitary::CalculateWrstInfidelityAtStrength: generator leaves the monotone unit-circle branch.");
  }

  return std::clamp(
      std::pow(
          std::sin(
              boundedStrength *
              spectralDiameter / 4.0),
          2),
      0.0,
      1.0);
}

double Unitary::CalculateAverageInfidelityAtStrength(
    double channelStrength,
    std::size_t numQubits) const {
  constexpr double strengthTolerance = 1e-12;
  if (!std::isfinite(channelStrength) ||
      channelStrength < -strengthTolerance ||
      channelStrength > M_PI + strengthTolerance) {
    throw std::invalid_argument(
        "Unitary::CalculateAverageInfidelityAtStrength: channel strength is outside [0, pi].");
  }

  const std::vector<double> eigenvalues =
      CalculateGeneratorEigenvalues(numQubits);
  const double dimension =
      static_cast<double>(std::size_t{1} << numQubits);
  std::complex<double> trace = 0.0;
  const double boundedStrength =
      std::clamp(channelStrength, 0.0, M_PI);
  for (const double eigenvalue : eigenvalues) {
    trace += std::exp(
        std::complex<double>(
            0.0,
            -0.5 *
                boundedStrength *
                eigenvalue));
  }

  return std::clamp(
      (dimension * dimension -
       std::norm(trace)) /
          (dimension * (dimension + 1.0)),
      0.0,
      1.0);
}

double Unitary::ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetInfidelity(
        targetInfidelity,
        numQubits);
  }
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: target infidelity must be in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const std::vector<double> eigenvalues =
      CalculateGeneratorEigenvalues(numQubits);
  const auto [minimumIt, maximumIt] =
      std::minmax_element(
          eigenvalues.begin(),
          eigenvalues.end());
  const double spectralDiameter =
      *maximumIt - *minimumIt;
  constexpr double branchTolerance = 1e-12;
  if (!std::isfinite(spectralDiameter) ||
      spectralDiameter <= 0.0) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: generator spectral diameter must be finite and positive.");
  }
  if (M_PI * spectralDiameter / 2.0 >
      M_PI + branchTolerance) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: generator leaves the monotone unit-circle branch before the maximum strength.");
  }

  const double maximumInfidelity =
      CalculateWrstInfidelityAtStrength(
          M_PI,
          numQubits);
  const double allowedError =
      std::max(
          1e-10,
          targetInfidelity * 1e-3);
  if (targetInfidelity >
      maximumInfidelity + allowedError) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: requested WRST metric " +
        std::to_string(targetInfidelity) +
        " exceeds maximum achieved metric " +
        std::to_string(maximumInfidelity) +
        " at maximum physical strength " +
        std::to_string(M_PI) +
        " for " + GetChannelIdentifier() +
        " on " + std::to_string(numQubits) +
        " qubits.");
  }

  const double channelStrength =
      4.0 *
      std::asin(
          std::sqrt(
              std::clamp(
                  targetInfidelity,
                  0.0,
                  maximumInfidelity))) /
      spectralDiameter;
  const double achievedInfidelity =
      CalculateWrstInfidelityAtStrength(
          channelStrength,
          numQubits);
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > M_PI ||
      std::abs(
          achievedInfidelity -
          targetInfidelity) > allowedError) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetInfidelity: exact WRST inversion failed final validation.");
  }

  cachedChannelStrengths[numQubits]
      [QuantizeDouble(targetInfidelity)] =
      channelStrength;
  return channelStrength;
}

double Unitary::ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    return ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(
        targetInfidelity,
        numQubits);
  }
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "Unitary::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity must be in [0, 1].");
  }
  if (targetInfidelity == 0.0) {
    return 0.0;
  }

  const double maximumInfidelity =
      CalculateAverageInfidelityAtStrength(
          M_PI,
          numQubits);
  const double allowedError =
      std::max(
          1e-10,
          targetInfidelity * 1e-3);
  if (targetInfidelity >
      maximumInfidelity + allowedError) {
    throw std::runtime_error(
        "Unitary::ComputeChannelStrengthAtTargetAverageInfidelity: requested AVG metric " +
        std::to_string(targetInfidelity) +
        " exceeds maximum achieved metric " +
        std::to_string(maximumInfidelity) +
        " at maximum physical strength " +
        std::to_string(M_PI) +
        " for " + GetChannelIdentifier() +
        " on " + std::to_string(numQubits) +
        " qubits.");
  }

  double channelStrength = 0.0;
  if (numQubits == 1) {
    channelStrength =
        2.0 *
        std::asin(
            std::sqrt(
                std::clamp(
                    1.5 * targetInfidelity,
                    0.0,
                    1.0)));
  } else {
    std::vector<double> eigenvalues =
        CalculateGeneratorEigenvalues(numQubits);
    std::sort(
        eigenvalues.begin(),
        eigenvalues.end());

    std::vector<std::pair<double, std::size_t>>
        distinctEigenvalues;
    constexpr double eigenvalueTolerance = 1e-12;
    for (const double eigenvalue : eigenvalues) {
      if (distinctEigenvalues.empty() ||
          std::abs(
              eigenvalue -
              distinctEigenvalues.back().first) >
              eigenvalueTolerance) {
        distinctEigenvalues.push_back(
            {eigenvalue, 1});
      } else {
        ++distinctEigenvalues.back().second;
      }
    }

    const bool hasBalancedTwoLevelSpectrum =
        distinctEigenvalues.size() == 2 &&
        distinctEigenvalues[0].second == 2 &&
        distinctEigenvalues[1].second == 2;
    if (hasBalancedTwoLevelSpectrum) {
      const double spectralDiameter =
          distinctEigenvalues[1].first -
          distinctEigenvalues[0].first;
      channelStrength =
          4.0 *
          std::asin(
              std::sqrt(
                  std::clamp(
                      1.25 * targetInfidelity,
                      0.0,
                      1.0))) /
          spectralDiameter;
    } else {
      channelStrength = SolveMonotoneChannelMetric(
          targetInfidelity,
          M_PI,
          allowedError,
          [&](double trialStrength)
              -> std::optional<double> {
            return CalculateAverageInfidelityAtStrength(
                trialStrength,
                numQubits);
          },
          "Unitary::ComputeChannelStrengthAtTargetAverageInfidelity for " +
              GetChannelIdentifier() + " on " +
              std::to_string(numQubits) +
              " qubits using ChannelInfidelity(AVG)");
    }
  }

  const double achievedInfidelity =
      CalculateAverageInfidelityAtStrength(
          channelStrength,
          numQubits);
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > M_PI ||
      std::abs(
          achievedInfidelity -
          targetInfidelity) > allowedError) {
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
    return ChannelBase::ResolveChannelInfidelity(
        noiseParameter,
        numQubits,
        physicalMetric);
  }
  if (physicalMetric == "ChannelInfidelity" ||
      physicalMetric == "ChannelInfidelity(WRST)") {
    const double channelStrength =
        ComputeChannelStrengthAtTargetInfidelity(
            noiseParameter,
            numQubits);
    cachedChannelStrengths[numQubits]
        [QuantizeDouble(noiseParameter)] =
        channelStrength;
    return noiseParameter;
  }
  if (physicalMetric != "ChannelInfidelity(AVG)") {
    throw std::invalid_argument(
        "Unitary::ResolveChannelInfidelity: unsupported physicalMetric: " +
        physicalMetric);
  }

  const std::int64_t noiseParameterLane =
      QuantizeDouble(noiseParameter);
  const auto cachedMetricIt =
      cachedResolvedChannelInfidelities.find(
          physicalMetric);
  if (cachedMetricIt !=
      cachedResolvedChannelInfidelities.end()) {
    const auto cachedQubitIt =
        cachedMetricIt->second.find(numQubits);
    if (cachedQubitIt !=
        cachedMetricIt->second.end()) {
      const auto cachedInfidelityIt =
          cachedQubitIt->second.find(
              noiseParameterLane);
      if (cachedInfidelityIt !=
          cachedQubitIt->second.end()) {
        return cachedInfidelityIt->second;
      }
    }
  }

  const std::filesystem::path cacheFilePath =
      GetChannelDir() /
      GetChannelIdentifier(true) /
      "PhysicalMetrics" /
      FilesystemPathSanitizer(physicalMetric) /
      "resolved_worst_channel_infidelity.bin";
  if (!cachedResolvedChannelInfidelities.contains(
          physicalMetric)) {
    cachedResolvedChannelInfidelities[physicalMetric] = {};
    if (std::filesystem::exists(cacheFilePath)) {
      LoadResolvedChannelInfidelityCacheFromFile(
          cacheFilePath,
          physicalMetric);
    }
  }

  auto& resolvedByQubit =
      cachedResolvedChannelInfidelities
          [physicalMetric][numQubits];
  if (resolvedByQubit.contains(noiseParameterLane)) {
    return resolvedByQubit.at(noiseParameterLane);
  }

  const double channelStrength =
      ComputeChannelStrengthAtTargetAverageInfidelity(
          noiseParameter,
          numQubits);
  const double resolvedWrstInfidelity =
      CalculateWrstInfidelityAtStrength(
          channelStrength,
          numQubits);
  resolvedByQubit[noiseParameterLane] =
      resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits]
      [QuantizeDouble(resolvedWrstInfidelity)] =
      channelStrength;
  SaveResolvedChannelInfidelityCacheEntryToFile(
      cacheFilePath,
      numQubits,
      noiseParameter,
      resolvedWrstInfidelity);

  return resolvedWrstInfidelity;
}

void Unitary::ParseRotation(
    const std::string& args) {
  const auto tokens = SplitStringEveryDelimiter(args, '|');
  const std::string rotation = tokens[0];
  rotationSeedArgs = rotation;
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
  const std::string seedIdentifier =
      ConstructParameterizedIdentifier("Unitary", rotationSeedArgs);
  const std::string seedPathIdentifier =
      ConstructParameterizedIdentifier("Unitary", rotationSeedArgs, "()", true);
  std::filesystem::path rotationFile = GetChannelDir() / seedPathIdentifier / "RandomRotationAngles.txt";
  std::filesystem::create_directories(rotationFile.parent_path());

  if (ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false)) ||
      ShouldInvalidateDataCache("Channel", seedIdentifier)) {
    ClearCachePath(rotationFile);
  }

  if (std::filesystem::exists(rotationFile)) {
    // Load saved angles
    std::ifstream file(rotationFile);
    if (!(file >> theta >> phi)) {
      throw std::runtime_error("Error reading rotation angles from file.");
    }
  } else {
    // Generate and save new random angles
    ClearCachePath(
        GetChannelDir() /
        GetChannelIdentifier(true) /
        "StableDistributionRegions" /
        "1q.bin");
    ClearCachePath(
        GetChannelDir() /
        GetChannelIdentifier(true) /
        "StableDistributionRegions" /
        "2q.bin");
    GenerateRandomRotation();
    std::ofstream file(rotationFile);
    if (!file) {
      throw std::runtime_error("Error writing rotation angles to file.");
    }
    file << std::setprecision(std::numeric_limits<double>::max_digits10) << theta << " " << phi;
    file.close();
    if (!file) {
      throw std::runtime_error("Error writing rotation angles to file.");
    }
    SaveStableChannelDistributionRegionsToFile(
        1,
        cachedStableChannelDistributionRegions.at(1));
    SaveStableChannelDistributionRegionsToFile(
        2,
        cachedStableChannelDistributionRegions.at(2));
  }
}

void Unitary::GenerateRandomRotation() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::normal_distribution<double> dist(0.0, 1.0);

  const std::size_t resolution = 9;
  const double upperBound = 1e-1;
  const double lowerBound = 1e-9;
  const double minimumStableInfidelity = 1e-8;
  std::vector<double> infidelities = GenerateRange(lowerBound, upperBound, resolution, true);
  std::sort(infidelities.begin(), infidelities.end());

  if (Verbose()) {
    std::cout << "Unitary Channel Generation: \n";
  }

  constexpr std::size_t maxAttempts = 200;
  std::string lastValidationFailure =
      "candidate failed validation without an exception";
  cachedStableChannelDistributionRegions.erase(1);
  cachedStableChannelDistributionRegions.erase(2);
  for (std::size_t attempt = 0; attempt < maxAttempts; ++attempt) {
    try {
      theta = M_PI * dist(gen);
      phi = 2 * M_PI * dist(gen);

      const double xComponent =
          std::sin(theta) * std::cos(phi);
      const double yComponent =
          std::sin(theta) * std::sin(phi);
      const double zComponent =
          std::cos(theta);
      const Eigen::MatrixXcd sigma =
          xComponent * X +
          yComponent * Y +
          zComponent * Z;
      const Eigen::MatrixXcd twoQubitGenerator =
          twoQubitAIWeight *
              Eigen::kroneckerProduct(sigma, I).eval() +
          twoQubitIAWeight *
              Eigen::kroneckerProduct(I, sigma).eval() +
          twoQubitAAWeight *
              Eigen::kroneckerProduct(sigma, sigma).eval();
      constexpr double hermitianTolerance = 1e-12;
      if (!sigma.allFinite() ||
          !twoQubitGenerator.allFinite() ||
          !sigma.isApprox(
              sigma.adjoint(),
              hermitianTolerance) ||
          !twoQubitGenerator.isApprox(
              twoQubitGenerator.adjoint(),
              hermitianTolerance)) {
        lastValidationFailure =
            "candidate generator is nonfinite or non-Hermitian";
        continue;
      }

      bool valid = true;
      for (const std::size_t numQubits :
           {std::size_t{1}, std::size_t{2}}) {
        const std::vector<double> eigenvalues =
            CalculateGeneratorEigenvalues(numQubits);
        const auto [minimumIt, maximumIt] =
            std::minmax_element(
                eigenvalues.begin(),
                eigenvalues.end());
        const double spectralDiameter =
            *maximumIt - *minimumIt;
        if (!std::isfinite(spectralDiameter) ||
            spectralDiameter <= 0.0 ||
            M_PI * spectralDiameter / 2.0 >
                M_PI + 1e-12) {
          valid = false;
          lastValidationFailure =
              "candidate generator has an invalid spectral diameter or monotone arc";
          break;
        }
      }
      if (!valid) {
        continue;
      }

      const auto oneQubitStableRegions =
          ConstructStableChannelDistributionRegions(1);
      const auto twoQubitStableRegions =
          ConstructStableChannelDistributionRegions(2);

      std::vector<std::unordered_map<std::string, double>> nonidentitySamplingDists;
      for (const std::size_t numQubits :
           {std::size_t{1}, std::size_t{2}}) {
        const auto& stableRegions =
            numQubits == 1
                ? oneQubitStableRegions
                : twoQubitStableRegions;
        for (const auto& infidelity : infidelities) {
          if (infidelity < minimumStableInfidelity) {
            continue;
          }

          auto [krausOperators, channelStrength] =
              ComputeKrausOperators(
                  infidelity,
                  numQubits);
          (void)(channelStrength);
          auto channelPTM =
              ComputePauliTransferMatrix(krausOperators);
          const std::int64_t infidelityLane =
              QuantizeDouble(infidelity);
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
              CalculateRestrictedChannelDistribution(
                  channelPTM,
                  infidelity,
                  regionIt->referenceDistribution);
          auto samplingDist =
              CalculateSamplingDistribution(distribution);
          double negativity = 0;
          double maxWeight = 0;
          double exactSum = 0.0;
          double identityWeight = 0.0;
          if (distribution.contains("I")) {
            identityWeight = distribution.at("I");
          }
          for (const auto& [stabilizerOpName, qprob] : distribution) {
            if (qprob < 0.0) {
              negativity += std::abs(qprob);
            }
            exactSum += qprob;
            maxWeight =
                std::max(
                    maxWeight,
                    std::abs(qprob) /
                        samplingDist.at(stabilizerOpName));
          }
          double absoluteNonIdentityWeightSum =
              1 + 2 * negativity - identityWeight;

          double proxyNegativity =
              negativity / (1 - identityWeight);

          std::unordered_map<std::string, double>
              nonidentitySamplingDist;
          for (const auto& [stabilizerOpName, qprob] : distribution) {
            if (stabilizerOpName != "I") {
              nonidentitySamplingDist[stabilizerOpName] =
                  std::abs(qprob) /
                  absoluteNonIdentityWeightSum;
            }
          }
          nonidentitySamplingDists.push_back(
              nonidentitySamplingDist);

          (void)(proxyNegativity);
          if (std::abs(1.0 - exactSum) > infidelity / 100 ||
              negativity < infidelity / 100) {
            valid = false;
          }
          if (Verbose()) {
            std::cout << std::scientific
                      << "\tQubits: " << numQubits
                      << " | Infidelity: " << infidelity
                      << " | Negativity: " << negativity
                      << " | Exact Dist. Precision: " << std::abs(1.0 - exactSum)
                      << std::fixed << "\n";
          }
          if (!valid) {
            lastValidationFailure =
                "candidate failed Kraus, reconstruction, or negativity validation";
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

      cachedStableChannelDistributionRegions[1] =
          oneQubitStableRegions;
      cachedStableChannelDistributionRegions[2] =
          twoQubitStableRegions;
      if (Verbose()) {
        std::cout << "\n";
      }
      return;
    } catch (const std::exception& e) {
      lastValidationFailure = e.what();
      if (Verbose()) {
        std::cerr << "Exception caught: " << e.what() << ". Retrying...\n";
      }
    } catch (...) {
      lastValidationFailure =
          "unknown exception";
      if (Verbose()) {
        std::cerr << "Unknown exception caught. Retrying...\n";
      }
    }
  }

  throw std::runtime_error(
      "Unitary::GenerateRandomRotation: failed to generate a valid random rotation after " +
      std::to_string(maxAttempts) +
      " attempts; last validation failure: " +
      lastValidationFailure + ".");
}

std::vector<Eigen::MatrixXcd> Unitary::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  double a = std::sin(theta) * std::cos(phi);
  double b = std::sin(theta) * std::sin(phi);
  double c = std::cos(theta);
  Eigen::MatrixXcd Sigma = a * X + b * Y + c * Z;
  Eigen::MatrixXcd rotationOp = (-std::complex<double>(0, channelStrength) * Sigma / 2.0).exp();
  
  if (numQubits == 1) {
    return {rotationOp};
  }
  if (numQubits == 2) {
    const Eigen::MatrixXcd generator =
        twoQubitAIWeight * Eigen::kroneckerProduct(Sigma, I).eval() +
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
