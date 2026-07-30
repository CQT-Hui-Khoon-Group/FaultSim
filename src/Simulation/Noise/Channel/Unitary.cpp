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
        "StableDistributions" /
        "1q.bin");
    ClearCachePath(
        GetChannelDir() /
        GetChannelIdentifier(true) /
        "StableDistributions" /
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
    SaveStableChannelDistributionToFile(
        1,
        cachedStableChannelDistributions.at(1));
    SaveStableChannelDistributionToFile(
        2,
        cachedStableChannelDistributions.at(2));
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
  cachedStableChannelDistributions.erase(1);
  cachedStableChannelDistributions.erase(2);
  for (std::size_t attempt = 0; attempt < maxAttempts; ++attempt) {
    try {
      theta = M_PI * dist(gen);
      phi = 2 * M_PI * dist(gen);

      bool valid = true;
      for (const auto& infidelity : infidelities) {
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
      }
      if (!valid) {
        lastValidationFailure =
            "candidate failed two-qubit physical-channel validation";
        continue;
      }

      const auto oneQubitStableDistribution =
          ConstructStableChannelDistribution(1);
      const auto twoQubitStableDistribution =
          ConstructStableChannelDistribution(2);

      std::vector<std::unordered_map<std::string, double>> nonidentitySamplingDists;
      for (const auto& infidelity : infidelities) {
        if (infidelity < minimumStableInfidelity) {
          continue;
        }

        auto [krausOperators, channelStrength] = ComputeKrausOperators(infidelity, 1);
        (void)(channelStrength);
        auto channelPTM = ComputePauliTransferMatrix(krausOperators);
        auto distribution = CalculateRestrictedChannelDistribution(channelPTM, infidelity, oneQubitStableDistribution);
        auto samplingDist = CalculateSamplingDistribution(distribution);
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
          maxWeight = std::max(maxWeight, std::abs(qprob) / samplingDist.at(stabilizerOpName));
        }
        double absoluteNonIdentityWeightSum = 1 + 2 * negativity - identityWeight;

        double proxyNegativity = negativity / (1 - identityWeight);

        std::unordered_map<std::string, double> nonidentitySamplingDist;
        for (const auto& [stabilizerOpName, qprob] : distribution) {
          if (stabilizerOpName != "I") {
            nonidentitySamplingDist[stabilizerOpName] = std::abs(qprob) / absoluteNonIdentityWeightSum;
          }
        }
        nonidentitySamplingDists.push_back(nonidentitySamplingDist);

        (void)(proxyNegativity);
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
          lastValidationFailure =
              "candidate failed Kraus, reconstruction, or negativity validation";
          break;
        }
      }
      if (!valid) {
        continue;
      }

      cachedStableChannelDistributions[1] =
          oneQubitStableDistribution;
      cachedStableChannelDistributions[2] =
          twoQubitStableDistribution;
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
