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

std::unordered_map<std::string, double> NonunitaryWithFixedRatios::GetExactDistribution(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  if (cachedExactDist[numQubits].contains(infidelityLane)) {
    try {
      return LoadExactDistributionFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      cachedExactDist[numQubits].erase(infidelityLane);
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

  SaveExactDistributionToFile(channelInfidelity, numQubits, distribution);
  cachedExactDist[numQubits].insert(infidelityLane);

  return distribution;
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

  // Define the range of channel strengths gamma to test.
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

        double actualChannelInfidelity = CalculateChannelInfidelity(channelPTM);
        if (std::abs(actualChannelInfidelity - infidelity)/infidelity > 1e-2) {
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

      const double achievedInfidelity = CalculateChannelInfidelity(krausTwoQubit);
      const double allowedError = std::max(1e-10, infidelity * 1e-3);
      if (std::abs(achievedInfidelity - infidelity) > allowedError) {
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
