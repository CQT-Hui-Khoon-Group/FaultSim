////////////////////////////////////////////////////////////
/// @file Nonunitary.cpp
/// @brief Implementation of the Nonunitary class for customizable non-unitary noise model.
///
/// This file contains the implementation of the Nonunitary class methods,
/// which implements a customizable non-unitary noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Nonunitary.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>

Nonunitary::Nonunitary(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(ConstructParameterizedIdentifier("Nonunitary", NormalizeArgumentFormat(channelArgs)), noiseRange) {
  ParseArgs(NormalizeArgumentFormat(channelArgs));
  SetKrausOperatorSeed();
}

std::string Nonunitary::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const std::string normalizedArgs = RemoveWhitespace(encodingArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: Invalid format. Expected 'a|b' or 'a|b|alpha1|alpha2|alpha3'.");
  }

  try {
    const std::size_t numKrausOperators = ParseSize(
        tokens[0],
        "Nonunitary::NormalizeArgumentFormat Kraus operator count");
    const std::size_t identifier = ParseSize(
        tokens[1],
        "Nonunitary::NormalizeArgumentFormat identifier");
    if (numKrausOperators <= 1) {
      throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: Number of Kraus operators must be greater than 1.");
    }
    if (tokens.size() == 2) {
      return std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
    }

    std::size_t alpha[3] = {0, 0, 0};
    std::size_t total = 0;
    std::size_t gcd = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string& token = tokens[i + 2];
      alpha[i] = ParseSize(
          token,
          "Nonunitary::NormalizeArgumentFormat alpha weight");
      total += alpha[i];
      gcd = std::gcd(gcd, alpha[i]);
    }
    if (total == 0) {
      throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: alpha values cannot all be zero.");
    }
    if (gcd > 1) {
      for (std::size_t& value : alpha) {
        value /= gcd;
      }
    }
    if (alpha[0] == 1 && alpha[1] == 1 && alpha[2] == 1) {
      return std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
    }

    return std::to_string(numKrausOperators) + "|" + std::to_string(identifier) + "|" +
        std::to_string(alpha[0]) + "|" + std::to_string(alpha[1]) + "|" + std::to_string(alpha[2]);
  } catch (const std::exception& e) {
    throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: Invalid argument format: " + encodingArgs);
  }
}

void Nonunitary::ParseArgs(
    const std::string& args) {
  const auto tokens = SplitStringEveryDelimiter(args, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument("Invalid format for Nonunitary channel args. Expected 'a|b'.");
  }

  numKrausOperators = ParseSize(tokens[0], "Nonunitary::ParseArgs Kraus operator count");
  identifier = ParseSize(tokens[1], "Nonunitary::ParseArgs identifier");
  alpha1 = 1.0;
  alpha2 = 1.0;
  alpha3 = 1.0;
  twoQubitSeedKey = "1_1_1";
  if (tokens.size() == 5) {
    const std::size_t alphaRatio1 = ParseSize(tokens[2], "Nonunitary::ParseArgs alpha 1 weight");
    const std::size_t alphaRatio2 = ParseSize(tokens[3], "Nonunitary::ParseArgs alpha 2 weight");
    const std::size_t alphaRatio3 = ParseSize(tokens[4], "Nonunitary::ParseArgs alpha 3 weight");
    const double mean = (alphaRatio1 + alphaRatio2 + alphaRatio3) / 3.0;
    alpha1 = alphaRatio1 / mean;
    alpha2 = alphaRatio2 / mean;
    alpha3 = alphaRatio3 / mean;
    twoQubitSeedKey = tokens[2] + "_" + tokens[3] + "_" + tokens[4];
  }

  if (numKrausOperators <= 1) {
    throw std::invalid_argument("Nonunitary::ParseArgs: Number of Kraus operators must be greater than 1.");
  }
}

void Nonunitary::SetKrausOperatorSeed() {
  const std::string baseArgs = std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
  const std::string seedIdentifier =
      ConstructParameterizedIdentifier("Nonunitary", baseArgs);
  const std::filesystem::path seedDir =
      GetChannelDir() / ConstructParameterizedIdentifier("Nonunitary", baseArgs, "()", true);
  const std::filesystem::path filePath = seedDir / "KrausSeed.bin";
  const std::filesystem::path correlatedSeedDir = seedDir / "TwoQubitSeeds";
  const std::filesystem::path correlatedFilePath =
      correlatedSeedDir / ("TwoQubitKrausSeed_" + twoQubitSeedKey + ".bin");
  std::filesystem::create_directories(seedDir);
  std::filesystem::create_directories(correlatedSeedDir);
  if (ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false)) ||
      ShouldInvalidateDataCache("Channel", seedIdentifier)) {
    ClearCachePath(filePath);
    ClearCachePath(correlatedFilePath);
  }
  if (std::filesystem::exists(filePath)) {
    LoadKrausOperatorSeedFromFile(filePath);
  } else {
    GenerateRandomKrausSeed();
    SaveKrausOperatorSeedToFile(filePath);
  }
  if (std::filesystem::exists(correlatedFilePath)) {
    LoadCorrelatedKrausOperatorSeedFromFile(correlatedFilePath);
  }
}

void Nonunitary::GenerateRandomKrausSeed() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::normal_distribution<double> dist(0.0, 0.25);

  // Define the range of infidelities to check
  std::size_t resolution = 9;
  double upperBound = 1e-1;
  double lowerBound = 1e-9;
  const double REFERENCE_INFIDELITY = 1e-3;
  std::vector<double> infidelities = GenerateRange(lowerBound, upperBound, resolution, true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());

  if (Verbose()) {
    std::cout << "Nonunitary Channel Generation [" << numKrausOperators << "]: \n";
  }

  const auto& stabilizerChannelPTMs = GetStabilizerChannelPTMs(1);

  bool valid = false;
  while (!valid) {
    try {
      krausSeed.clear();
      for (std::size_t i = 0; i < numKrausOperators - 1; ++i) {
        Eigen::MatrixXcd randomMatrix(2, 2);
        randomMatrix.setZero();
        for (Eigen::Index row = 0; row < 2; ++row) {
          for (Eigen::Index col = 0; col < 2; ++col) {
            std::complex<double> value(dist(gen), dist(gen));
            randomMatrix(row, col) = value;
          }
        }
        krausSeed.push_back(randomMatrix);
      }

      auto [baseKrausOperators, channelStrength] = ComputeKrausOperators(REFERENCE_INFIDELITY, 1);
      auto baseChannelPTM = ComputePauliTransferMatrix(baseKrausOperators);
      auto baseDistribution = CalculateChannelDistribution(baseChannelPTM, REFERENCE_INFIDELITY);

      valid = true;
      for (const auto& infidelity : infidelities) {
        auto [krausOperators, channelStrength] = ComputeKrausOperators(infidelity, 1);
        Eigen::MatrixXcd choiMatrix = ConstructChoiFromKraus(krausOperators);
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
          if (Verbose()) {
            std::cout << "\t\tEigen Values: ";
            for (Eigen::Index i = 0; i < choiMatrix.rows(); ++i) {
              std::cout << eigenValues(i) << " ";
            }
            std::cout << "\n";
          }
          break;
        }

        // Ensure the channel is not too far from stabilizer regime
        auto channelPTM = ComputePauliTransferMatrix(krausOperators);
        auto distribution = CalculateRestrictedChannelDistribution(channelPTM, infidelity, baseDistribution);
        auto samplingDist = CalculateSamplingDistribution(distribution);
        double negativity = 0;
        double maxWeight = 0;
        double exactSum = 0.0;
        Eigen::MatrixXd constructedChannelPTM = Eigen::MatrixXd::Zero(4, 4);
        for (const auto& [stabilizerOpName, qprob] : distribution) {
          if (qprob < 0) {
            negativity += std::abs(qprob);
          }
          constructedChannelPTM += qprob * stabilizerChannelPTMs.at(stabilizerOpName);
          exactSum += qprob;
          maxWeight = std::max(maxWeight, std::abs(qprob) / samplingDist.at(stabilizerOpName));
        }
        if (!channelPTM.isApprox(constructedChannelPTM, 1e-12)) {
          valid = false;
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
      valid = false;  // Ensures the loop retries
    } catch (...) {
      if (Verbose()) {
        std::cerr << "Unknown exception caught. Retrying...\n";
      }
      valid = false;  // Ensures the loop retries
    }
  }
  if (Verbose()) {
    std::cout << "\n";
  }
}

void Nonunitary::GenerateRandomCorrelatedKrausSeed() const {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::normal_distribution<double> dist(0.0, 0.25);

  std::size_t resolution = 9;
  double upperBound = 1e-1;
  double lowerBound = 1e-9;
  const double REFERENCE_INFIDELITY = 1e-3;
  std::vector<double> infidelities = GenerateRange(lowerBound, upperBound, resolution, true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());
  const std::int64_t referenceLane = QuantizeDouble(REFERENCE_INFIDELITY);
  std::size_t referenceIndex = 0;
  while (referenceIndex < infidelities.size() &&
         QuantizeDouble(infidelities[referenceIndex]) != referenceLane) {
    ++referenceIndex;
  }
  if (referenceIndex == infidelities.size()) {
    throw std::runtime_error(
        "Nonunitary::GenerateRandomCorrelatedKrausSeed: reference infidelity is missing from the validation range.");
  }

  bool valid = false;
  while (!valid) {
    try {
      correlatedKrausSeed.clear();
      for (std::size_t i = 0; i < numKrausOperators - 1; ++i) {
        Eigen::MatrixXcd correlatedMatrix(4, 4);
        correlatedMatrix.setZero();
        for (Eigen::Index row = 0; row < 4; ++row) {
          for (Eigen::Index col = 0; col < 4; ++col) {
            std::complex<double> value(dist(gen), dist(gen));
            correlatedMatrix(row, col) = value;
          }
        }
        correlatedKrausSeed.push_back(correlatedMatrix);
      }

      valid = true;
      std::vector<Eigen::MatrixXd> twoQubitChannelPTMs;
      twoQubitChannelPTMs.reserve(infidelities.size());
      for (const auto& infidelity : infidelities) {
        const std::size_t activeFamilies =
            (alpha1 > 0.0 ? 1U : 0U) +
            (alpha2 > 0.0 ? 1U : 0U) +
            (alpha3 > 0.0 ? 1U : 0U);
        const std::size_t expectedKrausCount =
            activeFamilies * (numKrausOperators - 1) + 1;

        const double channelStrengthTwoQubit = ComputeChannelStrengthAtTargetInfidelity(infidelity, 2);
        const std::vector<Eigen::MatrixXcd> krausTwoQubit = GenerateKrausOperators(channelStrengthTwoQubit, 2);
        if (channelStrengthTwoQubit <= 0.0 ||
            krausTwoQubit.size() != expectedKrausCount) {
          valid = false;
          break;
        }

        const Eigen::Index krausDim = krausTwoQubit[0].rows();
        Eigen::MatrixXcd sumKrausConjugateProducts = Eigen::MatrixXcd::Zero(krausDim, krausDim);
        for (const auto& K : krausTwoQubit) {
          sumKrausConjugateProducts += K.adjoint() * K;
        }
        if (!sumKrausConjugateProducts.isApprox(Eigen::MatrixXcd::Identity(krausDim, krausDim), 1e-7)) {
          valid = false;
          break;
        }

        const double achievedInfidelity = CalculateChannelInfidelity(krausTwoQubit);
        const double allowedError = std::max(1e-10, infidelity * 1e-3);
        if (std::abs(achievedInfidelity - infidelity) > allowedError) {
          valid = false;
          break;
        }
        twoQubitChannelPTMs.push_back(
            ComputePauliTransferMatrix(krausTwoQubit));
      }

      if (!valid) {
        continue;
      }

      const auto twoQubitReferenceDistribution =
          CalculateChannelDistribution(
              twoQubitChannelPTMs[referenceIndex],
              REFERENCE_INFIDELITY);
      for (std::size_t infidelityIndex = 0;
           infidelityIndex < infidelities.size();
           ++infidelityIndex) {
        if (infidelityIndex == referenceIndex) {
          continue;
        }
        (void)CalculateRestrictedChannelDistribution(
            twoQubitChannelPTMs[infidelityIndex],
            infidelities[infidelityIndex],
            twoQubitReferenceDistribution);
      }
    } catch (const std::exception& e) {
      valid = false;
    } catch (...) {
      valid = false;
    }
  }
}

std::vector<Eigen::MatrixXcd> Nonunitary::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  std::vector<Eigen::MatrixXcd> krausOperators;

  if (numQubits == 2) {
    if (correlatedKrausSeed.empty()) {
      const std::string baseArgs = std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
      const std::string seedIdentifier =
          ConstructParameterizedIdentifier("Nonunitary", baseArgs);
      const std::filesystem::path seedDir =
          GetChannelDir() / ConstructParameterizedIdentifier("Nonunitary", baseArgs, "()", true);
      const std::filesystem::path correlatedSeedDir = seedDir / "TwoQubitSeeds";
      const std::filesystem::path correlatedFilePath =
          correlatedSeedDir / ("TwoQubitKrausSeed_" + twoQubitSeedKey + ".bin");
      std::filesystem::create_directories(correlatedSeedDir);
      if (ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false)) ||
          ShouldInvalidateDataCache("Channel", seedIdentifier)) {
        ClearCachePath(correlatedFilePath);
      }
      if (std::filesystem::exists(correlatedFilePath)) {
        LoadCorrelatedKrausOperatorSeedFromFile(correlatedFilePath);
      } else {
        GenerateRandomCorrelatedKrausSeed();
        SaveCorrelatedKrausOperatorSeedToFile(correlatedFilePath);
      }
    }

    const double g1 = alpha1 * channelStrength;
    const double g2 = alpha2 * channelStrength;
    const double lambda = alpha3 * channelStrength;
    for (std::size_t i = 0; i < krausSeed.size(); ++i) {
      if (g1 > 0.0) {
        krausOperators.push_back(std::sqrt(g1) * Eigen::kroneckerProduct(krausSeed[i], I).eval());
      }
      if (g2 > 0.0) {
        krausOperators.push_back(std::sqrt(g2) * Eigen::kroneckerProduct(I, krausSeed[i]).eval());
      }
      if (lambda > 0.0) {
        krausOperators.push_back(std::sqrt(lambda) * correlatedKrausSeed.at(i));
      }
    }

    Eigen::MatrixXcd correctionTerm = Eigen::MatrixXcd::Identity(4, 4);
    for (const auto& K : krausOperators) {
      correctionTerm -= K.adjoint() * K;
    }
    correctionTerm = 0.5 * (correctionTerm + correctionTerm.adjoint()).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigensolver(correctionTerm);
    if (eigensolver.info() != Eigen::Success || eigensolver.eigenvalues().minCoeff() < -1e-10) {
      throw std::runtime_error("Nonunitary::GenerateKrausOperators: two-qubit completion is not positive semidefinite.");
    }
    krausOperators.push_back(correctionTerm.sqrt());
    return krausOperators;
  }

  for (const auto& K : krausSeed) {
    krausOperators.push_back(std::sqrt(channelStrength) * K);
  }

  // Construct the last Kraus operator to ensure completeness
  Eigen::MatrixXcd correctionTerm = Eigen::MatrixXcd::Identity(2, 2);
  for (const auto& K : krausOperators) {
    correctionTerm -= K.adjoint() * K;
  }
  Eigen::MatrixXcd lastKrausOperator = correctionTerm.sqrt();
  krausOperators.push_back(lastKrausOperator);

  if (numQubits == 1) {
    return krausOperators;
  }
  return ExtendChannel(krausOperators, numQubits);
}

void Nonunitary::SaveKrausOperatorSeedToFile(
    const std::filesystem::path& filePath) const {
  std::ofstream file(filePath, std::ios::binary);
  for (const auto& matrix : krausSeed) {
    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
      for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
        double real = matrix(i, j).real();
        double imag = matrix(i, j).imag();
        file.write(reinterpret_cast<const char*>(&real), sizeof(double));
        file.write(reinterpret_cast<const char*>(&imag), sizeof(double));
      }
    }
  }
}

void Nonunitary::SaveCorrelatedKrausOperatorSeedToFile(
    const std::filesystem::path& filePath) const {
  std::ofstream file(filePath, std::ios::binary);
  for (const auto& matrix : correlatedKrausSeed) {
    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
      for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
        double real = matrix(i, j).real();
        double imag = matrix(i, j).imag();
        file.write(reinterpret_cast<const char*>(&real), sizeof(double));
        file.write(reinterpret_cast<const char*>(&imag), sizeof(double));
      }
    }
  }
}

void Nonunitary::LoadKrausOperatorSeedFromFile(
    const std::filesystem::path& filePath) {
  std::ifstream file(filePath, std::ios::binary);
  krausSeed.clear();

  for (std::size_t i = 0; i < numKrausOperators - 1; ++i) {
    // Read single-qubit (2x2) matrices from file
    Eigen::MatrixXcd matrix(2, 2);
    for (Eigen::Index row = 0; row < 2; ++row) {
      for (Eigen::Index col = 0; col < 2; ++col) {
        double real, imag;
        file.read(reinterpret_cast<char*>(&real), sizeof(double));
        file.read(reinterpret_cast<char*>(&imag), sizeof(double));
        matrix(row, col) = std::complex<double>(real, imag);
      }
    }
    krausSeed.push_back(matrix);
  }
}

void Nonunitary::LoadCorrelatedKrausOperatorSeedFromFile(
    const std::filesystem::path& filePath) const {
  std::ifstream file(filePath, std::ios::binary);
  correlatedKrausSeed.clear();

  for (std::size_t i = 0; i < numKrausOperators - 1; ++i) {
    Eigen::MatrixXcd matrix(4, 4);
    for (Eigen::Index row = 0; row < 4; ++row) {
      for (Eigen::Index col = 0; col < 4; ++col) {
        double real, imag;
        file.read(reinterpret_cast<char*>(&real), sizeof(double));
        file.read(reinterpret_cast<char*>(&imag), sizeof(double));
        matrix(row, col) = std::complex<double>(real, imag);
      }
    }
    correlatedKrausSeed.push_back(matrix);
  }
}

std::unique_ptr<ChannelBase> Nonunitary::Clone() const {
  return std::make_unique<Nonunitary>(*this);
}
