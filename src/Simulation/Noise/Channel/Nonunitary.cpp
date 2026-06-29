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
    const std::tuple<double, double, int>& noiseRange)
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
    std::size_t parsed = 0;
    int numKrausOperators = std::stoi(tokens[0], &parsed);
    if (parsed != tokens[0].size()) {
      throw std::invalid_argument("invalid count");
    }
    parsed = 0;
    int identifier = std::stoi(tokens[1], &parsed);
    if (parsed != tokens[1].size()) {
      throw std::invalid_argument("invalid identifier");
    }
    if (numKrausOperators <= 1) {
      throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: Number of Kraus operators must be greater than 1.");
    }
    if (identifier < 0) {
      throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: Index must be positive.");
    }

    if (tokens.size() == 2) {
      return std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
    }

    int alpha[3] = {0, 0, 0};
    int total = 0;
    int gcd = 0;
    for (int i = 0; i < 3; ++i) {
      const std::string& token = tokens[static_cast<size_t>(i + 2)];
      parsed = 0;
      alpha[i] = std::stoi(token, &parsed);
      if (parsed != token.size() ||
          alpha[i] < 0) {
        throw std::invalid_argument("invalid alpha");
      }
      total += alpha[i];
      gcd = std::gcd(gcd, alpha[i]);
    }
    if (total <= 0.0) {
      throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: alpha values cannot all be zero.");
    }
    if (gcd > 1) {
      for (int& value : alpha) {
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

  numKrausOperators = std::stoi(tokens[0]);
  identifier = std::stoi(tokens[1]);
  alpha1 = 1.0;
  alpha2 = 1.0;
  alpha3 = 1.0;
  twoQubitSeedKey = "1_1_1";
  if (tokens.size() == 5) {
    const int alphaRatio1 = std::stoi(tokens[2]);
    const int alphaRatio2 = std::stoi(tokens[3]);
    const int alphaRatio3 = std::stoi(tokens[4]);
    const double mean = (alphaRatio1 + alphaRatio2 + alphaRatio3) / 3.0;
    alpha1 = alphaRatio1 / mean;
    alpha2 = alphaRatio2 / mean;
    alpha3 = alphaRatio3 / mean;
    twoQubitSeedKey = tokens[2] + "_" + tokens[3] + "_" + tokens[4];
  }

  if (numKrausOperators <= 1) {
    throw std::invalid_argument("Nonunitary::ParseArgs: Number of Kraus operators must be greater than 1.");
  }
  if (identifier < 0) {
    throw std::invalid_argument("Nonunitary::ParseArgs: Index must be positive.");
  }
}

void Nonunitary::SetKrausOperatorSeed() {
  const std::string baseArgs = std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
  const std::filesystem::path seedDir =
      GetChannelDir() / ConstructParameterizedIdentifier("Nonunitary", baseArgs, "()", true);
  const std::filesystem::path filePath = seedDir / "KrausSeed.bin";
  const std::filesystem::path correlatedSeedDir = seedDir / "TwoQubitSeeds";
  const std::filesystem::path correlatedFilePath =
      correlatedSeedDir / ("TwoQubitKrausSeed_" + twoQubitSeedKey + ".bin");
  std::filesystem::create_directories(seedDir);
  std::filesystem::create_directories(correlatedSeedDir);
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
  int resolution = 9;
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
      for (int i = 0; i < numKrausOperators - 1; ++i) {
        Eigen::MatrixXcd randomMatrix(2, 2);
        randomMatrix.setZero();
        for (int row = 0; row < 2; ++row) {
          for (int col = 0; col < 2; ++col) {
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
        for (int i = 0; i < choiMatrix.rows(); ++i) {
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
            for (int i = 0; i < choiMatrix.rows(); ++i) {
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

  int resolution = 9;
  double upperBound = 1e-1;
  double lowerBound = 1e-9;
  std::vector<double> infidelities = GenerateRange(lowerBound, upperBound, resolution, true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());

  bool valid = false;
  while (!valid) {
    try {
      correlatedKrausSeed.clear();
      for (int i = 0; i < numKrausOperators - 1; ++i) {
        Eigen::MatrixXcd correlatedMatrix(4, 4);
        correlatedMatrix.setZero();
        for (int row = 0; row < 4; ++row) {
          for (int col = 0; col < 4; ++col) {
            std::complex<double> value(dist(gen), dist(gen));
            correlatedMatrix(row, col) = value;
          }
        }
        correlatedKrausSeed.push_back(correlatedMatrix);
      }

      valid = true;
      for (const auto& infidelity : infidelities) {
        const int activeFamilies =
            (alpha1 > 0.0 ? 1 : 0) +
            (alpha2 > 0.0 ? 1 : 0) +
            (alpha3 > 0.0 ? 1 : 0);
        const size_t expectedKrausCount =
            static_cast<size_t>(activeFamilies * (numKrausOperators - 1) + 1);

        const double channelStrengthTwoQubit = ComputeChannelStrengthAtTargetInfidelity(infidelity, 2);
        const std::vector<Eigen::MatrixXcd> krausTwoQubit = GenerateKrausOperators(channelStrengthTwoQubit, 2);
        if (channelStrengthTwoQubit <= 0.0 ||
            krausTwoQubit.size() != expectedKrausCount) {
          valid = false;
          break;
        }

        const int krausDim = static_cast<int>(krausTwoQubit[0].rows());
        Eigen::MatrixXcd sumKrausConjugateProducts = Eigen::MatrixXcd::Zero(krausDim, krausDim);
        for (const auto& K : krausTwoQubit) {
          sumKrausConjugateProducts += K.adjoint() * K;
        }
        if (!sumKrausConjugateProducts.isApprox(Eigen::MatrixXcd::Identity(krausDim, krausDim), 1e-7)) {
          valid = false;
          break;
        }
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
    int numQubits) const {
  std::vector<Eigen::MatrixXcd> krausOperators;

  if (numQubits == 2) {
    if (correlatedKrausSeed.empty()) {
      const std::string baseArgs = std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
      const std::filesystem::path seedDir =
          GetChannelDir() / ConstructParameterizedIdentifier("Nonunitary", baseArgs, "()", true);
      const std::filesystem::path correlatedSeedDir = seedDir / "TwoQubitSeeds";
      const std::filesystem::path correlatedFilePath =
          correlatedSeedDir / ("TwoQubitKrausSeed_" + twoQubitSeedKey + ".bin");
      std::filesystem::create_directories(correlatedSeedDir);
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
    for (size_t i = 0; i < krausSeed.size(); ++i) {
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
    for (int i = 0; i < matrix.rows(); ++i) {
      for (int j = 0; j < matrix.cols(); ++j) {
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
    for (int i = 0; i < matrix.rows(); ++i) {
      for (int j = 0; j < matrix.cols(); ++j) {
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

  for (int i = 0; i < numKrausOperators - 1; ++i) {
    // Read single-qubit (2x2) matrices from file
    Eigen::MatrixXcd matrix(2, 2);
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 2; ++col) {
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

  for (int i = 0; i < numKrausOperators - 1; ++i) {
    Eigen::MatrixXcd matrix(4, 4);
    for (int row = 0; row < 4; ++row) {
      for (int col = 0; col < 4; ++col) {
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
