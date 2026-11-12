////////////////////////////////////////////////////////////
/// @file Nonunitary.cpp
/// @brief Implementation of the Nonunitary class for customizable non-unitary noise model.
///
/// This file contains the implementation of the Nonunitary class methods,
/// which implements a customizable non-unitary noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Nonunitary.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <numeric>

////////////////////////////////////////////////////////////
/// @brief Largest imaginary part of a Choi eigenvalue accepted as rounding during candidate validation.
////////////////////////////////////////////////////////////
static constexpr double CHOI_EIGENVALUE_IMAGINARY_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative precision with which a restricted decomposition must reconstruct a candidate's Pauli transfer
///        matrix (PTM).
////////////////////////////////////////////////////////////
static constexpr double RESTRICTED_RECONSTRUCTION_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative precision with which a correlated two-qubit candidate must satisfy completeness.
////////////////////////////////////////////////////////////
static constexpr double TWO_QUBIT_COMPLETENESS_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Most negative eigenvalue of the two-qubit completion operator accepted as rounding.
////////////////////////////////////////////////////////////
static constexpr double COMPLETION_EIGENVALUE_TOLERANCE = 1e-10;

Nonunitary::Nonunitary(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(ConstructParameterizedIdentifier("Nonunitary", NormalizeArgumentFormat(channelArgs)), noiseRange) {
  ParseArgs(NormalizeArgumentFormat(channelArgs));
  ClearRequestedFamilyCaches(GetBaseIdentifier());
  GenerateBaseKrausMatrices();
}

std::string Nonunitary::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const std::string normalizedArgs = RemoveWhitespace(encodingArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument(
        "Nonunitary::NormalizeArgumentFormat: Invalid format. Expected 'a|b' or 'a|b|alpha1|alpha2|alpha3'.");
  }

  try {
    const std::size_t numKrausOperators =
        ParseSize(tokens[0], "Nonunitary::NormalizeArgumentFormat Kraus operator count");
    const std::size_t identifier = ParseSize(tokens[1], "Nonunitary::NormalizeArgumentFormat identifier");
    if (numKrausOperators <= 1) {
      throw std::invalid_argument(
          "Nonunitary::NormalizeArgumentFormat: Number of Kraus operators must be greater than 1.");
    }
    if (tokens.size() == 2) {
      return std::to_string(numKrausOperators) + "|" + std::to_string(identifier);
    }

    std::size_t alpha[3] = {0, 0, 0};
    std::size_t total = 0;
    std::size_t gcd = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string& token = tokens[i + 2];
      alpha[i] = ParseSize(token, "Nonunitary::NormalizeArgumentFormat alpha weight");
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

    return std::to_string(numKrausOperators) + "|" + std::to_string(identifier) + "|" + std::to_string(alpha[0]) + "|" +
        std::to_string(alpha[1]) + "|" + std::to_string(alpha[2]);
  } catch (const std::exception& e) {
    throw std::invalid_argument("Nonunitary::NormalizeArgumentFormat: Invalid argument format: " + encodingArgs);
  }
}

void Nonunitary::ParseArgs(const std::string& args) {
  const auto tokens = SplitStringEveryDelimiter(args, '|');
  if (tokens.size() != 2 && tokens.size() != 5) {
    throw std::invalid_argument("Invalid format for Nonunitary channel args. Expected 'a|b'.");
  }

  numKrausOperators = ParseSize(tokens[0], "Nonunitary::ParseArgs Kraus operator count");
  identifier = ParseSize(tokens[1], "Nonunitary::ParseArgs identifier");
  alpha1 = 1.0;
  alpha2 = 1.0;
  alpha3 = 1.0;
  twoQubitWeightKey = "1_1_1";
  if (tokens.size() == 5) {
    const std::size_t alphaRatio1 = ParseSize(tokens[2], "Nonunitary::ParseArgs alpha 1 weight");
    const std::size_t alphaRatio2 = ParseSize(tokens[3], "Nonunitary::ParseArgs alpha 2 weight");
    const std::size_t alphaRatio3 = ParseSize(tokens[4], "Nonunitary::ParseArgs alpha 3 weight");
    const double mean = (alphaRatio1 + alphaRatio2 + alphaRatio3) / 3.0;
    alpha1 = alphaRatio1 / mean;
    alpha2 = alphaRatio2 / mean;
    alpha3 = alphaRatio3 / mean;
    twoQubitWeightKey = tokens[2] + "_" + tokens[3] + "_" + tokens[4];
  }

  if (numKrausOperators <= 1) {
    throw std::invalid_argument("Nonunitary::ParseArgs: Number of Kraus operators must be greater than 1.");
  }
}

std::string Nonunitary::GetBaseIdentifier() const {
  return ConstructParameterizedIdentifier(
      "Nonunitary", std::to_string(numKrausOperators) + "|" + std::to_string(identifier));
}

std::vector<Eigen::MatrixXcd> Nonunitary::DrawKrausMatrices(std::mt19937_64& engine, Eigen::Index dimension) const {
  std::vector<Eigen::MatrixXcd> matrices;
  matrices.reserve(numKrausOperators - 1);
  for (std::size_t matrixIndex = 0; matrixIndex + 1 < numKrausOperators; ++matrixIndex) {
    Eigen::MatrixXcd matrix(dimension, dimension);
    for (Eigen::Index row = 0; row < dimension; ++row) {
      for (Eigen::Index col = 0; col < dimension; ++col) {
        const double real = MATRIX_ENTRY_STANDARD_DEVIATION * DrawStandardNormal(engine);
        const double imag = MATRIX_ENTRY_STANDARD_DEVIATION * DrawStandardNormal(engine);
        matrix(row, col) = std::complex<double>(real, imag);
      }
    }
    matrices.push_back(matrix);
  }
  return matrices;
}

void Nonunitary::GenerateBaseKrausMatrices() {
  std::mt19937_64 engine(DeriveSeed(GetBaseIdentifier()));

  std::vector<double> infidelities = GenerateRange(
      RANDOM_CHANNEL_VALIDATION_MINIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_MAXIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_POINT_COUNT,
      true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());

  if (Verbose()) {
    std::cout << "Nonunitary Channel Generation [" << numKrausOperators << "]: \n";
  }

  const auto& stabilizerChannelPTMs = GetStabilizerChannelPTMs(1);

  std::string lastValidationFailure = "candidate failed validation without an exception";
  for (auto& [tolerance, regions] : cachedStableChannelDistributionRegions) {
    (void)tolerance;
    regions.erase(1);
  }
  std::vector<StableChannelDistributionRegion> acceptedRegions;
  bool regionsToSave = false;
  bool accepted = false;
  for (std::size_t attempt = 0; attempt < RANDOM_CHANNEL_MAXIMUM_ATTEMPTS && !accepted; ++attempt) {
    try {
      baseKrausMatrices = DrawKrausMatrices(engine, SINGLE_QUBIT_DIMENSION);

      bool valid = true;
      for (const auto& infidelity : infidelities) {
        auto [krausOperators, channelStrength] = ComputeKrausOperators(infidelity, 1);
        (void)(channelStrength);
        Eigen::MatrixXcd choiMatrix = ConstructChoiFromKraus(krausOperators);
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
          if (Verbose()) {
            std::cout << "\t\tEigen Values: ";
            for (Eigen::Index i = 0; i < choiMatrix.rows(); ++i) {
              std::cout << eigenValues(i) << " ";
            }
            std::cout << "\n";
          }
          break;
        }
      }
      if (!valid) {
        lastValidationFailure = "candidate failed physical-channel validation";
        continue;
      }

      auto [stableRegions, regionsConstructed] = LoadOrConstructStableChannelDistributionRegions(1);

      for (const auto& infidelity : infidelities) {
        if (QuantizeDouble(infidelity) < stableRegions.front().minimumChannelInfidelityLane) {
          continue;
        }

        auto [krausOperators, channelStrength] = ComputeKrausOperators(infidelity, 1);
        (void)(channelStrength);
        // Validate restricted reconstruction and the required minimum negativity.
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
              "Nonunitary::GenerateBaseKrausMatrices: stable regions do not cover a validation target.");
        }
        auto distribution =
            CalculateRestrictedChannelDistribution(channelPTM, infidelity, regionIt->referenceDistribution);
        double negativity = 0;
        double exactSum = 0.0;
        Eigen::MatrixXd constructedChannelPTM = Eigen::MatrixXd::Zero(4, 4);
        for (const auto& [stabilizerOpName, qprob] : distribution) {
          if (qprob < 0) {
            negativity += std::abs(qprob);
          }
          constructedChannelPTM += qprob * stabilizerChannelPTMs.at(stabilizerOpName);
          exactSum += qprob;
        }
        if (!channelPTM.isApprox(constructedChannelPTM, RESTRICTED_RECONSTRUCTION_TOLERANCE)) {
          valid = false;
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
          lastValidationFailure = "candidate failed physical, reconstruction, or negativity validation";
          break;
        }
      }
      if (!valid) {
        continue;
      }

      acceptedRegions = std::move(stableRegions);
      regionsToSave = regionsConstructed;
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
    baseKrausMatrices.clear();
    throw std::runtime_error(
        "Nonunitary::GenerateBaseKrausMatrices: failed to generate valid matrices for " + GetBaseIdentifier() +
        " after " + std::to_string(RANDOM_CHANNEL_MAXIMUM_ATTEMPTS) +
        " attempts; last validation failure: " + lastValidationFailure + ".");
  }
  // Saved outside the candidate loop so a write failure stops the run instead of rejecting the accepted candidate.
  if (regionsToSave) {
    SaveStableChannelDistributionRegionsToFile(1, acceptedRegions);
  }
  cachedStableChannelDistributionRegions[0][1] = std::move(acceptedRegions);
  if (Verbose()) {
    std::cout << "\n";
  }
}

void Nonunitary::EnsureCorrelatedKrausMatrices() const {
  if (!correlatedKrausMatrices.empty()) {
    return;
  }
  std::mt19937_64 engine(
      DeriveSeed(GetBaseIdentifier() + std::string(CHANNEL_TWO_QUBIT_IDENTITY_SUFFIX) + twoQubitWeightKey));

  std::vector<double> infidelities = GenerateRange(
      RANDOM_CHANNEL_VALIDATION_MINIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_MAXIMUM_INFIDELITY,
      RANDOM_CHANNEL_VALIDATION_POINT_COUNT,
      true);
  std::sort(infidelities.begin(), infidelities.end(), std::greater<double>());

  std::string lastValidationFailure = "candidate failed validation without an exception";
  for (auto& [tolerance, regions] : cachedStableChannelDistributionRegions) {
    (void)tolerance;
    regions.erase(2);
  }
  std::vector<StableChannelDistributionRegion> acceptedRegions;
  bool regionsToSave = false;
  bool accepted = false;
  for (std::size_t attempt = 0; attempt < RANDOM_CHANNEL_MAXIMUM_ATTEMPTS && !accepted; ++attempt) {
    try {
      correlatedKrausMatrices = DrawKrausMatrices(engine, TWO_QUBIT_DIMENSION);

      bool valid = true;
      for (const auto& infidelity : infidelities) {
        const std::size_t activeFamilies =
            ((alpha1 > 0.0) ? 1U : 0U) + ((alpha2 > 0.0) ? 1U : 0U) + ((alpha3 > 0.0) ? 1U : 0U);
        const std::size_t expectedKrausCount = activeFamilies * (numKrausOperators - 1) + 1;

        const double channelStrengthTwoQubit = ComputeChannelStrengthAtTargetInfidelity(infidelity, 2);
        const std::vector<Eigen::MatrixXcd> krausTwoQubit = GenerateKrausOperators(channelStrengthTwoQubit, 2);
        if (channelStrengthTwoQubit <= 0.0 || krausTwoQubit.size() != expectedKrausCount) {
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

        const double achievedInfidelity = CalculateChannelInfidelity(krausTwoQubit);
        const double allowedError = std::max(
            CHANNEL_STRENGTH_ABSOLUTE_METRIC_TOLERANCE, infidelity * CHANNEL_STRENGTH_RELATIVE_METRIC_TOLERANCE);
        if (std::abs(achievedInfidelity - infidelity) > allowedError) {
          valid = false;
          break;
        }
      }

      if (!valid) {
        lastValidationFailure = "candidate failed Kraus or target-infidelity validation";
        continue;
      }

      auto [stableRegions, regionsConstructed] = LoadOrConstructStableChannelDistributionRegions(2);
      acceptedRegions = std::move(stableRegions);
      regionsToSave = regionsConstructed;
      accepted = true;
    } catch (const std::exception& e) {
      lastValidationFailure = e.what();
    } catch (...) {
      lastValidationFailure = "unknown exception";
    }
  }

  if (!accepted) {
    correlatedKrausMatrices.clear();
    throw std::runtime_error(
        "Nonunitary::EnsureCorrelatedKrausMatrices: failed to generate valid two-qubit correlated matrices for " +
        GetChannelIdentifier() + " after " + std::to_string(RANDOM_CHANNEL_MAXIMUM_ATTEMPTS) +
        " attempts; last validation failure: " + lastValidationFailure + ".");
  }
  // Saved outside the candidate loop so a write failure stops the run instead of rejecting the accepted candidate.
  if (regionsToSave) {
    SaveStableChannelDistributionRegionsToFile(2, acceptedRegions);
  }
  cachedStableChannelDistributionRegions[0][2] = std::move(acceptedRegions);
}

std::vector<Eigen::MatrixXcd> Nonunitary::GenerateKrausOperators(double channelStrength, std::size_t numQubits) const {
  std::vector<Eigen::MatrixXcd> krausOperators;

  if (numQubits == 2) {
    if (alpha3 > 0.0) {
      EnsureCorrelatedKrausMatrices();
    }

    const double g1 = alpha1 * channelStrength;
    const double g2 = alpha2 * channelStrength;
    const double lambda = alpha3 * channelStrength;
    for (std::size_t i = 0; i < baseKrausMatrices.size(); ++i) {
      if (g1 > 0.0) {
        krausOperators.push_back(std::sqrt(g1) * Eigen::kroneckerProduct(baseKrausMatrices[i], I).eval());
      }
      if (g2 > 0.0) {
        krausOperators.push_back(std::sqrt(g2) * Eigen::kroneckerProduct(I, baseKrausMatrices[i]).eval());
      }
      if (lambda > 0.0) {
        krausOperators.push_back(std::sqrt(lambda) * correlatedKrausMatrices.at(i));
      }
    }

    Eigen::MatrixXcd correctionTerm = Eigen::MatrixXcd::Identity(TWO_QUBIT_DIMENSION, TWO_QUBIT_DIMENSION);
    for (const auto& K : krausOperators) {
      correctionTerm -= K.adjoint() * K;
    }
    correctionTerm = 0.5 * (correctionTerm + correctionTerm.adjoint()).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigensolver(correctionTerm);
    if (eigensolver.info() != Eigen::Success ||
        eigensolver.eigenvalues().minCoeff() < -COMPLETION_EIGENVALUE_TOLERANCE) {
      throw std::runtime_error(
          "Nonunitary::GenerateKrausOperators: two-qubit completion is not positive semidefinite.");
    }
    krausOperators.push_back(correctionTerm.sqrt());
    return krausOperators;
  }

  for (const auto& K : baseKrausMatrices) {
    krausOperators.push_back(std::sqrt(channelStrength) * K);
  }

  Eigen::MatrixXcd correctionTerm = Eigen::MatrixXcd::Identity(SINGLE_QUBIT_DIMENSION, SINGLE_QUBIT_DIMENSION);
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

std::unique_ptr<ChannelBase> Nonunitary::Clone() const {
  return std::make_unique<Nonunitary>(*this);
}
