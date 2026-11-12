////////////////////////////////////////////////////////////
/// @file NonunitaryWithDilutedUnitaryKraus.cpp
/// @brief Implements an identity-diluted random-unitary noise channel.
///
/// This file implements angle parsing, identifier-derived random-axis generation,
/// ensemble-scoped cache clearing, and fixed-angle diluted Kraus construction for
/// @c NonunitaryWithDilutedUnitaryKraus.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "NonunitaryWithDilutedUnitaryKraus.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>

////////////////////////////////////////////////////////////
/// @brief Rounding tolerance in radians when an angle is compared with the default angle or with pi.
////////////////////////////////////////////////////////////
static constexpr double ANGLE_ROUNDOFF_TOLERANCE = 64.0 * std::numeric_limits<double>::epsilon() * M_PI;

////////////////////////////////////////////////////////////
/// @brief Character capacity of the buffer that holds a formatted angle.
////////////////////////////////////////////////////////////
static constexpr std::size_t ANGLE_FORMAT_BUFFER_SIZE = 128;

NonunitaryWithDilutedUnitaryKraus::NonunitaryWithDilutedUnitaryKraus(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier("NonunitaryWithDilutedUnitaryKraus", NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  const std::string normalizedArgs = NormalizeArgumentFormat(channelArgs);
  ParseArgs(normalizedArgs);
  ClearRequestedFamilyCaches(GetBaseIdentifier());
  GenerateRandomAxes();
}

std::string NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat(const std::string& channelArgs) {
  const std::string normalizedArgs = RemoveWhitespace(channelArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 3) {
    throw std::invalid_argument(
        "NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat: expected 'count|index' or 'count|index|theta'.");
  }

  const std::size_t count = ParseSize(tokens[0], "NonunitaryWithDilutedUnitaryKraus unitary branch count");
  const std::size_t index = ParseSize(tokens[1], "NonunitaryWithDilutedUnitaryKraus identifier");
  if (count < 2) {
    throw std::invalid_argument(
        "NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat: unitary branch count must be at least two.");
  }

  const std::string baseArgs = std::to_string(count) + "|" + std::to_string(index);
  if (tokens.size() == 2) {
    return baseArgs;
  }

  const double angle = ParseAngle(tokens[2]);
  const double defaultAngle = M_PI / 2.0;
  if (std::abs(angle - defaultAngle) <= ANGLE_ROUNDOFF_TOLERANCE) {
    return baseArgs;
  }
  return baseArgs + "|" + FormatAngle(angle);
}

void NonunitaryWithDilutedUnitaryKraus::ParseArgs(const std::string& channelArgs) {
  const auto tokens = SplitStringEveryDelimiter(channelArgs, '|');
  numUnitaryBranches = ParseSize(tokens.at(0), "NonunitaryWithDilutedUnitaryKraus unitary branch count");
  identifier = ParseSize(tokens.at(1), "NonunitaryWithDilutedUnitaryKraus identifier");
  fixedAngle = ((tokens.size() == 3) ? ParseAngle(tokens.at(2)) : M_PI / 2.0);
}

double NonunitaryWithDilutedUnitaryKraus::ParseAngle(const std::string& token) {
  if (token.empty()) {
    throw std::invalid_argument("NonunitaryWithDilutedUnitaryKraus angle cannot be empty.");
  }

  std::string uppercaseToken = token;
  std::transform(uppercaseToken.begin(), uppercaseToken.end(), uppercaseToken.begin(), [](unsigned char character) {
    return static_cast<char>(std::toupper(character));
  });

  double angle = 0.0;
  const std::size_t piPosition = uppercaseToken.find("PI");
  if (piPosition == std::string::npos) {
    angle = ParseFloatingPoint(token, "NonunitaryWithDilutedUnitaryKraus fixed angle");
  } else {
    if (uppercaseToken.find("PI", piPosition + 2) != std::string::npos) {
      throw std::invalid_argument("NonunitaryWithDilutedUnitaryKraus fixed angle contains more than one PI token.");
    }

    const std::string coefficientToken = uppercaseToken.substr(0, piPosition);
    const double coefficient =
        (coefficientToken.empty()
             ? 1.0
             : ParseFloatingPoint(coefficientToken, "NonunitaryWithDilutedUnitaryKraus PI coefficient"));
    const std::string suffix = uppercaseToken.substr(piPosition + 2);
    double denominator = 1.0;
    if (!suffix.empty()) {
      if (suffix.front() != '/' || suffix.size() == 1) {
        throw std::invalid_argument("NonunitaryWithDilutedUnitaryKraus fixed angle PI suffix must be '/denominator'.");
      }
      denominator = ParseFloatingPoint(suffix.substr(1), "NonunitaryWithDilutedUnitaryKraus PI denominator");
      if (denominator <= 0.0) {
        throw std::invalid_argument("NonunitaryWithDilutedUnitaryKraus PI denominator must be positive.");
      }
    }
    angle = coefficient * M_PI / denominator;
  }

  if (angle <= 0.0 || angle > M_PI + ANGLE_ROUNDOFF_TOLERANCE) {
    throw std::invalid_argument("NonunitaryWithDilutedUnitaryKraus fixed angle must lie in (0, PI].");
  }
  return std::min(angle, M_PI);
}

std::string NonunitaryWithDilutedUnitaryKraus::FormatAngle(double angle) {
  char buffer[ANGLE_FORMAT_BUFFER_SIZE];
  const auto result = std::to_chars(std::begin(buffer), std::end(buffer), angle, std::chars_format::general);
  if (result.ec != std::errc{}) {
    throw std::runtime_error("NonunitaryWithDilutedUnitaryKraus::FormatAngle: failed to format angle.");
  }
  return std::string(buffer, result.ptr);
}

std::string NonunitaryWithDilutedUnitaryKraus::GetBaseIdentifier() const {
  return ConstructParameterizedIdentifier(
      "NonunitaryWithDilutedUnitaryKraus", std::to_string(numUnitaryBranches) + "|" + std::to_string(identifier));
}

void NonunitaryWithDilutedUnitaryKraus::GenerateRandomAxes() {
  std::mt19937_64 engine(DeriveSeed(GetBaseIdentifier()));

  randomAxes.clear();
  randomAxes.reserve(numUnitaryBranches);
  while (randomAxes.size() < numUnitaryBranches) {
    Eigen::Vector3d axis;
    for (Eigen::Index component = 0; component < axis.size(); ++component) {
      axis(component) = DrawStandardNormal(engine);
    }
    const double norm = axis.norm();
    if (norm <= MINIMUM_AXIS_NORM) {
      continue;
    }
    randomAxes.push_back(axis / norm);
  }
}

std::vector<Eigen::MatrixXcd> NonunitaryWithDilutedUnitaryKraus::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  if (channelStrength < 0.0 || channelStrength > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithDilutedUnitaryKraus::GenerateKrausOperators: dilution probability must lie in [0, 1].");
  }
  if (numQubits != 1 && numQubits != 2) {
    throw std::invalid_argument(
        "NonunitaryWithDilutedUnitaryKraus::GenerateKrausOperators: only one- and two-qubit channels are supported.");
  }
  if (randomAxes.size() != numUnitaryBranches) {
    throw std::runtime_error(
        "NonunitaryWithDilutedUnitaryKraus::GenerateKrausOperators: random axes are not initialized.");
  }

  const Eigen::Index dimension = Eigen::Index{1} << numQubits;
  const Eigen::MatrixXcd identity = Eigen::MatrixXcd::Identity(dimension, dimension);
  std::vector<Eigen::MatrixXcd> krausOperators;
  krausOperators.reserve(numUnitaryBranches + 1);

  if (channelStrength > 0.0) {
    const double branchAmplitude = std::sqrt(channelStrength / static_cast<double>(numUnitaryBranches));
    const double cosine = std::cos(fixedAngle / 2.0);
    const double sine = std::sin(fixedAngle / 2.0);
    const std::complex<double> negativeImaginary(0.0, -1.0);
    for (const Eigen::Vector3d& axis : randomAxes) {
      const Eigen::MatrixXcd sigma = axis(0) * X + axis(1) * Y + axis(2) * Z;
      const Eigen::MatrixXcd generator = ((numQubits == 1) ? sigma : Eigen::kroneckerProduct(sigma, sigma).eval());
      const Eigen::MatrixXcd unitary = cosine * identity + negativeImaginary * sine * generator;
      krausOperators.push_back(branchAmplitude * unitary);
    }
  }

  if (channelStrength < 1.0) {
    krausOperators.push_back(std::sqrt(1.0 - channelStrength) * identity);
  }
  return krausOperators;
}

std::unique_ptr<ChannelBase> NonunitaryWithDilutedUnitaryKraus::Clone() const {
  return std::make_unique<NonunitaryWithDilutedUnitaryKraus>(*this);
}
