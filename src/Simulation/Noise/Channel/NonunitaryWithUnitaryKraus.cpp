////////////////////////////////////////////////////////////
/// @file NonunitaryWithUnitaryKraus.cpp
/// @brief Implements a random-unitary completely positive and trace-preserving (CPTP) channel with configurable
///        branch probabilities.
///
/// This file implements identifier normalization, identifier-derived random-axis
/// generation, ensemble-scoped cache clearing, and one- and two-qubit Kraus
/// construction for @c NonunitaryWithUnitaryKraus.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "NonunitaryWithUnitaryKraus.hpp"

#include <charconv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>

////////////////////////////////////////////////////////////
/// @brief Multiple of machine epsilon within which a first-branch probability equals the uniform probability and is
///        omitted from the identifier.
////////////////////////////////////////////////////////////
static constexpr double UNIFORM_PROBABILITY_EPSILON_MULTIPLE = 32.0;

////////////////////////////////////////////////////////////
/// @brief Character capacity of the buffer that holds a formatted probability.
////////////////////////////////////////////////////////////
static constexpr std::size_t PROBABILITY_FORMAT_BUFFER_SIZE = 128;

NonunitaryWithUnitaryKraus::NonunitaryWithUnitaryKraus(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier("NonunitaryWithUnitaryKraus", NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  const std::string normalizedArgs = NormalizeArgumentFormat(channelArgs);
  ParseArgs(normalizedArgs);
  ClearRequestedFamilyCaches(GetBaseIdentifier());
  GenerateRandomAxes();
}

std::string NonunitaryWithUnitaryKraus::NormalizeArgumentFormat(const std::string& channelArgs) {
  const std::string normalizedArgs = RemoveWhitespace(channelArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 3) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::NormalizeArgumentFormat: expected 'count|index' or 'count|index|q'.");
  }

  const std::size_t count = ParseSize(tokens[0], "NonunitaryWithUnitaryKraus Kraus operator count");
  const std::size_t index = ParseSize(tokens[1], "NonunitaryWithUnitaryKraus identifier");
  if (count < 2) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::NormalizeArgumentFormat: Kraus operator count must be at least two.");
  }

  const std::string baseArgs = std::to_string(count) + "|" + std::to_string(index);
  if (tokens.size() == 2) {
    return baseArgs;
  }

  const double q = ParseFloatingPoint(tokens[2], "NonunitaryWithUnitaryKraus first Kraus probability");
  if (q < 0.0 || q > 1.0) {
    throw std::invalid_argument("NonunitaryWithUnitaryKraus::NormalizeArgumentFormat: q must lie in [0, 1].");
  }

  const double uniformProbability = 1.0 / static_cast<double>(count);
  const double uniformTolerance = UNIFORM_PROBABILITY_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon();
  if (std::abs(q - uniformProbability) <= uniformTolerance) {
    return baseArgs;
  }
  return baseArgs + "|" + FormatProbability(q);
}

void NonunitaryWithUnitaryKraus::ParseArgs(const std::string& channelArgs) {
  const auto tokens = SplitStringEveryDelimiter(channelArgs, '|');
  numKrausOperators = ParseSize(tokens.at(0), "NonunitaryWithUnitaryKraus Kraus operator count");
  identifier = ParseSize(tokens.at(1), "NonunitaryWithUnitaryKraus identifier");
  firstKrausProbability =
      ((tokens.size() == 3) ? ParseFloatingPoint(tokens.at(2), "NonunitaryWithUnitaryKraus first Kraus probability")
                            : 1.0 / static_cast<double>(numKrausOperators));

  probabilities.assign(numKrausOperators, 0.0);
  probabilities.front() = firstKrausProbability;
  const double remainingProbability = (1.0 - firstKrausProbability) / static_cast<double>(numKrausOperators - 1);
  for (std::size_t index = 1; index < numKrausOperators; ++index) {
    probabilities[index] = remainingProbability;
  }
}

std::string NonunitaryWithUnitaryKraus::GetBaseIdentifier() const {
  return ConstructParameterizedIdentifier(
      "NonunitaryWithUnitaryKraus", std::to_string(numKrausOperators) + "|" + std::to_string(identifier));
}

void NonunitaryWithUnitaryKraus::GenerateRandomAxes() {
  std::mt19937_64 engine(DeriveSeed(GetBaseIdentifier()));

  randomAxes.clear();
  randomAxes.reserve(numKrausOperators);
  while (randomAxes.size() < numKrausOperators) {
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

std::string NonunitaryWithUnitaryKraus::FormatProbability(double value) {
  char buffer[PROBABILITY_FORMAT_BUFFER_SIZE];
  const auto result = std::to_chars(std::begin(buffer), std::end(buffer), value, std::chars_format::general);
  if (result.ec != std::errc{}) {
    throw std::runtime_error("NonunitaryWithUnitaryKraus::FormatProbability: failed to format probability.");
  }
  return std::string(buffer, result.ptr);
}

std::vector<Eigen::MatrixXcd> NonunitaryWithUnitaryKraus::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  if (channelStrength < 0.0 || channelStrength > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::GenerateKrausOperators: rotation angle must lie in [0, 1].");
  }
  if (numQubits != 1 && numQubits != 2) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::GenerateKrausOperators: only one- and two-qubit channels are supported.");
  }
  if (randomAxes.size() != numKrausOperators || probabilities.size() != numKrausOperators) {
    throw std::runtime_error("NonunitaryWithUnitaryKraus::GenerateKrausOperators: random axes are not initialized.");
  }

  const Eigen::Index dimension = Eigen::Index{1} << numQubits;
  const Eigen::MatrixXcd identity = Eigen::MatrixXcd::Identity(dimension, dimension);
  const std::complex<double> negativeImaginary(0.0, -1.0);
  const double cosine = std::cos(channelStrength / 2.0);
  const double sine = std::sin(channelStrength / 2.0);

  std::vector<Eigen::MatrixXcd> krausOperators;
  krausOperators.reserve(numKrausOperators);
  for (std::size_t index = 0; index < numKrausOperators; ++index) {
    const double probability = probabilities[index];
    if (probability == 0.0) {
      continue;
    }

    const Eigen::Vector3d& axis = randomAxes[index];
    const Eigen::MatrixXcd sigma = axis(0) * X + axis(1) * Y + axis(2) * Z;
    const Eigen::MatrixXcd generator = ((numQubits == 1) ? sigma : Eigen::kroneckerProduct(sigma, sigma).eval());
    const Eigen::MatrixXcd unitary = cosine * identity + negativeImaginary * sine * generator;
    krausOperators.push_back(std::sqrt(probability) * unitary);
  }

  if (krausOperators.empty()) {
    throw std::runtime_error("NonunitaryWithUnitaryKraus::GenerateKrausOperators: no positive-probability branches.");
  }
  return krausOperators;
}

std::unique_ptr<ChannelBase> NonunitaryWithUnitaryKraus::Clone() const {
  return std::make_unique<NonunitaryWithUnitaryKraus>(*this);
}
