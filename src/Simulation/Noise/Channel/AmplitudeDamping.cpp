////////////////////////////////////////////////////////////
/// @file AmplitudeDamping.cpp
/// @brief Implementation of the AmplitudeDamping class for amplitude damping noise model.
///
/// CPTP denotes completely positive and trace-preserving.
///
/// This file contains the implementation of the AmplitudeDamping class methods,
/// which implements an amplitude damping noise model as a derived
/// class of ChannelBase.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "AmplitudeDamping.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <sstream>

////////////////////////////////////////////////////////////
/// @brief Character capacity of the buffer that holds a formatted rate.
////////////////////////////////////////////////////////////
static constexpr std::size_t RATE_FORMAT_BUFFER_SIZE = 64;

////////////////////////////////////////////////////////////
/// @brief Largest Kraus count of the general two-qubit channel: one no-jump operator and five jump operators.
////////////////////////////////////////////////////////////
static constexpr std::size_t GENERAL_TWO_QUBIT_MAXIMUM_KRAUS_COUNT = 6;

AmplitudeDamping::AmplitudeDamping(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier("AmplitudeDamping", NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  ParseAndFormatChannelArgs(channelArgs, this);
}

std::string AmplitudeDamping::NormalizeArgumentFormat(const std::string& encodingArgs) {
  return ParseAndFormatChannelArgs(encodingArgs, nullptr);
}

std::vector<Eigen::MatrixXcd> AmplitudeDamping::GenerateKrausOperators(double dampingStrength, std::size_t numQubits)
    const {
  if (numQubits == 1) {
    return BuildSingleQubitAmplitudeDampingKraus(dampingStrength);
  }

  if (numQubits == 2) {
    if (argMode == AmplitudeDampingArgMode::TENSOR_MODIFIER) {
      return BuildTensorTwoQubitAmplitudeDampingKraus(dampingStrength, tensorModifier);
    }
    if (argMode == AmplitudeDampingArgMode::GENERAL_RATES) {
      return BuildGeneralTwoQubitAmplitudeDampingKraus(dampingStrength, r01to00, r10to00, r11to10, r11to01, r11to00);
    }
    return ExtendChannel(BuildSingleQubitAmplitudeDampingKraus(dampingStrength), numQubits);
  }

  if (argMode != AmplitudeDampingArgMode::NONE) {
    throw std::invalid_argument(
        "AmplitudeDamping::GenerateKrausOperators: parameterized two-qubit arguments "
        "are only supported for numQubits == 2.");
  }

  return ExtendChannel(BuildSingleQubitAmplitudeDampingKraus(dampingStrength), numQubits);
}

std::unique_ptr<ChannelBase> AmplitudeDamping::Clone() const {
  return std::make_unique<AmplitudeDamping>(*this);
}

std::string AmplitudeDamping::ParseAndFormatChannelArgs(const std::string& encodingArgs, AmplitudeDamping* channel) {
  const std::string normalizedArgs = RemoveWhitespace(encodingArgs);

  if (normalizedArgs.empty()) {
    if (channel != nullptr) {
      channel->argMode = AmplitudeDampingArgMode::NONE;
      channel->tensorModifier = 1.0;
      channel->r01to00 = 0.0;
      channel->r10to00 = 0.0;
      channel->r11to10 = 0.0;
      channel->r11to01 = 0.0;
      channel->r11to00 = 0.0;
    }
    return "";
  }

  if (normalizedArgs.find('|') != std::string::npos) {
    const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
    if (tokens.size() != 5) {
      throw std::invalid_argument(
          "AmplitudeDamping: expected exactly five pipe-separated rates "
          "(01to00|10to00|11to10|11to01|11to00).");
    }

    double rate01to00 = ParseNonNegativeFloatingPoint(tokens[0], "AmplitudeDamping rate 01to00");
    double rate10to00 = ParseNonNegativeFloatingPoint(tokens[1], "AmplitudeDamping rate 10to00");
    double rate11to10 = ParseNonNegativeFloatingPoint(tokens[2], "AmplitudeDamping rate 11to10");
    double rate11to01 = ParseNonNegativeFloatingPoint(tokens[3], "AmplitudeDamping rate 11to01");
    double rate11to00 = ParseNonNegativeFloatingPoint(tokens[4], "AmplitudeDamping rate 11to00");

    const double maxRate = std::max({
        rate01to00,
        rate10to00,
        rate11to10,
        rate11to01,
        rate11to00,
    });
    if (maxRate <= 0.0) {
      throw std::invalid_argument("AmplitudeDamping: all five rates cannot be zero.");
    }

    rate01to00 /= maxRate;
    rate10to00 /= maxRate;
    rate11to10 /= maxRate;
    rate11to01 /= maxRate;
    rate11to00 /= maxRate;

    if (channel != nullptr) {
      channel->argMode = AmplitudeDampingArgMode::GENERAL_RATES;
      channel->tensorModifier = 1.0;
      channel->r01to00 = rate01to00;
      channel->r10to00 = rate10to00;
      channel->r11to10 = rate11to10;
      channel->r11to01 = rate11to01;
      channel->r11to00 = rate11to00;
    }

    return FormatRate(rate01to00) + "|" + FormatRate(rate10to00) + "|" + FormatRate(rate11to10) + "|" +
        FormatRate(rate11to01) + "|" + FormatRate(rate11to00);
  }

  const double modifier = ParseNonNegativeFloatingPoint(normalizedArgs, "AmplitudeDamping tensor modifier");
  if (channel != nullptr) {
    channel->argMode = AmplitudeDampingArgMode::TENSOR_MODIFIER;
    channel->tensorModifier = modifier;
    channel->r01to00 = 0.0;
    channel->r10to00 = 0.0;
    channel->r11to10 = 0.0;
    channel->r11to01 = 0.0;
    channel->r11to00 = 0.0;
  }
  return FormatRate(modifier);
}

std::string AmplitudeDamping::FormatRate(double value) {
  char buffer[RATE_FORMAT_BUFFER_SIZE];
  const auto result = std::to_chars(std::begin(buffer), std::end(buffer), value);
  if (result.ec != std::errc{}) {
    throw std::runtime_error("AmplitudeDamping::FormatRate: cannot format rate.");
  }
  return std::string(buffer, result.ptr);
}

std::vector<Eigen::MatrixXcd> AmplitudeDamping::BuildSingleQubitAmplitudeDampingKraus(double gamma) {
  if (gamma < 0.0 || gamma > 1.0) {
    throw std::invalid_argument("AmplitudeDamping::BuildSingleQubitAmplitudeDampingKraus: gamma must be in [0, 1].");
  }

  const double noJumpExcitedAmplitude = std::sqrt(1.0 - gamma);
  const double jumpAmplitude = std::sqrt(gamma);
  const Eigen::MatrixXcd K0 = PROJ_00 + noJumpExcitedAmplitude * (I - PROJ_00);
  const Eigen::MatrixXcd K1 = jumpAmplitude * LOWER_01;
  return {K0, K1};
}

std::vector<Eigen::MatrixXcd> AmplitudeDamping::BuildTensorTwoQubitAmplitudeDampingKraus(
    double gamma,
    double modifier) {
  const double secondGamma = modifier * gamma;
  const auto firstQubitKraus = BuildSingleQubitAmplitudeDampingKraus(gamma);
  const auto secondQubitKraus = BuildSingleQubitAmplitudeDampingKraus(secondGamma);

  std::vector<Eigen::MatrixXcd> krausOperators;
  krausOperators.reserve(firstQubitKraus.size() * secondQubitKraus.size());
  for (const auto& firstKraus : firstQubitKraus) {
    for (const auto& secondKraus : secondQubitKraus) {
      krausOperators.emplace_back(Eigen::kroneckerProduct(firstKraus, secondKraus).eval());
    }
  }
  return krausOperators;
}

std::vector<Eigen::MatrixXcd> AmplitudeDamping::BuildGeneralTwoQubitAmplitudeDampingKraus(
    double gamma,
    double rate01to00,
    double rate10to00,
    double rate11to10,
    double rate11to01,
    double rate11to00) {
  const double probability01to00 = gamma * rate01to00;
  const double probability10to00 = gamma * rate10to00;
  const double probability11to10 = gamma * rate11to10;
  const double probability11to01 = gamma * rate11to01;
  const double probability11to00 = gamma * rate11to00;
  const double probability11Total = probability11to10 + probability11to01 + probability11to00;

  if (probability01to00 > 1.0 || probability10to00 > 1.0 || probability11Total > 1.0) {
    throw std::invalid_argument(
        "AmplitudeDamping::BuildGeneralTwoQubitAmplitudeDampingKraus: "
        "channel strength violates CPTP bounds for the specified rates.");
  }

  std::vector<Eigen::MatrixXcd> krausOperators;
  krausOperators.reserve(GENERAL_TWO_QUBIT_MAXIMUM_KRAUS_COUNT);

  krausOperators.push_back(
      PROJ_00_2Q + std::sqrt(1.0 - probability01to00) * PROJ_01_2Q + std::sqrt(1.0 - probability10to00) * PROJ_10_2Q +
      std::sqrt(1.0 - probability11Total) * PROJ_11_2Q);

  if (rate01to00 > 0.0) {
    krausOperators.push_back(std::sqrt(probability01to00) * JUMP_01_TO_00);
  }
  if (rate10to00 > 0.0) {
    krausOperators.push_back(std::sqrt(probability10to00) * JUMP_10_TO_00);
  }
  if (rate11to10 > 0.0) {
    krausOperators.push_back(std::sqrt(probability11to10) * JUMP_11_TO_10);
  }
  if (rate11to01 > 0.0) {
    krausOperators.push_back(std::sqrt(probability11to01) * JUMP_11_TO_01);
  }
  if (rate11to00 > 0.0) {
    krausOperators.push_back(std::sqrt(probability11to00) * JUMP_11_TO_00);
  }

  return krausOperators;
}
