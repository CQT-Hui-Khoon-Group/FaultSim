////////////////////////////////////////////////////////////
/// @file Mixture.cpp
/// @brief Implements a convex mixture of registered CPTP channel implementations.
///
/// This file implements recursive identifier parsing, component
/// canonicalization, common-WRST child construction, and Kraus completeness
/// validation for @c Mixture.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Mixture.hpp"

#include "ChannelCalculations.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <ranges>

Mixture::Mixture(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier(
              "Mixture",
              NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  ParseArgs(
      NormalizeArgumentFormat(channelArgs),
      noiseRange);
}

std::string Mixture::NormalizeArgumentFormat(
    const std::string& channelArgs) {
  const std::vector<std::string> tokens =
      SplitTopLevelTerms(RemoveWhitespace(channelArgs));
  if (tokens.size() < 4 ||
      tokens.size() % 2 != 0) {
    throw std::invalid_argument(
        "Mixture::NormalizeArgumentFormat: expected at least two weight/channel pairs.");
  }

  std::map<std::string, double> weightsByChannel;
  for (std::size_t tokenIndex = 0;
       tokenIndex < tokens.size();
       tokenIndex += 2) {
    const double weight = ParsePositiveFloatingPoint(
        tokens[tokenIndex],
        "Mixture component weight");
    if (tokens[tokenIndex + 1].empty()) {
      throw std::invalid_argument(
          "Mixture::NormalizeArgumentFormat: child channel cannot be empty.");
    }

    const std::string canonicalChannel =
        Channel::ConstructChannelIdentifier(
            tokens[tokenIndex + 1]);
    const auto [channelType, nestedArgs] =
        ParseParameterizedIdentifier(canonicalChannel);
    (void)nestedArgs;
    if (std::ranges::find(
            CHANNEL_SUBMODULES,
            channelType) == CHANNEL_SUBMODULES.end()) {
      throw std::invalid_argument(
          "Mixture::NormalizeArgumentFormat: unsupported child channel '" +
          tokens[tokenIndex + 1] + "'.");
    }
    weightsByChannel[canonicalChannel] += weight;
  }

  if (weightsByChannel.size() < 2) {
    throw std::invalid_argument(
        "Mixture::NormalizeArgumentFormat: at least two distinct child channels are required.");
  }

  double totalWeight = 0.0;
  for (const auto& [channelIdentifier, weight] :
       weightsByChannel) {
    (void)channelIdentifier;
    totalWeight += weight;
  }
  if (!std::isfinite(totalWeight) ||
      totalWeight <= 0.0) {
    throw std::invalid_argument(
        "Mixture::NormalizeArgumentFormat: component weights have an invalid total.");
  }

  std::string canonicalArgs;
  for (const auto& [channelIdentifier, weight] :
       weightsByChannel) {
    const double probability = weight / totalWeight;
    if (!std::isfinite(probability) ||
        probability <= 0.0) {
      throw std::invalid_argument(
          "Mixture::NormalizeArgumentFormat: normalized probability is invalid.");
    }
    if (!canonicalArgs.empty()) {
      canonicalArgs += "|";
    }
    canonicalArgs +=
        FormatProbability(probability) + "|" +
        channelIdentifier;
  }
  return canonicalArgs;
}

std::vector<std::string> Mixture::SplitTopLevelTerms(
    const std::string& channelArgs) {
  std::vector<std::string> tokens;
  std::string currentToken;
  std::size_t parenthesisDepth = 0;
  std::size_t bracketDepth = 0;

  for (const char character : channelArgs) {
    if (character == '(') {
      ++parenthesisDepth;
    } else if (character == ')') {
      if (parenthesisDepth == 0) {
        throw std::invalid_argument(
            "Mixture::SplitTopLevelTerms: unmatched closing parenthesis.");
      }
      --parenthesisDepth;
    } else if (character == '[') {
      ++bracketDepth;
    } else if (character == ']') {
      if (bracketDepth == 0) {
        throw std::invalid_argument(
            "Mixture::SplitTopLevelTerms: unmatched closing bracket.");
      }
      --bracketDepth;
    }

    if (character == '|' &&
        parenthesisDepth == 0 &&
        bracketDepth == 0) {
      tokens.push_back(currentToken);
      currentToken.clear();
    } else {
      currentToken += character;
    }
  }

  if (parenthesisDepth != 0 ||
      bracketDepth != 0) {
    throw std::invalid_argument(
        "Mixture::SplitTopLevelTerms: unclosed nested channel delimiter.");
  }
  tokens.push_back(currentToken);
  return tokens;
}

std::string Mixture::FormatProbability(
    double value) {
  char buffer[128];
  const auto result = std::to_chars(
      std::begin(buffer),
      std::end(buffer),
      value,
      std::chars_format::general);
  if (result.ec != std::errc{}) {
    throw std::runtime_error(
        "Mixture::FormatProbability: failed to format probability.");
  }
  return std::string(buffer, result.ptr);
}

void Mixture::ParseArgs(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange) {
  const std::vector<std::string> tokens =
      SplitTopLevelTerms(channelArgs);
  componentWeights.clear();
  componentChannels.clear();
  componentWeights.reserve(tokens.size() / 2);
  componentChannels.reserve(tokens.size() / 2);

  for (std::size_t tokenIndex = 0;
       tokenIndex < tokens.size();
       tokenIndex += 2) {
    componentWeights.push_back(
        ParsePositiveFloatingPoint(
            tokens.at(tokenIndex),
            "Mixture normalized component probability"));
    componentChannels.emplace_back(
        tokens.at(tokenIndex + 1),
        noiseRange);
  }
}

std::vector<Eigen::MatrixXcd> Mixture::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > 1.0) {
    throw std::invalid_argument(
        "Mixture::GenerateKrausOperators: common child WRST infidelity must lie in [0, 1].");
  }
  if (componentChannels.size() != componentWeights.size() ||
      componentChannels.size() < 2) {
    throw std::runtime_error(
        "Mixture::GenerateKrausOperators: channel components are not initialized.");
  }

  std::vector<Eigen::MatrixXcd> mixedKrausOperators;
  Eigen::Index dimension = 0;
  for (std::size_t componentIndex = 0;
       componentIndex < componentChannels.size();
       ++componentIndex) {
    const std::vector<Eigen::MatrixXcd> childKrausOperators =
        componentChannels[componentIndex]().GetKrausOperators(
            channelStrength,
            numQubits);
    if (childKrausOperators.empty()) {
      throw std::runtime_error(
          "Mixture::GenerateKrausOperators: a child channel returned no Kraus operators.");
    }

    const double achievedChildInfidelity =
        CalculateChannelInfidelity(childKrausOperators);
    const double childMetricTolerance =
        std::max(1e-10, channelStrength * 1e-3);
    if (!std::isfinite(achievedChildInfidelity) ||
        std::abs(achievedChildInfidelity - channelStrength) >
            childMetricTolerance) {
      throw std::runtime_error(
          "Mixture::GenerateKrausOperators: a child channel did not achieve the requested common WRST infidelity.");
    }

    const double scale =
        std::sqrt(componentWeights[componentIndex]);
    for (const Eigen::MatrixXcd& childKraus :
         childKrausOperators) {
      if (dimension == 0) {
        dimension = childKraus.rows();
      }
      if (childKraus.rows() != dimension ||
          childKraus.cols() != dimension ||
          !childKraus.allFinite()) {
        throw std::runtime_error(
            "Mixture::GenerateKrausOperators: child Kraus dimensions or entries are invalid.");
      }
      mixedKrausOperators.push_back(
          scale * childKraus);
    }
  }

  Eigen::MatrixXcd completeness =
      Eigen::MatrixXcd::Zero(dimension, dimension);
  for (const Eigen::MatrixXcd& krausOperator :
       mixedKrausOperators) {
    completeness +=
        krausOperator.adjoint() * krausOperator;
  }
  if (!completeness.isApprox(
          Eigen::MatrixXcd::Identity(dimension, dimension),
          1e-10)) {
    throw std::runtime_error(
        "Mixture::GenerateKrausOperators: combined Kraus representation is not trace preserving.");
  }
  return mixedKrausOperators;
}

std::unique_ptr<ChannelBase> Mixture::Clone() const {
  return std::make_unique<Mixture>(*this);
}
