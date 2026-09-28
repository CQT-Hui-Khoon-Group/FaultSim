////////////////////////////////////////////////////////////
/// @file JointComposition.cpp
/// @brief Implements joint calibration of ordered quantum channels.
///
/// This file implements recursive identifier parsing, relative-WRST child
/// calibration, ordered channel construction, and direct final-metric solving
/// for @c JointComposition.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "JointComposition.hpp"

#include "ChannelCalculations.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <ranges>

JointComposition::JointComposition(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier(
              "JointComposition",
              NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  ParseArgs(
      NormalizeArgumentFormat(channelArgs),
      noiseRange);
}

std::string JointComposition::NormalizeArgumentFormat(
    const std::string& channelArgs) {
  const std::vector<std::string> tokens =
      SplitTopLevelTerms(RemoveWhitespace(channelArgs));
  if (tokens.size() < 4 ||
      tokens.size() % 2 != 0) {
    throw std::invalid_argument(
        "JointComposition::NormalizeArgumentFormat: expected at least two ratio/channel pairs.");
  }

  std::vector<double> ratios;
  std::vector<std::string> channelIdentifiers;
  ratios.reserve(tokens.size() / 2);
  channelIdentifiers.reserve(tokens.size() / 2);
  for (std::size_t tokenIndex = 0;
       tokenIndex < tokens.size();
       tokenIndex += 2) {
    ratios.push_back(
        ParsePositiveFloatingPoint(
            tokens[tokenIndex],
            "JointComposition component WRST-infidelity ratio"));
    if (tokens[tokenIndex + 1].empty()) {
      throw std::invalid_argument(
          "JointComposition::NormalizeArgumentFormat: child channel cannot be empty.");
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
          "JointComposition::NormalizeArgumentFormat: unsupported child channel '" +
          tokens[tokenIndex + 1] + "'.");
    }
    channelIdentifiers.push_back(canonicalChannel);
  }

  const double minimumRatio =
      *std::min_element(
          ratios.begin(),
          ratios.end());
  if (!std::isfinite(minimumRatio) ||
      minimumRatio <= 0.0) {
    throw std::invalid_argument(
        "JointComposition::NormalizeArgumentFormat: component ratios have an invalid minimum.");
  }

  std::string canonicalArgs;
  for (std::size_t componentIndex = 0;
       componentIndex < ratios.size();
       ++componentIndex) {
    double normalizedRatio =
        ratios[componentIndex] / minimumRatio;
    if (!std::isfinite(normalizedRatio) ||
        normalizedRatio < 1.0) {
      throw std::invalid_argument(
          "JointComposition::NormalizeArgumentFormat: normalized ratio is invalid.");
    }

    const double nearestInteger =
        std::round(normalizedRatio);
    const double snapTolerance =
        1e-12 *
        std::max(1.0, std::abs(normalizedRatio));
    if (std::abs(
            normalizedRatio - nearestInteger) <=
        snapTolerance) {
      normalizedRatio = nearestInteger;
    }
    if (ratios[componentIndex] == minimumRatio) {
      normalizedRatio = 1.0;
    }

    if (!canonicalArgs.empty()) {
      canonicalArgs += "|";
    }
    canonicalArgs +=
        FormatRatio(normalizedRatio) + "|" +
        channelIdentifiers[componentIndex];
  }
  return canonicalArgs;
}

bool JointComposition::IsUnitary() const {
  return componentChannels.size() >= 2 &&
      std::ranges::all_of(
          componentChannels,
          [](const Channel& channel) {
            return channel().IsUnitary();
          });
}

std::unique_ptr<ChannelBase> JointComposition::Clone() const {
  return std::make_unique<JointComposition>(*this);
}

double JointComposition::ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "JointComposition::ComputeChannelStrengthAtTargetInfidelity: target infidelity must be in [0, 1].");
  }

  const double allowedError =
      std::max(1e-10, targetInfidelity * 1e-3);
  return SolveMonotoneChannelMetric(
      targetInfidelity,
      GetMaximumLatentStrength(),
      allowedError,
      [&](double latentStrength)
          -> std::optional<double> {
        try {
          return CalculateChannelInfidelity(
              GenerateKrausOperators(
                  latentStrength,
                  numQubits));
        } catch (const std::exception&) {
          return std::nullopt;
        }
      },
      "JointComposition::ComputeChannelStrengthAtTargetInfidelity for " +
          GetChannelIdentifier() + " on " +
          std::to_string(numQubits) + " qubits");
}

double JointComposition::ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (!std::isfinite(targetInfidelity) ||
      targetInfidelity < 0.0 ||
      targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "JointComposition::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity must be in [0, 1].");
  }

  const double allowedError =
      std::max(1e-10, targetInfidelity * 1e-3);
  return SolveMonotoneChannelMetric(
      targetInfidelity,
      GetMaximumLatentStrength(),
      allowedError,
      [&](double latentStrength)
          -> std::optional<double> {
        try {
          return CalculateAverageChannelInfidelity(
              GenerateKrausOperators(
                  latentStrength,
                  numQubits));
        } catch (const std::exception&) {
          return std::nullopt;
        }
      },
      "JointComposition::ComputeChannelStrengthAtTargetAverageInfidelity for " +
          GetChannelIdentifier() + " on " +
          std::to_string(numQubits) + " qubits");
}

std::vector<std::string> JointComposition::SplitTopLevelTerms(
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
            "JointComposition::SplitTopLevelTerms: unmatched closing parenthesis.");
      }
      --parenthesisDepth;
    } else if (character == '[') {
      ++bracketDepth;
    } else if (character == ']') {
      if (bracketDepth == 0) {
        throw std::invalid_argument(
            "JointComposition::SplitTopLevelTerms: unmatched closing bracket.");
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
        "JointComposition::SplitTopLevelTerms: unclosed nested channel delimiter.");
  }
  tokens.push_back(currentToken);
  return tokens;
}

std::string JointComposition::FormatRatio(
    double value) {
  char buffer[128];
  const auto result = std::to_chars(
      std::begin(buffer),
      std::end(buffer),
      value,
      std::chars_format::general);
  if (result.ec != std::errc{}) {
    throw std::runtime_error(
        "JointComposition::FormatRatio: failed to format ratio.");
  }
  return std::string(buffer, result.ptr);
}

void JointComposition::ParseArgs(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange) {
  const std::vector<std::string> tokens =
      SplitTopLevelTerms(channelArgs);
  componentRatios.clear();
  componentChannels.clear();
  componentRatios.reserve(tokens.size() / 2);
  componentChannels.reserve(tokens.size() / 2);

  for (std::size_t tokenIndex = 0;
       tokenIndex < tokens.size();
       tokenIndex += 2) {
    componentRatios.push_back(
        ParsePositiveFloatingPoint(
            tokens.at(tokenIndex),
            "JointComposition normalized component ratio"));
    componentChannels.emplace_back(
        tokens.at(tokenIndex + 1),
        noiseRange);
  }
}

double JointComposition::GetMaximumLatentStrength() const {
  if (componentRatios.size() < 2) {
    throw std::runtime_error(
        "JointComposition::GetMaximumLatentStrength: channel components are not initialized.");
  }
  const double maximumRatio =
      *std::max_element(
          componentRatios.begin(),
          componentRatios.end());
  if (!std::isfinite(maximumRatio) ||
      maximumRatio <= 0.0) {
    throw std::runtime_error(
        "JointComposition::GetMaximumLatentStrength: maximum component ratio is invalid.");
  }
  return 1.0 / maximumRatio;
}

std::vector<Eigen::MatrixXcd> JointComposition::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  const double maximumLatentStrength =
      GetMaximumLatentStrength();
  const double strengthTolerance =
      64.0 * std::numeric_limits<double>::epsilon() *
      std::max(1.0, maximumLatentStrength);
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength >
          maximumLatentStrength + strengthTolerance) {
    throw std::invalid_argument(
        "JointComposition::GenerateKrausOperators: latent strength is outside the ratio-constrained interval.");
  }
  if (numQubits == 0) {
    throw std::invalid_argument(
        "JointComposition::GenerateKrausOperators: channel arity must be positive.");
  }
  if (componentChannels.size() != componentRatios.size() ||
      componentChannels.size() < 2) {
    throw std::runtime_error(
        "JointComposition::GenerateKrausOperators: channel components are not initialized.");
  }

  const double boundedStrength =
      std::min(channelStrength, maximumLatentStrength);
  std::vector<std::vector<Eigen::MatrixXcd>> childKrausSets;
  childKrausSets.reserve(componentChannels.size());
  Eigen::Index operatorDimension = 0;

  for (std::size_t componentIndex = 0;
       componentIndex < componentChannels.size();
       ++componentIndex) {
    const double childTarget =
        std::min(
            1.0,
            componentRatios[componentIndex] *
                boundedStrength);
    std::vector<Eigen::MatrixXcd> childKraus =
        componentChannels[componentIndex]().GetKrausOperators(
            childTarget,
            numQubits);
    if (childKraus.empty()) {
      throw std::runtime_error(
          "JointComposition::GenerateKrausOperators: a child channel returned no Kraus operators.");
    }

    const double achievedChildInfidelity =
        CalculateChannelInfidelity(childKraus);
    const double childMetricTolerance =
        std::max(1e-10, childTarget * 1e-3);
    if (!std::isfinite(achievedChildInfidelity) ||
        std::abs(
            achievedChildInfidelity - childTarget) >
            childMetricTolerance) {
      throw std::runtime_error(
          "JointComposition::GenerateKrausOperators: a child channel did not achieve its requested WRST-infidelity ratio.");
    }

    if (operatorDimension == 0) {
      operatorDimension =
          childKraus.front().rows();
    }
    Eigen::MatrixXcd childCompleteness =
        Eigen::MatrixXcd::Zero(
            operatorDimension,
            operatorDimension);
    for (const Eigen::MatrixXcd& krausOperator :
         childKraus) {
      if (krausOperator.rows() != operatorDimension ||
          krausOperator.cols() != operatorDimension ||
          !krausOperator.allFinite()) {
        throw std::runtime_error(
            "JointComposition::GenerateKrausOperators: child Kraus dimensions or entries are invalid.");
      }
      childCompleteness +=
          krausOperator.adjoint() * krausOperator;
    }
    if (!childCompleteness.isApprox(
            Eigen::MatrixXcd::Identity(
                operatorDimension,
                operatorDimension),
            1e-10)) {
      throw std::runtime_error(
          "JointComposition::GenerateKrausOperators: a child Kraus representation is not trace preserving.");
    }
    childKrausSets.push_back(
        std::move(childKraus));
  }

  std::vector<Eigen::MatrixXcd> composedKrausOperators;
  if (IsUnitary()) {
    Eigen::MatrixXcd composedUnitary =
        Eigen::MatrixXcd::Identity(
            operatorDimension,
            operatorDimension);
    for (const auto& childKraus : childKrausSets) {
      if (childKraus.size() != 1) {
        throw std::runtime_error(
            "JointComposition::GenerateKrausOperators: a unitary child did not provide exactly one Kraus operator.");
      }
      composedUnitary *= childKraus.front();
    }
    const Eigen::MatrixXcd unitaryCompleteness =
        composedUnitary.adjoint() * composedUnitary;
    if (!unitaryCompleteness.isApprox(
            Eigen::MatrixXcd::Identity(
                operatorDimension,
                operatorDimension),
            1e-10)) {
      throw std::runtime_error(
          "JointComposition::GenerateKrausOperators: completed unitary product is not unitary.");
    }
    composedKrausOperators.push_back(
        std::move(composedUnitary));
  } else {
    const Eigen::Index ptmDimension =
        operatorDimension * operatorDimension;
    Eigen::MatrixXd composedPtm =
        Eigen::MatrixXd::Identity(
            ptmDimension,
            ptmDimension);
    for (const auto& childKraus : childKrausSets) {
      const Eigen::MatrixXd childPtm =
          ComputePauliTransferMatrix(childKraus);
      if (childPtm.rows() != ptmDimension ||
          childPtm.cols() != ptmDimension ||
          !childPtm.allFinite()) {
        throw std::runtime_error(
            "JointComposition::GenerateKrausOperators: child PTM dimensions or entries are invalid.");
      }
      composedPtm *= childPtm;
    }
    if (!composedPtm.allFinite()) {
      throw std::runtime_error(
          "JointComposition::GenerateKrausOperators: completed PTM contains nonfinite entries.");
    }
    composedKrausOperators =
        ConstructKrausFromChoi(
            ConstructChoiFromPTM(composedPtm));
  }

  Eigen::MatrixXcd completeness =
      Eigen::MatrixXcd::Zero(
          operatorDimension,
          operatorDimension);
  for (const Eigen::MatrixXcd& krausOperator :
       composedKrausOperators) {
    if (krausOperator.rows() != operatorDimension ||
        krausOperator.cols() != operatorDimension ||
        !krausOperator.allFinite()) {
      throw std::runtime_error(
          "JointComposition::GenerateKrausOperators: completed Kraus dimensions or entries are invalid.");
    }
    completeness +=
        krausOperator.adjoint() * krausOperator;
  }
  if (!completeness.isApprox(
          Eigen::MatrixXcd::Identity(
              operatorDimension,
              operatorDimension),
          1e-10)) {
    throw std::runtime_error(
        "JointComposition::GenerateKrausOperators: completed Kraus representation is not trace preserving.");
  }
  return composedKrausOperators;
}
