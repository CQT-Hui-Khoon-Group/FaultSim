////////////////////////////////////////////////////////////
/// @file Encoding.cpp
/// @brief Implementation for the dynamic encoding interface (Encoding class).
///
/// This source file contains the out-of-line definitions for the Encoding class
/// declared in Encoding.hpp. It wires encoding identifiers to concrete
/// implementations and provides metadata utilities and accessors.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Encoding.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Logging/Logging.hpp>

#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>

std::vector<std::string> Encoding::FilterSupportedDecoders(
    const EncodingBase& encoding,
    const std::vector<std::string>& decoderNames,
    bool warnUnsupported) {
  const auto& identifiers = encoding.GetSupportedDecoderIdentifiers();
  std::vector<std::string> supported;
  std::vector<std::string> unsupported;
  for (const auto& decoder : decoderNames) {
    const auto canonical = Decoding::ConstructDecoderIdentifier(decoder);
    const auto [family, argument] = ParseParameterizedIdentifier(canonical);
    if (identifiers.contains((family == "MWPM") ? family : canonical)) {
      supported.push_back(decoder);
    } else if (warnUnsupported && std::find(unsupported.begin(), unsupported.end(), decoder) == unsupported.end()) {
      unsupported.push_back(decoder);
    }
  }
  if (warnUnsupported && Verbose() && !unsupported.empty()) {
    std::cerr << "Warning: " << encoding.GetEncodingIdentifier() << " does not support: ";
    for (std::size_t i = 0; i < unsupported.size(); ++i) {
      if (i != 0) {
        std::cerr << ", ";
      }
      std::cerr << unsupported[i];
    }
    std::cerr << '\n';
    if (!supported.empty()) {
      std::cerr << "Continuing with: ";
      for (std::size_t i = 0; i < supported.size(); ++i) {
        if (i != 0) {
          std::cerr << ", ";
        }
        std::cerr << supported[i];
      }
      std::cerr << "\n\n";
    }
  }
  if (warnUnsupported && Verbose() && supported.empty()) {
    std::cerr << "No supported decoders remain; skipping this configuration.\n\n";
  }
  return supported;
}

Encoding::Encoding(const std::string& encodingScheme) {
  ConstructEncodingIdentifier(encodingScheme);
  auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);

  if (encodingType == "RotatedSurfaceCode") {
    encodingBase = std::make_unique<RotatedSurfaceCode>(encodingArgs);
  } else if (encodingType == "SteaneCode") {
    encodingBase = std::make_unique<SteaneCode>(encodingArgs);
  } else if (encodingType == "FourTwoTwoCode") {
    encodingBase = std::make_unique<FourTwoTwoCode>(encodingArgs);
  } else if (encodingType == "RepetitionCode") {
    encodingBase = std::make_unique<RepetitionCode>(encodingArgs);
  } else if (encodingType == "CliNR") {
    encodingBase = std::make_unique<CliNR>(encodingArgs);
  } else if (encodingType == "None") {
    encodingBase = std::make_unique<None>(encodingArgs);
  }
}

std::string Encoding::ConstructEncodingIdentifier(const std::string& encodingScheme, bool filesystemSafe) {
  auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);

  if (encodingType == "RotatedSurfaceCode") {
    encodingArgs = RotatedSurfaceCode::NormalizeArgumentFormat(encodingArgs);
  } else if (encodingType == "SteaneCode") {
    encodingArgs = SteaneCode::NormalizeArgumentFormat(encodingArgs);
  } else if (encodingType == "FourTwoTwoCode") {
    encodingArgs = FourTwoTwoCode::NormalizeArgumentFormat(encodingArgs);
  } else if (encodingType == "RepetitionCode") {
    encodingArgs = RepetitionCode::NormalizeArgumentFormat(encodingArgs);
  } else if (encodingType == "CliNR") {
    encodingArgs = CliNR::NormalizeArgumentFormat(encodingArgs);
  } else if (encodingType == "None") {
    encodingArgs = None::NormalizeArgumentFormat(encodingArgs);
  } else {
    throw std::invalid_argument("Encoding::ConstructEncodingIdentifier - Unknown encoding type: " + encodingType);
  }

  return ConstructParameterizedIdentifier(encodingType, encodingArgs, "()", filesystemSafe);
}

std::vector<std::string> Encoding::GetComponentEncodingSchemes(
    const std::string& encodingScheme,
    const std::string& circuitConfig,
    const std::tuple<double, double, std::size_t>& noiseRange) {
  const auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
  if (encodingType == "CliNR") {
    const auto [numLogicalQubits, gateCount] = Circuit::GetLogicalQubitAndGateCount(circuitConfig);
    return CliNR::GetComponentEncodingSchemes(encodingArgs, numLogicalQubits, gateCount, noiseRange);
  } else {
    return {ConstructEncodingIdentifier(encodingScheme)};
  }
}

bool Encoding::CheckRejectionSupport(const std::string& encodingScheme) {
  const auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
  (void)(encodingArgs);
  if (encodingType == "CliNR") {
    return CliNR::CheckRejectionSupport();
  }
  if (encodingType == "FourTwoTwoCode") {
    return FourTwoTwoCode::CheckRejectionSupport();
  }
  return false;
}

double Encoding::GetLargeFaultFidelity(const std::string& encodingScheme) {
  const auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
  (void)(encodingArgs);
  return (encodingType == "None" || encodingType == "CliNR") ? 0.0 : 0.5;
}

std::optional<std::pair<double, double>> Encoding::GetCoherentOnsetConstant(
    const std::string& encodingScheme,
    const std::string& localizationIdentifier) {
  static const std::map<std::pair<std::string, std::string>, std::pair<double, double>> constants = {
      {{"RepetitionCode", "GateLevel(0)"}, {2.28, 1.23}},
      {{"RepetitionCode", "GateLevel(1)"}, {4.76, 1.54}},
      {{"RepetitionCode", "CircuitLevel(0)"}, {6.73, 1.20}},
      {{"RepetitionCode", "CircuitLevel(1)"}, {8.23, 1.16}},
      {{"RotatedSurfaceCode", "GateLevel(0)"}, {4.78, 1.25}},
      {{"RotatedSurfaceCode", "GateLevel(1)"}, {2.22, 1.30}},
      {{"RotatedSurfaceCode", "CircuitLevel(0)"}, {12.8, 1.18}},
      {{"RotatedSurfaceCode", "CircuitLevel(1)"}, {6.82, 2.78}},
      {{"SteaneCode", "GateLevel(0)"}, {4.09, 1.16}},
      {{"SteaneCode", "GateLevel(1)"}, {1.79, 3.01}},
      {{"SteaneCode", "CircuitLevel(0)"}, {60.4, 1.15}},
      {{"SteaneCode", "CircuitLevel(1)"}, {55.9, 1.30}}};
  const auto [localizationType, localizationArgs] = ParseParameterizedIdentifier(localizationIdentifier);
  const std::string level = localizationArgs.substr(0, localizationArgs.find('|'));
  const auto constant =
      constants.find({ParseParameterizedIdentifier(encodingScheme).first, localizationType + "(" + level + ")"});
  if (constant == constants.end()) {
    return std::nullopt;
  }
  return constant->second;
}

std::function<double(std::size_t)> Encoding::GetAcceptancePredictor(
    const std::string& encodingScheme,
    const std::string& circuitConfig,
    const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount) {
  const auto [type, args] = ParseParameterizedIdentifier(ConstructEncodingIdentifier(encodingScheme));
  if (type == "CliNR") {
    return CliNR::GetAcceptancePredictor(args, circuitConfig, successesByFaultCount, trialsByFaultCount);
  }
  if (type == "FourTwoTwoCode") {
    return FourTwoTwoCode::GetAcceptancePredictor(args, circuitConfig, successesByFaultCount, trialsByFaultCount);
  }
  return [](std::size_t) { return 1.0; };
}

std::vector<std::vector<double>> Encoding::AggregateData(
    const std::string& parentEncodingScheme,
    const std::string& circuitConfig,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel) {
  const auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(parentEncodingScheme);
  if (encodingType == "CliNR") {
    return CliNR::AggregateData(encodingArgs, circuitConfig, componentResults, uncertaintyColumns, confidenceLevel);
  }
  if (componentResults.size() == 1) {
    return componentResults.begin()->second;
  }
  throw std::invalid_argument("Encoding::AggregateData: unknown encoding type: " + encodingType);
}

SweepFactorInfo Encoding::GetRelevantEncodingInfo(
    const std::vector<std::string>& encodingSchemes,
    const std::string& encodingAttribute) {
  if (encodingAttribute != "Distance") {
    throw std::invalid_argument(
        "Encoding::GetRelevantEncodingInfo: unsupported encoding sweep attribute '" + encodingAttribute +
        "'; only Distance is supported.");
  }
  std::unordered_map<std::string, std::unordered_map<std::string, double>> relevantEncodingInfo;

  for (const auto& encodingScheme : encodingSchemes) {
    const auto encodingIdentifier = ConstructEncodingIdentifier(encodingScheme);
    const auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingIdentifier);
    const Encoding encoding(encodingIdentifier);
    const auto& codeDistances = encoding().GetCodeDistances();
    if (codeDistances.empty()) {
      throw std::invalid_argument(
          "Encoding::GetRelevantEncodingInfo: encoding '" + encodingIdentifier + "' has no code distance.");
    }
    std::uint16_t distance = 0;
    for (const auto& [errorType, errorDistance] : codeDistances) {
      (void)errorType;
      distance = std::max(distance, errorDistance);
    }

    std::string family = encodingIdentifier;
    if (encodingType == "RotatedSurfaceCode") {
      family = encodingType;
    } else if (encodingType == "RepetitionCode") {
      // The normalized identifier drops a round count equal to the distance, so read the count as written.
      const std::vector<std::string> writtenFields =
          SplitStringEveryDelimiter(ParseParameterizedIdentifier(encodingScheme).second, '|');
      family = encodingType + "(" + encodingArgs.substr(0, 1);
      if (writtenFields.size() == 3) {
        family += "|" + std::to_string(ParsePositiveSize(writtenFields[2], "Encoding::GetRelevantEncodingInfo rounds"));
      }
      family += ")";
    }
    relevantEncodingInfo[family][encodingIdentifier] = static_cast<double>(distance);
  }

  return std::make_pair(std::string("Code Distance"), relevantEncodingInfo);
}

Encoding::Encoding(const Encoding& other) {
  encodingBase = nullptr;
  if (other.encodingBase) {
    encodingBase = other.encodingBase->Clone();
  }
}

Encoding& Encoding::operator=(const Encoding& other) {
  if (this != &other) {
    encodingBase.reset();
    if (other.encodingBase) {
      encodingBase = other.encodingBase->Clone();
    }
  }
  return *this;
}

EncodingBase& Encoding::operator()() {
  if (!encodingBase) {
    throw std::runtime_error("Encoding is not initialized.");
  }
  return *encodingBase;
}

FidelityPredictor Encoding::GetFidelityPredictor(const std::string& encodingScheme, const FidelityFitRequest& request) {
  const auto [type, args] = ParseParameterizedIdentifier(ConstructEncodingIdentifier(encodingScheme));
  if (type == "CliNR") {
    return CliNR::GetFidelityPredictor(args, request);
  }
  if (type == "None") {
    return None::GetFidelityPredictor(args, request);
  }
  if (type == "SteaneCode") {
    return SteaneCode::GetFidelityPredictor(args, request);
  }
  if (type == "RotatedSurfaceCode") {
    return RotatedSurfaceCode::GetFidelityPredictor(args, request);
  }
  if (type == "RepetitionCode") {
    return RepetitionCode::GetFidelityPredictor(args, request);
  }
  if (type == "FourTwoTwoCode") {
    return FourTwoTwoCode::GetFidelityPredictor(args, request);
  }
  throw std::invalid_argument("Encoding::GetFidelityPredictor: unsupported encoding: " + type);
}

bool Encoding::UsesBoundedStretchedModel(const std::string& encodingScheme) {
  const auto [type, args] = ParseParameterizedIdentifier(ConstructEncodingIdentifier(encodingScheme));
  (void)args;
  return (
      type == "None" || type == "CliNR" || type == "RepetitionCode" || type == "SteaneCode" ||
      type == "RotatedSurfaceCode");
}

bool Encoding::UsesSignedAcceptanceProjection(const std::string& encodingScheme) {
  const auto [type, args] = ParseParameterizedIdentifier(ConstructEncodingIdentifier(encodingScheme));
  (void)args;
  return (type == "CliNR");
}

const EncodingBase& Encoding::operator()() const {
  if (!encodingBase) {
    throw std::runtime_error("Encoding is not initialized.");
  }
  return *encodingBase;
}
