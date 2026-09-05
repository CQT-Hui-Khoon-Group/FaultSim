////////////////////////////////////////////////////////////
/// @file Encoding.cpp
/// @brief Implementation for the dynamic encoding interface (Encoding class).
///
/// This source file contains the out-of-line definitions for the Encoding class
/// declared in Encoding.hpp. It wires encoding identifiers to concrete
/// implementations and provides metadata utilities and accessors.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Encoding.hpp"

#include <Simulation/Circuit/Circuit.hpp>

#include <stdexcept>

Encoding::Encoding(
    const std::string& encodingScheme,
    const std::string& simulatorIdentifier) {
  auto encodingIdentifier = ConstructEncodingIdentifier(encodingScheme);
  auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);

  if (encodingType == "RotatedSurfaceCode") {
    encodingBase = std::make_unique<RotatedSurfaceCode>(encodingArgs, simulatorIdentifier);
  } else if (encodingType == "SteaneCode") {
    encodingBase = std::make_unique<SteaneCode>(encodingArgs, simulatorIdentifier);
  } else if (encodingType == "FourTwoTwoCode") {
    encodingBase = std::make_unique<FourTwoTwoCode>(encodingArgs, simulatorIdentifier);
  } else if (encodingType == "RepetitionCode") {
    encodingBase = std::make_unique<RepetitionCode>(encodingArgs, simulatorIdentifier);
  } else if (encodingType == "CliNR") {
    encodingBase = std::make_unique<CliNR>(encodingArgs, simulatorIdentifier);
  } else if (encodingType == "None") {
    encodingBase = std::make_unique<None>(encodingArgs, simulatorIdentifier);
  }
  ////////////////////////////////////////////////////////////
  ///*************************************///
  ///  Add more encoding types as needed  ///
  ///*************************************///
  /// else if (decoderName == "OtherEncoding") {
  ///   encodingBase = std::make_unique<OtherEncoding>(encodingArgs);
  /// }
  ///************************************///
  ////////////////////////////////////////////////////////////
  else {
    throw std::invalid_argument(
        "The specified encoding '" + encodingIdentifier +
        "' has not been implemented or registered in the encoding factory. \n"
        "Please check src/Simulation/Encoding/ for the encoding implementation. And check \n"
        "src/Simulation/Encoding/Encoding.hpp to confirm the specified encoding is registered.\n");
  }
}

std::string Encoding::ConstructEncodingIdentifier(
    const std::string& encodingScheme,
    bool filesystemSafe) {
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
    const auto [numLogicalQubits, gateCount] =
        Circuit::GetLogicalQubitAndGateCount(circuitConfig);
    return CliNR::GetComponentEncodingSchemes(
        encodingArgs,
        numLogicalQubits,
        gateCount,
        noiseRange);
  } else {
    return { ConstructEncodingIdentifier(encodingScheme) };
  }
}

bool Encoding::CheckRejectionSupport(
    const std::string& encodingScheme) {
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

std::vector<std::vector<double>> Encoding::AggregateData(
    const std::string& parentEncodingScheme,
    const std::string& circuitConfig,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel) {
  const auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(parentEncodingScheme);
  if (encodingType == "CliNR") {
    return CliNR::AggregateData(
        encodingArgs,
        circuitConfig,
        componentResults,
        uncertaintyColumns,
        confidenceLevel);
  }
  if (componentResults.size() == 1) {
    return componentResults.begin()->second;
  }
  throw std::invalid_argument("Encoding::AggregateData: unknown encoding type: " + encodingType);
}

std::pair<std::string, std::unordered_map<std::string, std::unordered_map<std::string, double>>> Encoding::GetRelevantEncodingInfo(
    const std::vector<std::string>& encodingSchemes,
    const std::string& encodingAttribute) {
  std::string formattedEncodingAttribute;
  std::unordered_map<std::string, std::unordered_map<std::string, double>> relevantEncodingInfo;

  if (encodingAttribute == "Distance") {
    formattedEncodingAttribute = "Code Distance";
  } else if (encodingAttribute == "QubitCount") {
    formattedEncodingAttribute = "Qubit Count";
  }

  for (const auto& encodingScheme : encodingSchemes) {
    const auto encodingIdentifier = ConstructEncodingIdentifier(encodingScheme);
    const auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingIdentifier);

    std::string encodingIdentifierWithoutAttribute = encodingType;
    double extractedAttributeValue = 1;
    // Attribute extraction is not registered. Circuit context may be needed by future policies.

    // if (encodingType == "RotatedSurfaceCode") {
    //   std::tie(encodingIdentifierWithoutAttribute, extractedAttributeValue) = RotatedSurfaceCode::ExtractAttribute(encodingArgs, encodingAttribute);
    // } else if (encodingType == "SteaneCode") {
    //   std::tie(encodingIdentifierWithoutAttribute, extractedAttributeValue) = SteaneCode::ExtractAttribute(encodingArgs, encodingAttribute);
    // } else if (encodingType == "None") {
    //   std::tie(encodingIdentifierWithoutAttribute, extractedAttributeValue) = None::ExtractAttribute(encodingArgs, encodingAttribute);
    // } else {
    throw std::invalid_argument("Encoding::GetRelevantEncodingInfo - Encoding type does not implement ExtractAttribute: " + encodingType);
    
    relevantEncodingInfo[encodingIdentifierWithoutAttribute][encodingIdentifier] = extractedAttributeValue;
  }

  return std::make_pair(formattedEncodingAttribute, relevantEncodingInfo);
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

const EncodingBase& Encoding::operator()() const {
  if (!encodingBase) {
    throw std::runtime_error("Encoding is not initialized.");
  }
  return *encodingBase;
}
