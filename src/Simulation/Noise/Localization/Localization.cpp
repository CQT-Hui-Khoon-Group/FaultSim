////////////////////////////////////////////////////////////
/// @file Localization.cpp
/// @brief Implementation of the Localization class for dynamic noise localization strategies.
///
/// This file contains the implementation of the Localization class methods,
/// which provides a dynamic interface for managing noise localization strategies
/// in FaultSim simulations.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Localization.hpp"

Localization::Localization(
    const std::string& localizationScheme) {
  auto localizationIdentifier = ConstructLocalizationIdentifier(localizationScheme);
  auto [localizationType, localizationArgs] = ParseParameterizedIdentifier(localizationIdentifier);

  if (localizationType == "CircuitLevel") {
    localizationBase = std::make_unique<CircuitLevel>(localizationArgs);
  } else if (localizationType == "GateLevel") {
    localizationBase = std::make_unique<GateLevel>(localizationArgs);
  } else if (localizationType == "CodeCapacity") {
    localizationBase = std::make_unique<CodeCapacity>(localizationArgs);
  } else if (localizationType == "Phenomenological") {
    localizationBase = std::make_unique<Phenomenological>(localizationArgs);
  } else if (localizationType == "LocalizationFile") {
    localizationBase = std::make_unique<LocalizationFile>(localizationArgs);
  }
  ////////////////////////////////////////////////////////////
  ///*************************************///
  /// Add more localization types here    ///
  ///*************************************///
  /// else if (localizationName == "OtherLocalization") {
  ///   localizationBase = std::make_unique<OtherLocalization>(localizationName, localizationArgs);
  /// }
  ///*************************************///
  ////////////////////////////////////////////////////////////
  else {
    throw std::invalid_argument(
        "The specified localization '" + localizationScheme +
        "' is not implemented.\n"
        "Please check the file src/Simulation/Noise/Localization/Localization.hpp to ensure\n"
        "the specified localization is registered.\n");
  }
}

std::string Localization::ConstructLocalizationIdentifier(
    const std::string& localizationScheme,
    bool filesystemSafe) {
  const std::string effectiveScheme = localizationScheme.empty() ? std::string("CircuitLevel") : localizationScheme;
  auto [localizationName, localizationArgs] = ParseParameterizedIdentifier(effectiveScheme);
  std::string localizationIdentifier = localizationName;

  // Normalize/format localization scheme args
  if (localizationName == "CircuitLevel") {
    localizationArgs = CircuitLevel::NormalizeArgumentFormat(localizationArgs);
  } else if (localizationName == "GateLevel") {
    localizationArgs = GateLevel::NormalizeArgumentFormat(localizationArgs);
  } else if (localizationName == "CodeCapacity") {
    localizationArgs = CodeCapacity::NormalizeArgumentFormat(localizationArgs);
  } else if (localizationName == "Phenomenological") {
    localizationArgs = Phenomenological::NormalizeArgumentFormat(localizationArgs);
  } else if (localizationName == "LocalizationFile") {
    localizationArgs = LocalizationFile::NormalizeArgumentFormat(localizationArgs);
  }

  return ConstructParameterizedIdentifier(localizationIdentifier, localizationArgs, "()", filesystemSafe);
}

Localization::Localization(const Localization& other) {
  localizationBase = nullptr;
  if (other.localizationBase) {
    localizationBase = other.localizationBase->Clone();
  }
}

Localization& Localization::operator=(const Localization& other) {
  if (this != &other) {
    localizationBase.reset();
    if (other.localizationBase) {
      localizationBase = other.localizationBase->Clone();
    }
  }
  return *this;
}

LocalizationBase& Localization::operator()() {
  if (!localizationBase) {
    throw std::runtime_error("Localization is not initialized.");
  }
  return *localizationBase;
}

const LocalizationBase& Localization::operator()() const {
  if (!localizationBase) {
    throw std::runtime_error("Localization is not initialized.");
  }
  return *localizationBase;
}
