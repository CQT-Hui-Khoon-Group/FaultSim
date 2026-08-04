////////////////////////////////////////////////////////////
/// @file Noise.cpp
/// @brief Implementation of the Noise class for applying noise to quantum error correction circuits.
///
/// This file contains the implementation of the Noise class methods, which manage various noise models
/// and apply them to quantum error correction circuits during simulation.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Noise.hpp"

#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Operations.hpp>

#include <limits>

Noise::Noise(
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const NoisePlacement noisePlacement)
    : noiseRange(noiseRange),
      noisePlacement(noisePlacement) {
  {
    const auto [metricRoot, metricArgs] = ParseParameterizedIdentifier(physicalMetric);
    if (metricRoot != "ChannelInfidelity") {
      throw std::invalid_argument(
          "Noise: physicalMetric must be ChannelInfidelity, ChannelInfidelity(WRST), or ChannelInfidelity(AVG).");
    }
    if (physicalMetric == "ChannelInfidelity" && metricArgs.empty()) {
      this->physicalMetric = "ChannelInfidelity(WRST)";
    } else if (physicalMetric == "ChannelInfidelity(WRST)" && metricArgs == "WRST") {
      this->physicalMetric = "ChannelInfidelity(WRST)";
    } else if (physicalMetric == "ChannelInfidelity(AVG)" && metricArgs == "AVG") {
      this->physicalMetric = "ChannelInfidelity(AVG)";
    } else {
      throw std::invalid_argument("Noise: unsupported physicalMetric: " + physicalMetric);
    }
  }

  // Parse as a configuration file
  std::filesystem::path configPath = NOISE_CONFIG_DIR / noiseScheme;
  if (std::filesystem::exists(configPath)) {
    noiseIdentifier = noiseScheme;
    ParseNoiseSchemeFile(configPath);
  } else {
    auto [channelScheme, localizationScheme] = ParseParameterizedIdentifier(noiseScheme, "[]");

    channelScheme = Channel::ConstructChannelIdentifier(channelScheme);
    localizationScheme = Localization::ConstructLocalizationIdentifier(localizationScheme);

    noiseIdentifier = channelScheme + "[" + localizationScheme + "]";

    localization = Localization(localizationScheme);
    channelLabels = {channelScheme};
    channels = {Channel(channelScheme, noiseRange)};
    channelLabelToIndex[channelScheme] = 0;
  }

}

std::string Noise::GetNoiseIdentifier(
    bool filesystemSafe) const {
  if (!filesystemSafe) {
    return noiseIdentifier;
  }
  return ConstructNoiseIdentifier(noiseIdentifier, true);
}

std::string Noise::GetPhysicalMetric(
    bool filesystemSafe) const {
  if (!filesystemSafe) {
    return physicalMetric;
  }
  return FilesystemPathSanitizer(physicalMetric);
}

std::string Noise::ConstructNoiseIdentifier(
    const std::string& noiseScheme,
    bool filesystemSafe) {
  std::string noiseIdentifier;

  std::filesystem::path configPath = NOISE_CONFIG_DIR / noiseScheme;
  if (std::filesystem::exists(configPath)) {
    noiseIdentifier = noiseScheme;
  } else {
    auto [channelName, localizationName] = ParseParameterizedIdentifier(noiseScheme, "[]");

    channelName = Channel::ConstructChannelIdentifier(channelName, filesystemSafe);
    localizationName = Localization::ConstructLocalizationIdentifier(localizationName, filesystemSafe);

    noiseIdentifier = channelName + "[" + localizationName + "]";
  }

  if (filesystemSafe) {
    noiseIdentifier = FilesystemPathSanitizer(noiseIdentifier);
  }
  return noiseIdentifier;
}

NoisePlacement Noise::GetConfiguredNoisePlacement() const {
  return noisePlacement;
}

NoisePlacement Noise::ResolveNoisePlacement(
    const std::string& operationType) const {
  if (SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.contains(operationType)) {
    return NoisePlacement::before;
  }
  if (SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.contains(operationType)) {
    return NoisePlacement::after;
  }
  return noisePlacement;
}

std::string Noise::GetNoisePlacementIdentifier() const {
  return ConstructNoisePlacementIdentifier(noisePlacement);
}

std::string Noise::ConstructNoisePlacementIdentifier(
    const NoisePlacement noisePlacement) {
  return NoisePlacementToString(noisePlacement);
}

void Noise::ParseNoiseSchemeFile(
    const std::filesystem::path& configPath) {
  localization = Localization("LocalizationFile(" + configPath.filename().string() + ")");

  const auto requiredChannelIdentifiers = localization().GetRequiredChannelIdentifiers();
  if (requiredChannelIdentifiers.empty()) {
    throw std::runtime_error("Noise::ParseNoiseSchemeFile: no physical channels were declared in " + configPath.string());
  }

  channelLabels.clear();
  channels.clear();
  channelLabelToIndex.clear();
  channelLabels.reserve(requiredChannelIdentifiers.size());
  channels.reserve(requiredChannelIdentifiers.size());
  for (const auto& channelIdentifier : requiredChannelIdentifiers) {
    if (channelLabelToIndex.contains(channelIdentifier)) {
      continue;
    }
    const std::uint8_t channelIndex = CheckedIntegerCast<std::uint8_t>(
        channels.size(),
        "Noise::ParseNoiseSchemeFile physical channel index");
    channelLabelToIndex[channelIdentifier] = channelIndex;
    channelLabels.push_back(channelIdentifier);
    try {
      channels.emplace_back(channelIdentifier, noiseRange);
    } catch (const std::exception&) {
      throw std::invalid_argument(
          "Noise::ParseNoiseSchemeFile: invalid channel '" + channelIdentifier +
          "' referenced by " + configPath.string() + ".");
    }
  }
}

const Channel& Noise::GetChannel(
    const std::size_t channelIndex) const {
  if (channelIndex >= channels.size()) {
    throw std::out_of_range("Noise::GetChannel: invalid channel index.");
  }
  return channels[channelIndex];
}

uint8_t Noise::GetChannelIndex(
    const std::string& channelIdentifier) const {
  if (!channelLabelToIndex.contains(channelIdentifier)) {
    throw std::out_of_range("Noise::GetChannelIndex: unknown channel identifier '" + channelIdentifier + "'.");
  }
  return channelLabelToIndex.at(channelIdentifier);
}

bool Noise::RelativePhysicalMetricValues() const {
  return localization().RelativePhysicalMetricValues();
}

bool Noise::UseTwoQubitChannels() const {
  return localization().UseTwoQubitChannels();
}

std::tuple<double, double, std::size_t> Noise::GetChannelInfidelityRange() const {
  return noiseRange;
}

std::size_t Noise::GetChannelCount() const {
  return channels.size();
}

bool Noise::ContainsNonunitaryEffects() const {
  for (const auto& channelLabel : channelLabels) {
    const auto [channelType, channelArgs] = ParseParameterizedIdentifier(channelLabel);
    (void)(channelArgs);
    if (!UNITARY_CHANNELS.contains(channelType)) {
      return true;
    }
  }
  return false;
}
