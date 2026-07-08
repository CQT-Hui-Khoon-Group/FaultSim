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

#include <limits>

Noise::Noise(
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric)
    : noiseRange(noiseRange) {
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

  if (this->physicalMetric == "ChannelInfidelity(AVG)" && UseTwoQubitChannels()) {
    const auto [minNoiseParameter, maxNoiseParameter, resolution] = noiseRange;
    const auto noiseParameters = GenerateRange(minNoiseParameter, maxNoiseParameter, resolution);
    constexpr double tolerance = 1e-6;
    for (const auto& channel : channels) {
      for (const double noiseParameter : noiseParameters) {
        const double singleQubitInfidelity =
            channel().ResolveChannelInfidelity(noiseParameter, 1, this->physicalMetric);
        const double twoQubitInfidelity =
            channel().ResolveChannelInfidelity(noiseParameter, 2, this->physicalMetric);
        const double denominator = std::max({1.0, std::abs(singleQubitInfidelity), std::abs(twoQubitInfidelity)});
        if (std::abs(singleQubitInfidelity - twoQubitInfidelity) / denominator > tolerance) {
          throw std::invalid_argument(
              "Noise: PhysicalMetric ChannelInfidelity(AVG) is ambiguous for true two-qubit localized channels in " +
              noiseScheme + ". The 1q and 2q AVG-to-WRST mappings differ.");
        }
      }
    }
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

uint8_t Noise::GetDefaultChannelIndex() const {
  return 0;
}

bool Noise::RelativeChannelInfidelity() const {
  return localization().RelativeChannelInfidelity();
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
