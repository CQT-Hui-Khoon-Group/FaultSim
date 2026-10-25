////////////////////////////////////////////////////////////
/// @file Noise.cpp
/// @brief Channel registry, localization construction, and operation-placement policies.
///
/// Resolves noise identifiers and exposes channel and localization metadata to circuit execution.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Noise.hpp"

#include <Simulation/Noise/Localization/LocalizationFile.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Operations.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

bool IsFiniteApproximationTolerance(double value) {
  constexpr std::uint64_t exponentMask = 0x7ff0000000000000ULL;
  return (std::bit_cast<std::uint64_t>(value) & exponentMask) != exponentMask;
}

Noise::Noise(
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance)
    : noiseRange(noiseRange),
      noisePlacement(noisePlacement),
      decompositionApproximationTolerance(decompositionApproximationTolerance) {
  if (!IsFiniteApproximationTolerance(decompositionApproximationTolerance) ||
      decompositionApproximationTolerance < 0.0 || decompositionApproximationTolerance > 1.0) {
    throw std::invalid_argument("Noise: decomposition approximation tolerance must be finite and in [0, 1].");
  }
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

  std::filesystem::path configPath = NOISE_CONFIG_DIR / noiseScheme;
  const bool fileDriven = std::filesystem::exists(configPath);
  if (fileDriven) {
    noiseIdentifier = noiseScheme;
    ParseNoiseSchemeFile(configPath);
  } else {
    auto [channelScheme, localizationScheme] = ParseParameterizedIdentifier(noiseScheme, "[]");

    channelScheme = Channel::ConstructChannelIdentifier(channelScheme);
    localizationScheme = Localization::ConstructLocalizationIdentifier(localizationScheme);

    noiseIdentifier = channelScheme + "[" + localizationScheme + "]";

    localization = Localization(localizationScheme);
    channelLabels = {channelScheme};
    channels.emplace_back(channelScheme, noiseRange, this->physicalMetric);
    channelLabelToIndex[channelScheme] = 0;
  }
  loadedNoiseCacheIdentifier = noiseIdentifier;
  if (fileDriven) {
    loadedNoiseCacheIdentifier +=
        "__" + static_cast<const LocalizationFile&>(localization()).GetConfigurationFingerprint();
  }
  if (decompositionApproximationTolerance != 0.0) {
    loadedNoiseCacheIdentifier +=
        "__DecompositionApproximationTolerance_" + std::to_string(QuantizeDouble(decompositionApproximationTolerance));
  }
  localization().RegisterChannelCacheDependencies(*this);
}

std::string Noise::GetNoiseIdentifier(bool filesystemSafe) const {
  if (!filesystemSafe) {
    return noiseIdentifier;
  }
  return FilesystemPathSanitizer(noiseIdentifier);
}

double Noise::GetDecompositionApproximationTolerance() const {
  return decompositionApproximationTolerance;
}

std::string Noise::GetNoiseCacheIdentifier(const bool filesystemSafe) const {
  return filesystemSafe ? FilesystemPathSanitizer(loadedNoiseCacheIdentifier) : loadedNoiseCacheIdentifier;
}

std::string Noise::ConstructNoiseCacheIdentifier(
    const std::string& noiseScheme,
    const double approximationTolerance,
    const bool filesystemSafe) {
  if (!IsFiniteApproximationTolerance(approximationTolerance) || approximationTolerance < 0.0 ||
      approximationTolerance > 1.0) {
    throw std::invalid_argument(
        "Noise::ConstructNoiseCacheIdentifier: approximation tolerance must be finite and in [0, 1].");
  }
  std::string identifier = ConstructNoiseIdentifier(noiseScheme, false);
  const auto configPath = NOISE_CONFIG_DIR / noiseScheme;
  if (std::filesystem::is_regular_file(configPath)) {
    identifier += "__" + LocalizationFile(noiseScheme).GetConfigurationFingerprint();
  }
  if (approximationTolerance != 0.0) {
    identifier += "__DecompositionApproximationTolerance_" + std::to_string(QuantizeDouble(approximationTolerance));
  }
  return filesystemSafe ? FilesystemPathSanitizer(identifier) : identifier;
}

std::string Noise::GetPhysicalMetric(bool filesystemSafe) const {
  if (!filesystemSafe) {
    return physicalMetric;
  }
  return FilesystemPathSanitizer(physicalMetric);
}

std::string Noise::ConstructNoiseIdentifier(const std::string& noiseScheme, bool filesystemSafe) {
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

NoisePlacement Noise::ResolveNoisePlacement(const std::string& operationType) const {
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

std::string Noise::ConstructNoisePlacementIdentifier(const NoisePlacement noisePlacement) {
  return NoisePlacementToString(noisePlacement);
}

void Noise::ParseNoiseSchemeFile(const std::filesystem::path& configPath) {
  localization = Localization("LocalizationFile(" + configPath.filename().string() + ")");

  const auto requiredChannelIdentifiers = localization().GetRequiredChannelIdentifiers();
  if (requiredChannelIdentifiers.empty()) {
    throw std::runtime_error(
        "Noise::ParseNoiseSchemeFile: no physical channels were declared in " + configPath.string());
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
    const std::uint8_t channelIndex =
        CheckedIntegerCast<std::uint8_t>(channels.size(), "Noise::ParseNoiseSchemeFile physical channel index");
    channelLabelToIndex[channelIdentifier] = channelIndex;
    channelLabels.push_back(channelIdentifier);
    try {
      channels.emplace_back(channelIdentifier, noiseRange, physicalMetric);
    } catch (const std::exception&) {
      throw std::invalid_argument(
          "Noise::ParseNoiseSchemeFile: invalid channel '" + channelIdentifier + "' referenced by " +
          configPath.string() + ".");
    }
  }
}

const Channel& Noise::GetChannel(const std::size_t channelIndex) const {
  if (channelIndex >= channels.size()) {
    throw std::out_of_range("Noise::GetChannel: invalid channel index.");
  }
  return channels[channelIndex];
}

uint8_t Noise::GetChannelIndex(const std::string& channelIdentifier) const {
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

void Noise::SetChannelInfidelityRange(const std::tuple<double, double, std::size_t>& range) {
  noiseRange = range;
}

std::size_t Noise::GetChannelCount() const {
  return channels.size();
}

bool Noise::FaultMapIsDiagonal(double channelInfidelity) const {
  if (channels.empty() || !std::isfinite(channelInfidelity) || !(channelInfidelity > 0.0)) {
    return false;
  }
  try {
    for (const auto& channel : channels) {
      for (std::size_t qubits = 1; qubits <= (UseTwoQubitChannels() ? 2 : 1); ++qubits) {
        for (const auto& kraus : channel().GetKrausOperators(channelInfidelity, qubits)) {
          for (Eigen::Index row = 0; row < kraus.rows(); ++row) {
            for (Eigen::Index column = 0; column < kraus.cols(); ++column) {
              if (row != column && std::abs(kraus(row, column)) > 1e-12) {
                return false;
              }
            }
          }
        }
      }
    }
  } catch (const std::exception&) {
    return false;
  }
  return true;
}

bool Noise::ContainsNonunitaryEffects() const {
  for (const auto& channel : channels) {
    if (!channel().IsUnitary()) {
      return true;
    }
  }
  return false;
}
