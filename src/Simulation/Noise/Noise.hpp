////////////////////////////////////////////////////////////
/// @file Noise.hpp
/// @brief Defines the composed channel registry and localization policy used by simulations.
///
/// The `Noise` class owns the configured channel registry, localization policy, physical-metric
/// range, placement policy, and canonical identifiers consumed by circuit simulation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NOISE_HPP
#define NOISE_HPP

#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Utility/Types.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Channel/Channel.hpp"
#include "Localization/Localization.hpp"

////////////////////////////////////////////////////////////
/// Default directory for noise configuration files.
////////////////////////////////////////////////////////////
inline std::filesystem::path NOISE_CONFIG_DIR = "Configs/Noise/";

////////////////////////////////////////////////////////////
/// @class Noise
/// @brief Owns a configured set of channels and their circuit-localization policy.
///
/// The `Noise` class resolves channel and localization specifications into the objects and
/// metadata needed by circuit execution. The localization implementation tracks the active
/// physical-metric value; this facade owns its configured range and operation-placement policy.
////////////////////////////////////////////////////////////
class Noise {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a Noise object with the specified noise scheme.
    ///
    /// Loads an existing file beneath NOISE_CONFIG_DIR, or parses an inline
    /// channel/localization specification. Inline channels are constructed directly in
    /// this object's owned registry, without cloning an intermediate Channel.
    ///
    /// @param noiseScheme A string representing the noise model.
    /// @param noiseRange A tuple containing the min, max, and resolution of the configured noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param noisePlacement Placement used for ordinary operations; reset and measurement rules override it.
    /// @param decompositionApproximationTolerance Relative PTM allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    /// @throws std::invalid_argument If the approximation tolerance is outside `[0, 1]` or nonfinite.
    ////////////////////////////////////////////////////////////
    Noise(
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric = "ChannelInfidelity(WRST)",
        NoisePlacement noisePlacement = NoisePlacement::after,
        double decompositionApproximationTolerance = 0.0);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the identifier for the noise scheme.
    ///
    /// This function returns a string representing the type of noise
    /// applied to the circuit.
    ///
    /// @param filesystemSafe Whether to escape characters that are unsafe in filenames.
    /// @return A string representing the noise scheme identifier.
    ////////////////////////////////////////////////////////////
    std::string GetNoiseIdentifier(bool filesystemSafe = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the configured decomposition approximation tolerance.
    ///
    /// @return Relative PTM approximation allowance in `[0, 1]`.
    ////////////////////////////////////////////////////////////
    double GetDecompositionApproximationTolerance() const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the cache identity for this noise configuration.
    ///
    /// Includes the fingerprint captured from the loaded localization rules and options.
    /// A positive decomposition tolerance adds a quantized suffix, separating
    /// cache and result paths for different configurations and tolerances.
    ///
    /// @param filesystemSafe Whether to sanitize the returned identifier.
    /// @return Cache-specific noise identifier.
    ////////////////////////////////////////////////////////////
    std::string GetNoiseCacheIdentifier(bool filesystemSafe = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a cache-specific noise identifier.
    ///
    /// File-driven schemes are parsed to include their configuration fingerprint.
    ///
    /// @param noiseScheme Noise scheme or configuration-file label.
    /// @param approximationTolerance Relative PTM approximation allowance.
    /// @param filesystemSafe Whether to sanitize the returned identifier.
    /// @return Canonical cache-specific identifier.
    /// @throws std::invalid_argument If @p approximationTolerance is outside `[0, 1]` or nonfinite.
    ////////////////////////////////////////////////////////////
    static std::string ConstructNoiseCacheIdentifier(
        const std::string& noiseScheme,
        double approximationTolerance,
        bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the configured physical metric identifier.
    ///
    /// @param filesystemSafe Whether to sanitize the identifier for a path segment.
    /// @return Canonical physical metric identifier.
    ////////////////////////////////////////////////////////////
    std::string GetPhysicalMetric(bool filesystemSafe = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a unique identifier string for a given noise channel or scheme.
    ///
    /// Converts a noise name or configuration into a standardized identifier string used for
    /// file naming, directory structure, and plotting. The returned identifier is unique for each
    /// noise scheme and consistent across the simulation pipeline.
    ///
    /// @param noiseScheme Name or configuration of the noise scheme.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Unique noise identifier string.
    ////////////////////////////////////////////////////////////
    static std::string ConstructNoiseIdentifier(const std::string& noiseScheme, bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured placement for ordinary operations.
    ///
    /// @return Configured ordinary-operation noise placement.
    ////////////////////////////////////////////////////////////
    NoisePlacement GetConfiguredNoisePlacement() const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves placement for a concrete operation.
    ///
    /// Registered single-qubit measurement primitives resolve to @c before and reset primitives
    /// resolve to @c after; every other operation uses the configured placement.
    ///
    /// @param operationType Operation label to classify.
    /// @return Effective noise placement for the operation.
    ////////////////////////////////////////////////////////////
    NoisePlacement ResolveNoisePlacement(const std::string& operationType) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the canonical placement identifier for this noise object.
    ///
    /// @return @c Before or @c After.
    ////////////////////////////////////////////////////////////
    std::string GetNoisePlacementIdentifier() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the canonical identifier for a placement value.
    ///
    /// @param noisePlacement Placement to format.
    /// @return @c Before or @c After.
    /// @throws std::invalid_argument If @p noisePlacement is not a supported enumerator.
    ////////////////////////////////////////////////////////////
    static std::string ConstructNoisePlacementIdentifier(NoisePlacement noisePlacement);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the channel associated with a registry index.
    ///
    /// @param channelIndex Index into the unified channel registry.
    /// @return Const reference to the requested channel.
    ////////////////////////////////////////////////////////////
    const Channel& GetChannel(std::size_t channelIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the registry index for a channel identifier.
    ///
    /// @param channelIdentifier The normalized channel identifier.
    /// @return The registry index for the requested channel.
    ////////////////////////////////////////////////////////////
    uint8_t GetChannelIndex(const std::string& channelIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates whether configured per-location physical-metric values are multipliers.
    ///
    /// @return True if configured per-location values scale the global physical metric.
    ////////////////////////////////////////////////////////////
    bool RelativePhysicalMetricValues() const;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates whether two-qubit channels are enabled.
    ///
    /// @return True if two-qubit channels are enabled.
    ////////////////////////////////////////////////////////////
    bool UseTwoQubitChannels() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured noise-parameter range used across the noise object.
    ///
    /// The method name is historical; the returned tuple is in the configured
    /// physical metric, which can differ from WRST channel infidelity.
    ///
    /// @return The configured noise-parameter range tuple.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, std::size_t> GetChannelInfidelityRange() const;

    ////////////////////////////////////////////////////////////
    /// @brief Replaces the configured noise-parameter range (e.g. to drop unreachable target points).
    ///
    /// @param range Minimum, maximum and resolution in the configured physical metric.
    ////////////////////////////////////////////////////////////
    void SetChannelInfidelityRange(const std::tuple<double, double, std::size_t>& range);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of channels in the registry.
    ///
    /// @return Number of configured channels.
    ////////////////////////////////////////////////////////////
    std::size_t GetChannelCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Tests whether any registered channel is not a unitary family.
    ///
    /// Uses each channel's IsUnitary declaration, including ordered compositions.
    /// The result is independent of numerical testing at the current strength.
    ///
    /// @return True if any registered channel is not unitary.
    ////////////////////////////////////////////////////////////
    bool ContainsNonunitaryEffects() const;

    ////////////////////////////////////////////////////////////
    /// @brief Tests whether every Kraus operator of every channel is diagonal (dephasing-type map).
    ///
    /// Checks single-qubit channels and, when enabled, two-qubit channels to within 1e-12
    /// off-diagonal magnitude. Pass a strength the experiment already uses so cached Kraus
    /// operators are reused.
    ///
    /// @param channelInfidelity Positive channel infidelity at which to evaluate the operators.
    /// @return True if all operators are diagonal; false for no channels, a nonpositive strength or
    ///         a channel whose operators cannot be evaluated.
    ////////////////////////////////////////////////////////////
    bool FaultMapIsDiagonal(double channelInfidelity) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Parses the noise scheme from a configuration file.
    ///
    /// This function reads a noise configuration file and sets up the
    /// noise model based on the contents of the file, initializing the
    /// appropriate noise channel and localization schemes.
    ///
    /// @param configPath Configuration path whose filename is loaded relative to NOISE_CONFIG_DIR.
    /// @throws std::runtime_error If the configuration file cannot be opened.
    ////////////////////////////////////////////////////////////
    void ParseNoiseSchemeFile(const std::filesystem::path& configPath);

    ////////////////////////////////////////////////////////////
    /// Identifier for the noise scheme.
    ////////////////////////////////////////////////////////////
    std::string noiseIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Configuration identity captured from the loaded localization rules.
    ////////////////////////////////////////////////////////////
    std::string loadedNoiseCacheIdentifier;

    ////////////////////////////////////////////////////////////
    /// Unified registry of channel identifiers.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> channelLabels;

    ////////////////////////////////////////////////////////////
    /// Unified registry of channel implementations.
    ////////////////////////////////////////////////////////////
    std::vector<Channel> channels;

    ////////////////////////////////////////////////////////////
    /// Mapping from channel identifier to registry index.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, uint8_t> channelLabelToIndex;

    ////////////////////////////////////////////////////////////
    /// Common range and resolution of configured physical noise parameters.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, std::size_t> noiseRange;

    ////////////////////////////////////////////////////////////
    /// Canonical physical metric for values in noiseRange and localization caches.
    ////////////////////////////////////////////////////////////
    std::string physicalMetric;

    ////////////////////////////////////////////////////////////
    /// Placement of noise relative to ordinary ideal operations.
    ////////////////////////////////////////////////////////////
    NoisePlacement noisePlacement;

    ////////////////////////////////////////////////////////////
    /// Relative PTM allowance for quasi-distribution approximation.
    ////////////////////////////////////////////////////////////
    double decompositionApproximationTolerance;

  public:
    ////////////////////////////////////////////////////////////
    /// Selected localization strategy defining noisy locations and their channel weights.
    ////////////////////////////////////////////////////////////
    Localization localization;
};

////////////////////////////////////////////////////////////
/// @brief Tests tolerance finiteness without fast-math predicates.
///
/// @param value Approximation tolerance to inspect.
/// @return True unless the exponent denotes infinity or NaN.
////////////////////////////////////////////////////////////
bool IsFiniteApproximationTolerance(double value);

#endif  // NOISE_HPP
