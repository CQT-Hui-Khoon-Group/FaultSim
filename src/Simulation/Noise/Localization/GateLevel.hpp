////////////////////////////////////////////////////////////
/// @file GateLevel.hpp
/// @brief Defines the GateLevel class for gate-level noise localization.
///
/// This file contains the definition of the GateLevel class, which
/// implements a gate-level localization strategy that applies noise
/// at explicit gate locations, including explicit identities, without
/// introducing implicit waiting-idle locations.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef GATE_LEVEL_HPP
#define GATE_LEVEL_HPP

#include "LocalizationBase.hpp"

////////////////////////////////////////////////////////////
/// @class GateLevel
/// @brief Implements noise localization at explicit gate locations.
///
/// Preserves per-operation channel arity and optional single- and two-qubit
/// physical-metric scaling. The optional trailing `SPAM` (state preparation and measurement) argument enables
/// encoded resets and measurements while logical benchmark queries remain
/// ideal. Explicit body resets and measurements are treated as encoded
/// operations; this strategy does not infer qubit roles or benchmark boundaries.
////////////////////////////////////////////////////////////
class GateLevel : public LocalizationBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a GateLevel object with a given scheme.
    ///
    /// This constructor initializes the GateLevel localization strategy.
    /// Arguments use `0`, `1`, `1|<two-qubit multiplier>`, or
    /// `1|<single-qubit multiplier>|<two-qubit multiplier>`. Append `|SPAM`
    /// to enable encoded reset and measurement noise, disabled by default.
    /// These operations use the ordinary single-qubit physical-metric multiplier;
    /// Noise::ResolveNoisePlacement puts noise after resets and before measurements.
    ///
    /// @param localizationArgs Parsed localization argument string.
    ////////////////////////////////////////////////////////////
    GateLevel(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for GateLevel localization.
    ///
    /// Normalizes numeric channel arguments and preserves an optional trailing
    /// `|SPAM` token in the identifier so caches distinguish the two schedules.
    /// For example, `1|10|SPAM` becomes `1|0.1|1|SPAM`.
    ///
    /// @param localizationArgs The localization arguments to normalize.
    /// @return The normalized localization arguments.
    /// @throws std::invalid_argument If the numeric arguments or token placement are invalid.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes the GateLevel localization strategy.
    ///
    /// Builds the localized schedule, physical-metric multipliers, and noise
    /// placements from explicit encoded operations. Resets and measurements
    /// are included only when `SPAM` is enabled. Explicit identities are
    /// included, but no additional cycles or waiting-idle locations are created.
    ///
    /// @param encoding The Encoding object representing the circuit layout.
    /// @param noise The noise configuration and channel registry used within the localization.
    /// @throws std::invalid_argument If @p noise does not hold exactly one channel.
    /// @throws std::runtime_error If the encoded circuit is empty.
    ////////////////////////////////////////////////////////////
    void Initialize(const Encoding& encoding, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Determines if an operation is noisy based on the localization scheme.
    ///
    /// Operations beginning with `R` or `M` are noisy only when `SPAM` is
    /// enabled and the operation level is `Encoded`. Other operations,
    /// including explicit identities, remain noisy at either level.
    ///
    /// @param circuitLocation The circuit location of the operation.
    /// @param operationLevel The level of the operation (Logical or Encoded).
    /// @return True if the gate-level localization marks the operation noisy.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel = "Encoded")
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the GateLevel localization object.
    ///
    /// Allows for the polymorphic duplication of GateLevel objects.
    ///
    /// @return A unique pointer to a new GateLevel instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Enables noise on encoded resets and measurements, excluding logical benchmark state preparation and
    ///        measurement (SPAM).
    ////////////////////////////////////////////////////////////
    bool includeSPAM = false;
};

#endif  // GATE_LEVEL_HPP
