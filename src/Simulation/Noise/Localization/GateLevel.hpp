////////////////////////////////////////////////////////////
/// @file GateLevel.hpp
/// @brief Defines the GateLevel class for gate-level noise localization.
///
/// This file contains the definition of the GateLevel class, which
/// implements a gate-level localization strategy that applies noise
/// only at active gate locations and excludes idle qubit locations.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef GATELEVEL_HPP
#define GATELEVEL_HPP

#include "LocalizationBase.hpp"

////////////////////////////////////////////////////////////
/// @class GateLevel
/// @brief Implements gate-level noise localization, applying
///        noise only to active gate locations.
///
/// Excludes idle qubit locations while preserving per-operation channel arity
/// and optional single- and two-qubit physical-metric scaling.
////////////////////////////////////////////////////////////
class GateLevel : public LocalizationBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a GateLevel object with a given scheme.
    ///
    /// This constructor initializes the GateLevel localization strategy.
    /// Arguments use `0`, `1`, `1|<two-qubit multiplier>`, or
    /// `1|<single-qubit multiplier>|<two-qubit multiplier>`.
    ///
    /// @param localizationArgs Parsed localization argument string.
    ////////////////////////////////////////////////////////////
    GateLevel(
        const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for GateLevel localization.
    ///
    /// @param localizationArgs The localization arguments to normalize.
    /// @return The normalized localization arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes the GateLevel localization strategy.
    ///
    /// Sets up the noise map based on the provided encoding and channel,
    /// creating distributions for each active operation in the circuit while
    /// excluding idle qubit locations.
    ///
    /// @param encoding The Encoding object representing the circuit layout.
    /// @param noise The noise configuration and channel registry used within the localization.
    ////////////////////////////////////////////////////////////
    void Initialize(
        const Encoding& encoding,
        const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Determines if an operation is noisy based on the localization scheme.
    ///
    /// This function checks if a given operation is considered noisy
    /// according to the specific localization scheme.
    ///
    /// @param circuitLocation The circuit location of the operation.
    /// @param operationLevel The level of the operation (Logical or Encoded).
    /// @return True if the gate-level localization marks the operation noisy.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(
        const CircuitLocation circuitLocation,
        const std::string& operationLevel = "Encoded") const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the GateLevel localization object.
    ///
    /// Allows for the polymorphic duplication of GateLevel objects.
    ///
    /// @return A unique pointer to a new GateLevel instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;
};

#endif  // GATELEVEL_HPP
