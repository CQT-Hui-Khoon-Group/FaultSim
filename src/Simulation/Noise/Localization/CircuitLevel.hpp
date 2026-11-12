////////////////////////////////////////////////////////////
/// @file CircuitLevel.hpp
/// @brief Defines the CircuitLevel class for noise localization at the circuit level.
///
/// This derived class implements the CircuitLevel localization strategy, which
/// applies noise at the granularity of each circuit operation, qubit, and cycle.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_LEVEL_HPP
#define CIRCUIT_LEVEL_HPP

#include "LocalizationBase.hpp"

////////////////////////////////////////////////////////////
/// @class CircuitLevel
/// @brief Implements circuit-level noise localization, applying
///        noise at each cycle, qubit, and gate level.
///
/// Includes active operations and idle locations, making it the broadest
/// localization strategy for circuit-wide noise schedules.
////////////////////////////////////////////////////////////
class CircuitLevel : public LocalizationBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a CircuitLevel object with a given scheme.
    ///
    /// This constructor initializes the CircuitLevel localization strategy.
    /// Arguments use `0` for per-qubit channels on two-qubit gates, `1` for dedicated
    /// two-qubit channels, `1|<two-qubit multiplier>`, or
    /// `1|<single-qubit multiplier>|<two-qubit multiplier>`.
    ///
    /// @param localizationArgs Parsed localization argument string.
    ////////////////////////////////////////////////////////////
    CircuitLevel(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for CircuitLevel localization.
    ///
    /// @param localizationArgs The localization arguments to normalize.
    /// @return The normalized localization arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes the CircuitLevel localization strategy.
    ///
    /// Builds the localized schedule from every active operation site and every idle encoded qubit in each
    /// cycle, keeping sites with a positive physical-metric multiplier, then the pre/post placement map.
    /// Requires exactly one configured channel.
    ///
    /// @param encoding The Encoding object representing the circuit layout.
    /// @param noise The noise configuration and channel registry used within the localization.
    /// @throws std::invalid_argument If @p noise does not hold exactly one channel.
    /// @throws std::runtime_error If the encoded circuit is empty.
    ////////////////////////////////////////////////////////////
    void Initialize(const Encoding& encoding, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports whether an operation receives noise under circuit-level localization.
    ///
    /// Every encoded operation is noisy. A logical operation is noisy unless it is a measurement or a reset
    /// (operation type starting with @c M or @c R).
    ///
    /// @param circuitLocation The circuit location of the operation.
    /// @param operationLevel The level of the operation (Logical or Encoded).
    /// @return False only for a logical measurement or reset; true otherwise.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel = "Encoded")
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CircuitLevel localization object.
    ///
    /// Allows for the polymorphic duplication of CircuitLevel objects.
    ///
    /// @return A unique pointer to a new CircuitLevel instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;
};

#endif  // CIRCUIT_LEVEL_HPP
