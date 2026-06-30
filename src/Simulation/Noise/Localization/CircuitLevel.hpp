////////////////////////////////////////////////////////////
/// @file CircuitLevel.hpp
/// @brief Defines the CircuitLevel class for noise localization at the circuit level.
///
/// This derived class implements the CircuitLevel localization strategy, which
/// applies noise at the granularity of each circuit operation, qubit, and cycle.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUITLEVEL_HPP
#define CIRCUITLEVEL_HPP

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
    /// two-qubit channels, and `1|<strength>` to scale two-qubit channel strength
    /// relative to single-qubit channels (for example `CircuitLevel(1|10)`).
    ///
    /// @param localizationArgs Parsed localization argument string.
    ////////////////////////////////////////////////////////////
    CircuitLevel(
        const std::string& localizationArgs);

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
    /// Sets up the noise map based on the provided encoding and channel,
    /// creating distributions for each operation in the circuit.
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
    /// @return True if the circuit-level localization marks the operation noisy.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(
        const CircuitLocation circuitLocation,
        const std::string& operationLevel = "Encoded") const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CircuitLevel localization object.
    ///
    /// Allows for the polymorphic duplication of CircuitLevel objects.
    ///
    /// @return A unique pointer to a new CircuitLevel instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;
};

#endif  // CIRCUITLEVEL_HPP
