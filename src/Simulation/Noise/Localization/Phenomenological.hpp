////////////////////////////////////////////////////////////
/// @file Phenomenological.hpp
/// @brief Defines the Phenomenological class for noise localization
///        in a phenomenological error model.
///
/// This derived class localizes encoded noise only to absolute circuit cycle zero.
/// Later encoded cycles are excluded by @c IsNoisyOperation.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PHENOMENOLOGICAL_HPP
#define PHENOMENOLOGICAL_HPP

#include "LocalizationBase.hpp"

////////////////////////////////////////////////////////////
/// @class Phenomenological
/// @brief Localizes encoded noise to absolute circuit cycle zero.
///
/// Active operations in cycle zero are localized, and encoded qubits not active
/// in that cycle receive idle locations. Locations in every later encoded cycle
/// are rejected by @c IsNoisyOperation.
////////////////////////////////////////////////////////////
class Phenomenological : public LocalizationBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a Phenomenological object with a given scheme.
    ///
    /// This constructor initializes the Phenomenological localization strategy.
    /// Arguments use `0`, `1`, `1|<two-qubit multiplier>`, or
    /// `1|<single-qubit multiplier>|<two-qubit multiplier>`.
    ///
    /// @param localizationArgs Parsed localization argument string.
    ////////////////////////////////////////////////////////////
    Phenomenological(
        const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for Phenomenological localization.
    ///
    /// @param localizationArgs The localization arguments to normalize.
    /// @return The normalized localization arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes the Phenomenological localization strategy.
    ///
    /// Builds candidate locations across the encoded layout, but retains encoded
    /// locations only when their absolute cycle index is zero.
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
    /// @return True if the phenomenological localization marks the operation noisy.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(
        const CircuitLocation circuitLocation,
        const std::string& operationLevel = "Encoded") const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the Phenomenological localization object.
    ///
    /// Allows for the polymorphic duplication of Phenomenological objects.
    ///
    /// @return A unique pointer to a new Phenomenological instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;
};

#endif  // PHENOMENOLOGICAL_HPP
