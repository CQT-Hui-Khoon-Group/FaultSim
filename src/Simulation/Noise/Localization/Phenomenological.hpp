////////////////////////////////////////////////////////////
/// @file Phenomenological.hpp
/// @brief Defines the Phenomenological class for noise localization
///        in a phenomenological error model.
///
/// This derived class localizes encoded noise only to absolute circuit cycle zero.
/// Later encoded cycles are excluded by @c IsNoisyOperation.
///
/// Author: Mark Myers II with the aid of Codex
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
    Phenomenological(const std::string& localizationArgs);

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
    /// Builds locations only for absolute cycle zero, the first subcircuit cycle of the first
    /// instruction cycle that has any: its active operations, then idle locations for every
    /// encoded qubit not active in it. Later encoded cycles receive no locations.
    ///
    /// @param encoding The Encoding object representing the circuit layout.
    /// @param noise The noise configuration and channel registry used within the localization.
    /// @throws std::invalid_argument If @p noise does not hold exactly one channel.
    /// @throws std::runtime_error If the encoded circuit is empty.
    ////////////////////////////////////////////////////////////
    void Initialize(const Encoding& encoding, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports whether an operation receives noise under phenomenological localization.
    ///
    /// An encoded operation is noisy only in absolute cycle zero. A logical operation is noisy unless it is a
    /// measurement or a reset (operation type starting with @c M or @c R). Any other level is noisy.
    ///
    /// @param circuitLocation The circuit location of the operation.
    /// @param operationLevel The level of the operation (Logical or Encoded).
    /// @return True for an encoded operation in cycle zero or a logical gate; false for later encoded cycles and
    ///         for logical measurements and resets.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel = "Encoded")
        const override;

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
