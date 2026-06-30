////////////////////////////////////////////////////////////
/// @file CodeCapacity.hpp
/// @brief Defines the CodeCapacity class for noise localization in a code capacity model.
///
/// This derived class implements the CodeCapacity localization strategy, where noise
/// is only applied at the initialization stage without time-dependent evolution.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CODECAPACITY_HPP
#define CODECAPACITY_HPP

#include "LocalizationBase.hpp"

////////////////////////////////////////////////////////////
/// @class CodeCapacity
/// @brief Implements code capacity noise localization, applying
///        noise only at the initial state of the quantum circuit.
///
/// Produces a schedule that models data errors without repeated circuit-time
/// noise during syndrome extraction.
////////////////////////////////////////////////////////////
class CodeCapacity : public LocalizationBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a CodeCapacity object with a given scheme.
    ///
    /// This constructor initializes the CodeCapacity localization strategy.
    /// CodeCapacity does not accept localization arguments.
    ///
    /// @param localizationArgs Parsed localization argument string (must be empty).
    ////////////////////////////////////////////////////////////
    CodeCapacity(
        const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for CodeCapacity localization.
    ///
    /// @param localizationArgs The localization arguments to normalize.
    /// @return The normalized localization arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes the CodeCapacity localization strategy.
    ///
    /// Unlike CircuitLevel, noise is only applied at the initialization stage.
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
    /// @return True if the code-capacity localization marks the operation noisy.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(
        const CircuitLocation circuitLocation,
        const std::string& operationLevel = "Encoded") const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CodeCapacity localization object.
    ///
    /// Allows for the polymorphic duplication of CodeCapacity objects.
    ///
    /// @return A unique pointer to a new CodeCapacity instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;
};

#endif  // CODECAPACITY_HPP
