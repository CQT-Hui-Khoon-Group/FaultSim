////////////////////////////////////////////////////////////
/// @file CodeCapacity.hpp
/// @brief Defines the CodeCapacity class for noise localization in a code capacity model.
///
/// This derived class localizes noise to cycle zero of every top-level encoded
/// circuit segment. Later cycles within each segment are excluded.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CODE_CAPACITY_HPP
#define CODE_CAPACITY_HPP

#include "LocalizationBase.hpp"

////////////////////////////////////////////////////////////
/// @class CodeCapacity
/// @brief Localizes noise to the first cycle of each encoded circuit segment.
///
/// Measured sites whose first non-idle operation is reset or measurement are
/// excluded. Unmeasured prepared data remain eligible, as do input data measured
/// after unitary evolution, as in moving surface patches. During cycle zero,
/// remaining active operations are localized and all remaining encoded
/// qubits receive idle locations. Later cycles in that segment are not localized.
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
    CodeCapacity(const std::string& localizationArgs);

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
    /// For each top-level encoded circuit segment, noise is placed only in cycle zero.
    /// Measured sites with first-use resets/measurements identify excluded ancillas;
    /// remaining active and idle locations are localized, including unmeasured
    /// prepared data and input data measured after unitary evolution.
    ///
    /// @param encoding The Encoding object representing the circuit layout.
    /// @param noise The noise configuration and channel registry used within the localization.
    ////////////////////////////////////////////////////////////
    void Initialize(const Encoding& encoding, const Noise& noise) override;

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
    bool IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel = "Encoded")
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CodeCapacity localization object.
    ///
    /// Allows for the polymorphic duplication of CodeCapacity objects.
    ///
    /// @return A unique pointer to a new CodeCapacity instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;
};

#endif  // CODE_CAPACITY_HPP
