////////////////////////////////////////////////////////////
/// @file LocalizationFile.hpp
/// @brief Defines the LocalizationFile class for file-driven noise localization.
///
/// This file contains the definition of the LocalizationFile class, which parses
/// a structured noise-localization file and applies logical and physical noisy-gate
/// rules to encoded circuits.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef LOCALIZATION_FILE_HPP
#define LOCALIZATION_FILE_HPP

#include <filesystem>
#include <nlohmann/json.hpp>
#include <unordered_set>

#include "LocalizationBase.hpp"

////////////////////////////////////////////////////////////
/// @class LocalizationFile
/// @brief Implements a file-driven localization strategy.
///
/// The LocalizationFile class parses a structured noise file and uses it to
/// determine which logical operations are noisy and which physical gate types
/// receive which channels and configured noise weights.
////////////////////////////////////////////////////////////
class LocalizationFile : public LocalizationBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Loads the JSON configuration named by the localization argument.
    ///
    /// The facade accepts `LocalizationFile(name.json)` and passes only `name.json` here.
    /// Relative filenames are resolved against NOISE_CONFIG_DIR; absolute paths remain absolute.
    ///
    /// @param localizationArgs Configuration filename or absolute path.
    ////////////////////////////////////////////////////////////
    LocalizationFile(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes LocalizationFile arguments.
    ///
    /// @param localizationArgs The localization arguments to normalize.
    /// @return The nonempty argument unchanged.
    /// @throws std::invalid_argument If the argument is empty.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Returns a cache fingerprint of compiled rules, strengths, and localization options.
    ///
    /// JSON ordering and gaps between sequence values do not affect the fingerprint;
    /// the resulting channel order does.
    ///
    /// @return Configuration hash for cache identity, not a cryptographic checksum.
    ////////////////////////////////////////////////////////////
    std::string GetConfigurationFingerprint() const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds encoded noise locations from gate rules, including implicit idle identities.
    ///
    /// @param encoding The Encoding object representing the encoded circuit layout.
    /// @param noise The Noise object providing the instantiated channel registry.
    ////////////////////////////////////////////////////////////
    void Initialize(const Encoding& encoding, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Determines whether a location is noisy.
    ///
    /// @param circuitLocation The circuit location to test.
    /// @param operationLevel The operation level ("Logical" or "Encoded").
    /// @return True if the location is noisy under this file configuration.
    ////////////////////////////////////////////////////////////
    bool IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel = "Encoded")
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns channel identifiers after compiling ordered rules into compositions.
    ///
    /// @return Sorted, deduplicated list of normalized channel identifiers.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> GetRequiredChannelIdentifiers() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the LocalizationFile object.
    ///
    /// @return A unique pointer to a copy of the LocalizationFile object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Loads logical selectors, physical gate rules, and optional channel-arity/relative-strength flags.
    ///
    /// Requires logicalNoise.gates, logicalNoise.initialization, logicalNoise.measurement,
    /// and a nonempty physicalNoise array with gateType, channel, and channelInfidelity fields.
    /// Physical weights must be finite and nonnegative. Multiple rules per gate require
    /// distinct unsigned 32-bit sequence values; lower values execute first.
    /// These rules compile to one ordered DirectComposition per gate type.
    /// Optional useTwoQubitChannels defaults to USE_TWO_QUBIT_CHANNELS and
    /// relativePhysicalMetricValues defaults to true.
    ////////////////////////////////////////////////////////////
    void ParseConfigurationFile();

    ////////////////////////////////////////////////////////////
    /// @brief Parses the logical gate selector field.
    ///
    /// Accepts "ALL", "NONE", a single gate name, or a non-empty list of gate names.
    ///
    /// @param selector The JSON selector value.
    /// @param allOperations Output flag for matching all operations.
    /// @param operations Output set of explicitly listed operations.
    /// @param fieldName Field name used in error messages.
    ////////////////////////////////////////////////////////////
    void ParseGateSelector(
        const nlohmann::json& selector,
        bool& allOperations,
        std::unordered_set<std::string>& operations,
        const std::string& fieldName);

    ////////////////////////////////////////////////////////////
    /// @brief Parses a boolean logical-noise field.
    ///
    /// @param selector The JSON selector value.
    /// @param fieldName Field name used in error messages.
    /// @return The parsed boolean value.
    ////////////////////////////////////////////////////////////
    bool ParseBooleanSelector(const nlohmann::json& selector, const std::string& fieldName) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a gate type is valid for logical gate selection.
    ///
    /// @param operationType Operation type to validate.
    /// @return True if @p operationType is accepted in logical selectors.
    ////////////////////////////////////////////////////////////
    bool IsValidLogicalGateType(const std::string& operationType) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a gate type is valid for physical gate rules.
    ///
    /// @param operationType Operation type to validate.
    /// @return True if @p operationType is accepted in physical gate rules.
    ////////////////////////////////////////////////////////////
    bool IsValidPhysicalGateType(const std::string& operationType) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether an operation is a logical initialization.
    ///
    /// Initialization operations are identified by the simulator's `R*` naming
    /// convention (for example `RZ` or `R_X`).
    ///
    /// @param operationType The operation type to classify.
    /// @return True if the operation is a logical initialization.
    ////////////////////////////////////////////////////////////
    static bool IsInitializationOperation(const std::string& operationType);

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether an operation is a logical measurement.
    ///
    /// Measurement operations are identified by the simulator's `M*` naming
    /// convention (for example `MZ` or `MX`).
    ///
    /// @param operationType The operation type to classify.
    /// @return True if the operation is a logical measurement.
    ////////////////////////////////////////////////////////////
    static bool IsMeasurementOperation(const std::string& operationType);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the supported physical gate types accepted by the noise file.
    ///
    /// This combines the simulator's supported single- and two-qubit operation
    /// sets so the parser can reject unknown user-facing gate names early.
    ///
    /// @return Reference to the supported physical gate-type set.
    ////////////////////////////////////////////////////////////
    static const std::unordered_set<std::string>& GetValidPhysicalGateTypes();

    ////////////////////////////////////////////////////////////
    /// @brief Returns the supported logical gate types accepted by the noise file.
    ///
    /// This excludes initialization and measurement operations from the physical
    /// gate vocabulary because those are controlled separately by boolean fields.
    ///
    /// @return Reference to the supported logical gate-type set.
    ////////////////////////////////////////////////////////////
    static const std::unordered_set<std::string>& GetValidLogicalGateTypes();

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a logical selector matches an operation.
    ///
    /// @param operationType Logical operation type being tested.
    /// @param allOperations Whether the selector matches every operation.
    /// @param operations Explicit operation set used when @p allOperations is false.
    /// @return True if the selector applies to @p operationType.
    ////////////////////////////////////////////////////////////
    bool MatchesLogicalSelector(
        const std::string& operationType,
        bool allOperations,
        const std::unordered_set<std::string>& operations) const;

    ////////////////////////////////////////////////////////////
    /// Path to the backing localization file.
    ////////////////////////////////////////////////////////////
    std::filesystem::path configPath;

    ////////////////////////////////////////////////////////////
    /// Selector for all logical gate operations.
    ////////////////////////////////////////////////////////////
    bool allLogicalGates = false;

    ////////////////////////////////////////////////////////////
    /// Indicates whether logical initialization operations are noisy.
    ////////////////////////////////////////////////////////////
    bool noisyLogicalInitialization = false;

    ////////////////////////////////////////////////////////////
    /// Indicates whether logical measurement operations are noisy.
    ////////////////////////////////////////////////////////////
    bool noisyLogicalMeasurement = false;

    ////////////////////////////////////////////////////////////
    /// Explicit logical-gate operation types.
    ////////////////////////////////////////////////////////////
    std::unordered_set<std::string> logicalGateOperations;

    ////////////////////////////////////////////////////////////
    /// Mapping from gate type to its compiled channel and reference multiplier/value.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::pair<std::string, double>> physicalNoiseRules;
};

#endif  // LOCALIZATION_FILE_HPP
