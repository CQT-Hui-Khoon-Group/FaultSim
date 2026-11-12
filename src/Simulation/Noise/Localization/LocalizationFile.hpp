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
    /// @brief Loads the JSON (JavaScript Object Notation) configuration named by the localization argument.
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
    /// @return Noncryptographic configuration hash used for cache identity.
    ////////////////////////////////////////////////////////////
    std::string GetConfigurationFingerprint() const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds encoded noise locations from gate rules, including implicit idle identities.
    ///
    /// @param encoding The Encoding object representing the encoded circuit layout.
    /// @param noise The Noise object providing the instantiated channel registry.
    /// @throws std::runtime_error If @p noise holds no channels or the encoded circuit is empty.
    ////////////////////////////////////////////////////////////
    void Initialize(const Encoding& encoding, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports whether a location receives noise under the file's rules.
    ///
    /// An encoded operation is noisy when the file declares a physical noise rule for its gate type. A logical
    /// initialization or measurement follows the file's logical initialization or measurement switch; any other
    /// logical operation is noisy when the file selects all logical gates or lists its type.
    ///
    /// @param circuitLocation The circuit location to test.
    /// @param operationLevel The operation level ("Logical" or "Encoded").
    /// @return True if the location is noisy under this file configuration.
    /// @throws std::invalid_argument If @p operationLevel is neither "Logical" nor "Encoded".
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
    /// Several rules for a gate with any positive weight compile to one ordered ScaledComposition;
    /// otherwise the gate uses its lowest-sequence rule's channel and weight directly.
    /// Optional useTwoQubitChannels defaults to USE_TWO_QUBIT_CHANNELS and
    /// relativePhysicalMetricValues defaults to true.
    ///
    /// A single rule for a gate may omit sequence, and gaps between sequence values are harmless; JSON order never
    /// matters. With relativePhysicalMetricValues true, each channelInfidelity multiplies the swept reference
    /// infidelity s; with false, it is absolute. For example, these rules apply amplitude damping and then
    /// depolarizing noise at each controlled-NOT (CNOT) gate:
    /// @code
    /// "physicalNoise": [
    ///   {"gateType": "CNOT", "sequence": 0, "channel": "AmplitudeDamping", "channelInfidelity": 0.5},
    ///   {"gateType": "CNOT", "sequence": 1, "channel": "Depolarizing", "channelInfidelity": 1.0}
    /// ]
    /// @endcode
    /// applies damping at 0.5*s and then depolarizing at s as one composed channel at each CNOT target. One fault is
    /// a nonidentity term of the composite decomposition and can involve several constituent channels; no ideal gates
    /// or cycles are added. With useTwoQubitChannels false, each CNOT operand receives one composed one-qubit channel.
    ///
    /// @throws std::invalid_argument If the file is not valid JSON, a required field is missing or has the wrong
    ///         type, a gate type is unknown, a sequence is not a 32-bit unsigned integer, a weight is negative, or
    ///         several rules for one gate omit or repeat a sequence value.
    /// @throws std::runtime_error If the file cannot be opened.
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
    /// @throws std::invalid_argument If @p selector is not "ALL", "NONE", a known logical gate name, or a nonempty
    ///         array of known logical gate names.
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
    /// @throws std::invalid_argument If @p selector is not a boolean.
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
    /// @brief Path to the backing localization file.
    ////////////////////////////////////////////////////////////
    std::filesystem::path configPath;

    ////////////////////////////////////////////////////////////
    /// @brief Selector for all logical gate operations.
    ////////////////////////////////////////////////////////////
    bool allLogicalGates = false;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates whether logical initialization operations are noisy.
    ////////////////////////////////////////////////////////////
    bool noisyLogicalInitialization = false;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates whether logical measurement operations are noisy.
    ////////////////////////////////////////////////////////////
    bool noisyLogicalMeasurement = false;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit logical-gate operation types.
    ////////////////////////////////////////////////////////////
    std::unordered_set<std::string> logicalGateOperations;

    ////////////////////////////////////////////////////////////
    /// @brief Mapping from gate type to its compiled channel and reference multiplier/value.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::pair<std::string, double>> physicalNoiseRules;
};

#endif  // LOCALIZATION_FILE_HPP
