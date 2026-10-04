////////////////////////////////////////////////////////////
/// @file Decoding.hpp
/// @brief Defines the Decoding class for managing quantum error correction decoders.
///
/// This file defines the runtime decoding facade. It constructs registered decoders,
/// manages shared and circuit-context instances, and maps observed detector defects
/// to predicted logical-observable flips for each requested decoder.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef DECODING_HPP
#define DECODING_HPP

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "DecoderBase.hpp"
#include "MWPM.hpp"

////////////////////////////////////////////////////////////
/// @brief Built-in decoder identifier for native encoding-level correction.
////////////////////////////////////////////////////////////
constexpr std::string NATIVE_DECODER_IDENTIFIER = "NATIVE";

////////////////////////////////////////////////////////////
/// @brief Decoder submodule names that own clearable decoder artifacts.
////////////////////////////////////////////////////////////
inline const std::array<std::string, 1> DECODING_SUBMODULES = {
    "MWPM",
};

class Encoding;
class EncodingBase;
class Noise;

////////////////////////////////////////////////////////////
/// @class Decoding
/// @brief Manages multiple quantum error correction decoders.
///
/// The `Decoding` class owns the registered decoder implementations selected by the
/// user and returns each decoder's predicted logical-observable flips for the same
/// observed detector defects.
////////////////////////////////////////////////////////////
class Decoding {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Selects a borrowed diagnostic sink without changing decoder decisions.
    ///
    /// @param output Destination that must outlive recorded calls; null disables recording.
    ////////////////////////////////////////////////////////////
    void SetDiagnosticOutput(std::map<std::string, DecoderDiagnostic>* output);

    ////////////////////////////////////////////////////////////
    /// @brief Records an encoding-native decoder's observed defects and returned correction labels.
    ///
    /// Does nothing when diagnostic recording is disabled; no matching graph is invented.
    ///
    /// @param defects Observed detector identities.
    /// @param corrections Native decoder predictions in its correction-coordinate convention.
    ////////////////////////////////////////////////////////////
    void RecordNativeDiagnostic(
        const std::vector<Detector>& defects,
        const std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>& corrections);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the writable native diagnostic, or null when recording is disabled.
    ///
    /// @return Active Native diagnostic destination, or null when recording is disabled.
    ////////////////////////////////////////////////////////////
    DecoderDiagnostic* NativeDiagnosticOutput();

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a Decoding object with the available decoder names.
    ///
    /// Normalizes native aliases and stores identifiers for later initialization.
    ///
    /// @param decoderNames A vector of strings representing the decoder types to initialize.
    ////////////////////////////////////////////////////////////
    explicit Decoding(const std::vector<std::string>& decoderNames);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes all decoders using the provided fault events.
    ///
    /// This method constructs decoder instances based on the pre-stored names
    /// and the shared fault-event descriptions.
    ///
    /// @param faultEvents Fault-event descriptions used to initialize each decoder.
    /// @param noise Noise object used to resolve operation probabilities.
    /// @throws std::invalid_argument If a decoder name is not implemented or not integrated.
    ////////////////////////////////////////////////////////////
    void Initialize(const std::vector<FaultEvent>& faultEvents, const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes all decoders using encoding/circuit context.
    ///
    /// Decoder implementations may load decoder-specific derived caches or construct
    /// their state from encoding-owned fault outcomes, according to their registered policy.
    ///
    /// @param encoding Encoding wrapper for the active circuit.
    /// @param noise Noise object used to resolve operation probabilities.
    /// @param circuitIdentifier Circuit layout identifier used for cache paths.
    /// @throws std::invalid_argument If a decoder name is not implemented or not integrated.
    ////////////////////////////////////////////////////////////
    void Initialize(const Encoding& encoding, const Noise& noise, const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor for Decoding.
    ///
    /// This copy constructor creates a deep copy of the Decoding object,
    /// duplicating each decoder.
    ///
    /// @param other Decoding object to copy from.
    ////////////////////////////////////////////////////////////
    Decoding(const Decoding& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment operator for Decoding.
    ///
    /// This assignment operator performs a deep copy of the Decoding object,
    /// duplicating each decoder.
    ///
    /// @param other The Decoding object to copy from.
    /// @return A reference to the assigned Decoding object.
    ////////////////////////////////////////////////////////////
    Decoding& operator=(const Decoding& other);

    ////////////////////////////////////////////////////////////
    /// @brief Runs all decoders on the given defect list to compute logical corrections.
    ///
    /// This method runs all initialized decoders on the given defect vector,
    /// returning Pauli correction labels by logical qubit. A readout-specific
    /// decoder may return an equivalent representative preserving the requested
    /// observable parities, rather than reconstructing the complete error frame.
    ///
    /// @param defects Structured detector identities observed in a shot.
    /// @return Decoder names mapped to logical-qubit Pauli correction labels.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>> Decode(
        const std::vector<Detector>& defects);

    ////////////////////////////////////////////////////////////
    /// @brief Decodes defects with decoders tied to a component circuit context.
    ///
    /// Context decoders are created lazily and retained for reuse.  This is used
    /// when an aggregate circuit shares one noisy body but has distinct logical
    /// observable contexts.
    ///
    /// @param encoding Concrete encoding that owns the context fault outcomes.
    /// @param noise Noise model used when constructing a missing context decoder.
    ///        Existing instances are reused unchanged; refresh the facade when the noise changes.
    /// @param circuitIdentifier Component circuit identifier for decoder-derived caches.
    /// @param defects Structured detector identities observed in a shot.
    /// @return Decoder corrections for the requested context.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>> DecodeWithContext(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier,
        const std::vector<Detector>& defects);

    ////////////////////////////////////////////////////////////
    /// @brief Updates weights in retained decoders, including lazily created readout contexts.
    ///
    /// Encoding and localized operation support must be unchanged. Call Initialize
    /// when changing the circuit/model; an uninitialized facade initializes here.
    ///
    /// @param encoding Encoding wrapper that owns the active fault outcomes.
    /// @param noise Noise object used to resolve operation probabilities.
    /// @param circuitIdentifier Circuit layout identifier used for decoder topology.
    ////////////////////////////////////////////////////////////
    void RefreshDecoderWeights(const Encoding& encoding, const Noise& noise, const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the list of decoders used in the Decoding class.
    ///
    /// This function returns the list of decoder names stored in the object.
    ///
    /// @param ensureNative Whether to append the native decoder sentinel when it is not already
    ///        present. When false, the configured identifiers are returned unchanged.
    /// @return Configured decoder identifiers, optionally guaranteed to contain the native sentinel.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> GetDecoderIdentifiers(bool ensureNative = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a standardized decoder identifier.
    ///
    /// Maps case-insensitive native/none aliases to the native sentinel. Other names
    /// are preserved without validation, with optional filename sanitization.
    ///
    /// @param decoderName Registered decoder name or native-correction identifier.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return A string representing the unique decoder identifier.
    ////////////////////////////////////////////////////////////
    static std::string ConstructDecoderIdentifier(const std::string& decoderName, bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes each provided decoder identifier without deduplicating.
    ///
    /// Preserves input order and multiplicity, including aliases that normalize to the same identifier.
    ///
    /// @param decoderNames Vector of decoder names or configurations.
    /// @param filesystemSafe Whether to sanitize identifiers for path usage.
    /// @return Normalized identifiers, one per input entry.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> ConstructDecoderIdentifiers(
        const std::vector<std::string>& decoderNames,
        bool filesystemSafe = false);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Whether a decoder model has been initialized, including deferred aggregate contexts.
    ////////////////////////////////////////////////////////////
    bool initialized = false;

    ////////////////////////////////////////////////////////////
    /// @brief Exact circuit context served by the ordinary decoder map; empty for event-only models.
    ////////////////////////////////////////////////////////////
    std::string initializedCircuitIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Borrowed output for explicitly requested diagnostic executions only.
    ////////////////////////////////////////////////////////////
    std::map<std::string, DecoderDiagnostic>* diagnosticOutput = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a context decoder should be built lazily.
    ///
    /// Aggregate memory circuits with ideal initialization and observables skip
    /// parent-decoder construction and build component contexts on demand.
    ///
    /// @param encoding Concrete encoding used to inspect noise placement.
    /// @param circuitIdentifier Circuit layout identifier.
    /// @return True when decoder construction should be deferred.
    ////////////////////////////////////////////////////////////
    static bool ShouldDeferContextDecoder(const EncodingBase& encoding, const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the cache key for a context-specific decoder.
    ///
    /// @param encoding Concrete encoding supplying boundary-noise and readout-parity policies.
    /// @param circuitIdentifier Circuit layout identifier.
    /// @return Key grouped by memory readout axis for ideal boundaries with shared Pauli-frame labels;
    ///         readout-parity models and other contexts retain the sanitized circuit identifier.
    ////////////////////////////////////////////////////////////
    static std::string BuildContextDecoderKey(const EncodingBase& encoding, const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a decoder for a specific encoding/circuit context.
    ///
    /// @param decoderIdentifier Standardized decoder identifier.
    /// @param encoding Concrete encoding used for context fault outcomes.
    /// @param noise Active noise model.
    /// @param circuitIdentifier Circuit layout identifier.
    /// @return Context decoder instance.
    /// @throws std::invalid_argument if the decoder is not implemented.
    ////////////////////////////////////////////////////////////
    static std::unique_ptr<DecoderBase> BuildDecoderForContext(
        const std::string& decoderIdentifier,
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// Names of decoders to instantiate and run.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> decoderIdentifiers;

    ////////////////////////////////////////////////////////////
    /// Decoder instances keyed by decoder name.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unique_ptr<DecoderBase>> decoders;

    ////////////////////////////////////////////////////////////
    /// Lazily built decoder instances keyed by component circuit context.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::unique_ptr<DecoderBase>>> contextDecoders;
};

#endif  // DECODING_HPP
