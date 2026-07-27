////////////////////////////////////////////////////////////
/// @file Decoding.hpp
/// @brief Defines the Decoding class for managing quantum error correction decoders.
///
/// This file contains the definition of the Decoding class, which manages
/// multiple quantum error correction decoders. It allows running all decoders
/// on the provided fault graph and defects, and returning their respective
/// corrections.
///
/// Author: Mark Myers II with the aid of Cursor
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
///******************************************///
/// ^^^Include additional decoder files here ///
///******************************************///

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
/// The `Decoding` class holds multiple decoders (e.g., MWPM),
/// and runs all of them on a fault graph and detected defects.
/// It returns the correction edges for each decoder in a map.
////////////////////////////////////////////////////////////
class Decoding {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a Decoding object with the available decoder names.
    ///
    /// This constructor only stores the decoder names for later initialization.
    ///
    /// @param decoderNames A vector of strings representing the decoder types to initialize.
    ////////////////////////////////////////////////////////////
    explicit Decoding(
        const std::vector<std::string>& decoderNames);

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
    void Initialize(
        const std::vector<FaultEvent>& faultEvents,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes all decoders using encoding/circuit context.
    ///
    /// Decoder implementations may load decoder-specific derived caches and
    /// fall back to encoding-owned fault outcomes only when needed.
    ///
    /// @param encoding Encoding wrapper for the active circuit.
    /// @param noise Noise object used to resolve operation probabilities.
    /// @param circuitIdentifier Circuit layout identifier used for cache paths.
    /// @throws std::invalid_argument If a decoder name is not implemented or not integrated.
    ////////////////////////////////////////////////////////////
    void Initialize(
        const Encoding& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor for Decoding.
    ///
    /// This copy constructor creates a deep copy of the Decoding object,
    /// duplicating each decoder.
    ///
    /// @param other Decoding object to copy from.
    ////////////////////////////////////////////////////////////
    Decoding(
        const Decoding& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment operator for Decoding.
    ///
    /// This assignment operator performs a deep copy of the Decoding object,
    /// duplicating each decoder.
    ///
    /// @param other The Decoding object to copy from.
    /// @return A reference to the assigned Decoding object.
    ////////////////////////////////////////////////////////////
    Decoding& operator=(
        const Decoding& other);

    ////////////////////////////////////////////////////////////
    /// @brief Runs all decoders on the given defect list to compute logical flips.
    ///
    /// This method runs all initialized decoders on the given defect vector,
    /// returning logical observable flips for each decoder in a map.
    ///
    /// @param defects Structured detector identities observed in a shot.
    /// @return A map from decoder name to predicted logical observable flips.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>> Decode(
        const std::vector<Detector>& defects);

    ////////////////////////////////////////////////////////////
    /// @brief Decodes defects with decoders tied to a component circuit context.
    ///
    /// Context decoders are created lazily and retained for reuse.  This is used
    /// when an aggregate circuit shares one noisy body but has distinct logical
    /// observable contexts.
    ///
    /// @param encoding Concrete encoding that owns the context fault outcomes.
    /// @param noise Active noise model used to initialize or refresh the context decoder.
    /// @param circuitIdentifier Component circuit identifier for decoder-derived caches.
    /// @param defects Structured detector identities observed in a shot.
    /// @return Decoder corrections for the requested context.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>> DecodeWithContext(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier,
        const std::vector<Detector>& defects);

    ////////////////////////////////////////////////////////////
    /// @brief Reinitializes decoders for the current encoding, circuit, and noise parameter.
    ///
    /// @param encoding Encoding wrapper that owns the active fault outcomes.
    /// @param noise Noise object used to resolve operation probabilities.
    /// @param circuitIdentifier Circuit layout identifier used for decoder topology.
    ////////////////////////////////////////////////////////////
    void RefreshDecoderWeights(
        const Encoding& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the list of decoders used in the Decoding class.
    ///
    /// This function returns the list of decoder names stored in the object.
    ///
    /// @param includeNative Whether to include the native decoder sentinel.
    /// @return A vector of strings containing the names of the decoders.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> GetDecoderIdentifiers(
        bool includeNative = false) const;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Constructs a standardized decoder identifier.
    ///
    /// This function returns the input decoder name as-is, ensuring a consistent
    /// entry point for future extensions that might prepend or transform identifiers
    /// based on decoding options or settings.
    ///
    /// @param decoderName The name of the decoder (e.g., "MWPM" or "Native").
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return A string representing the unique decoder identifier.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string ConstructDecoderIdentifier(
        const std::string& decoderName,
        bool filesystemSafe = false);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Constructs a list of unique identifier strings for the provided decoders.
    ///
    /// Converts a vector of decoder names or configurations into a list of standardized identifier
    /// strings, one for each decoder. These are used for file naming, directory structure, and
    /// plotting. Each identifier is unique and consistent across the simulation pipeline.
    ///
    /// @param decoderNames Vector of decoder names or configurations.
    /// @param filesystemSafe Whether to sanitize identifiers for path usage.
    /// @return Vector of unique decoder identifier strings, one per decoder.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> ConstructDecoderIdentifiers(
        const std::vector<std::string>& decoderNames,
        bool filesystemSafe = false);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a context decoder should be built lazily.
    ///
    /// Memory circuits without noisy initialization or observables can share the
    /// parent decoder until a component-specific context is requested.
    ///
    /// @param encoding Concrete encoding used to inspect noise placement.
    /// @param circuitIdentifier Circuit layout identifier.
    /// @return True when decoder construction should be deferred.
    ////////////////////////////////////////////////////////////
    static bool ShouldDeferContextDecoder(
        const EncodingBase& encoding,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the cache key for a context-specific decoder.
    ///
    /// @param encoding Concrete encoding used to inspect noise placement.
    /// @param circuitIdentifier Circuit layout identifier.
    /// @return Filesystem-safe context key.
    ////////////////////////////////////////////////////////////
    static std::string BuildContextDecoderKey(
        const EncodingBase& encoding,
        const std::string& circuitIdentifier);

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

    ///////////////////////////////////////////
    /// Names of decoders to instantiate and run.
    ///////////////////////////////////////////
    std::vector<std::string> decoderIdentifiers;

    ///////////////////////////////////////////
    /// Decoder instances keyed by decoder name.
    ///////////////////////////////////////////
    std::unordered_map<std::string, std::unique_ptr<DecoderBase>> decoders;

    ///////////////////////////////////////////
    /// Lazily built decoder instances keyed by component circuit context.
    ///////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::unique_ptr<DecoderBase>>> contextDecoders;
};

#endif  // DECODING_HPP
