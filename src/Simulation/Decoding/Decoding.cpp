////////////////////////////////////////////////////////////
/// @file Decoding.cpp
/// @brief Implementation of the Decoding class for managing quantum error correction decoders.
///
/// Dispatches configured decoder identifiers to their implementations and
/// collects per-decoder corrections and diagnostics. Initialization and probability
/// refresh are kept separate so unchanged decoder geometry can be reused.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cctype>
#include <stdexcept>

Decoding::Decoding(const std::vector<std::string>& decoderNames) {
  decoderIdentifiers = ConstructDecoderIdentifiers(decoderNames);
}

void Decoding::Initialize(const std::vector<FaultEvent>& faultEvents, const Noise& noise) {
  initialized = false;
  initializedCircuitIdentifier.clear();
  decoders.clear();
  contextDecoders.clear();
  for (const auto& decoderIdentifier : decoderIdentifiers) {
    auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoderIdentifier);
    (void)decoderArgs;
    if (decoderType == NATIVE_DECODER_IDENTIFIER) {
      continue;
    } else if (decoderType == "MWPM") {
      decoders[decoderIdentifier] = std::make_unique<MWPM>(faultEvents, noise);
    } else {
      throw std::invalid_argument(
          "The specified decoder '" + decoderIdentifier +
          "' has not been implemented or registered in the decoder factory.\n"
          "Please check src/Simulation/Decoding/ for the decoder implementation. And check \n"
          "src/Simulation/Decoding/Decoding.hpp to confirm the specified decoder is registered.\n");
    }
  }
  initialized = true;
}

void Decoding::Initialize(const Encoding& encoding, const Noise& noise, const std::string& circuitIdentifier) {
  initialized = false;
  initializedCircuitIdentifier = circuitIdentifier;
  decoders.clear();
  contextDecoders.clear();
  for (const auto& decoderIdentifier : decoderIdentifiers) {
    auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoderIdentifier);
    (void)decoderArgs;
    if (decoderType == NATIVE_DECODER_IDENTIFIER) {
      continue;
    } else if (decoderType == "MWPM") {
      if (ShouldDeferContextDecoder(encoding(), circuitIdentifier)) {
        continue;
      }
      decoders[decoderIdentifier] = std::make_unique<MWPM>(encoding, noise, circuitIdentifier);
    } else {
      throw std::invalid_argument(
          "The specified decoder '" + decoderIdentifier +
          "' has not been implemented or registered in the decoder factory.\n"
          "Please check src/Simulation/Decoding/ for the decoder implementation. And check \n"
          "src/Simulation/Decoding/Decoding.hpp to confirm the specified decoder is registered.\n");
    }
  }
  initialized = true;
}

Decoding::Decoding(const Decoding& other)
    : initialized(other.initialized),
      initializedCircuitIdentifier(other.initializedCircuitIdentifier),
      decoderIdentifiers(other.decoderIdentifiers) {
  for (const auto& [decoderIdentifier, decoder] : other.decoders) {
    decoders[decoderIdentifier] = decoder->Clone();
  }
  for (const auto& [contextKey, contextDecoderMap] : other.contextDecoders) {
    for (const auto& [decoderIdentifier, decoder] : contextDecoderMap) {
      contextDecoders[contextKey][decoderIdentifier] = decoder->Clone();
    }
  }
}

Decoding& Decoding::operator=(const Decoding& other) {
  if (this != &other) {
    diagnosticOutput = nullptr;
    initialized = other.initialized;
    initializedCircuitIdentifier = other.initializedCircuitIdentifier;
    decoderIdentifiers = other.decoderIdentifiers;
    decoders.clear();
    contextDecoders.clear();
    for (const auto& [decoderIdentifier, decoder] : other.decoders) {
      decoders[decoderIdentifier] = decoder->Clone();
    }
    for (const auto& [contextKey, contextDecoderMap] : other.contextDecoders) {
      for (const auto& [decoderIdentifier, decoder] : contextDecoderMap) {
        contextDecoders[contextKey][decoderIdentifier] = decoder->Clone();
      }
    }
  }
  return *this;
}

std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>> Decoding::Decode(
    const std::vector<Detector>& defects) {
  std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>> corrections;
  for (const auto& [decoderIdentifier, decoder] : decoders) {
    corrections[decoderIdentifier] =
        (diagnosticOutput ? decoder->DecodeWithDiagnostics(defects, (*diagnosticOutput)[decoderIdentifier])
                          : decoder->Decode(defects));
  }
  return corrections;
}

std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>> Decoding::DecodeWithContext(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const std::vector<Detector>& defects) {
  // This exact context was already validated by Initialize; do not construct it
  // again merely because the encoding uses the context-aware decoding entry point.
  if (circuitIdentifier == initializedCircuitIdentifier && !decoders.empty())
    return Decode(defects);
  std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>> corrections;
  auto& contextDecoderMap = contextDecoders[BuildContextDecoderKey(encoding, circuitIdentifier)];
  for (const auto& decoderIdentifier : decoderIdentifiers) {
    auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoderIdentifier);
    (void)decoderArgs;
    if (decoderType == NATIVE_DECODER_IDENTIFIER) {
      continue;
    }
    auto decoderIt = contextDecoderMap.find(decoderIdentifier);
    if (decoderIt == contextDecoderMap.end()) {
      decoderIt =
          contextDecoderMap
              .emplace(decoderIdentifier, BuildDecoderForContext(decoderIdentifier, encoding, noise, circuitIdentifier))
              .first;
    }
    corrections[decoderIdentifier] =
        (diagnosticOutput ? decoderIt->second->DecodeWithDiagnostics(defects, (*diagnosticOutput)[decoderIdentifier])
                          : decoderIt->second->Decode(defects));
  }
  return corrections;
}

void Decoding::RecordNativeDiagnostic(
    const std::vector<Detector>& defects,
    const std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>& corrections) {
  if (!diagnosticOutput) {
    return;
  }
  auto& diagnostic = (*diagnosticOutput)[NATIVE_DECODER_IDENTIFIER];
  diagnostic = {};
  diagnostic.detectors = defects;
  diagnostic.flips.resize(defects.size());
  std::iota(diagnostic.flips.begin(), diagnostic.flips.end(), std::uint64_t{0});
  diagnostic.predictedFlips.insert(corrections.begin(), corrections.end());
}

void Decoding::RefreshDecoderWeights(
    const Encoding& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier) {
  if (!initialized || initializedCircuitIdentifier != circuitIdentifier) {
    Initialize(encoding, noise, circuitIdentifier);
    return;
  }
  for (auto& [identifier, decoder] : decoders)
    decoder->RefreshDecoderWeights(noise);
  for (auto& [context, group] : contextDecoders)
    for (auto& [identifier, decoder] : group)
      decoder->RefreshDecoderWeights(noise);
}

std::vector<std::string> Decoding::GetDecoderIdentifiers(bool ensureNative) const {
  if (!ensureNative) {
    return decoderIdentifiers;
  }
  std::vector<std::string> decoderIdentifiersWithNative = decoderIdentifiers;
  if (std::find(decoderIdentifiersWithNative.begin(), decoderIdentifiersWithNative.end(), NATIVE_DECODER_IDENTIFIER) ==
      decoderIdentifiersWithNative.end()) {
    decoderIdentifiersWithNative.push_back(NATIVE_DECODER_IDENTIFIER);
  }
  return decoderIdentifiersWithNative;
}

std::string Decoding::ConstructDecoderIdentifier(const std::string& decoderName, bool filesystemSafe) {
  std::string decoderIdentifier = decoderName;
  std::string normalizedDecoderName = decoderName;
  std::transform(
      normalizedDecoderName.begin(),
      normalizedDecoderName.end(),
      normalizedDecoderName.begin(),
      [](unsigned char character) { return std::tolower(character); });
  if (normalizedDecoderName == "none" || normalizedDecoderName == "native") {
    decoderIdentifier = NATIVE_DECODER_IDENTIFIER;
  }

  if (filesystemSafe) {
    decoderIdentifier = FilesystemPathSanitizer(decoderIdentifier);
  }
  return decoderIdentifier;
}

std::vector<std::string> Decoding::ConstructDecoderIdentifiers(
    const std::vector<std::string>& decoderNames,
    bool filesystemSafe) {
  std::vector<std::string> constructedDecoderIdentifiers;
  for (const auto& decoder : decoderNames) {
    constructedDecoderIdentifiers.push_back(ConstructDecoderIdentifier(decoder, filesystemSafe));
  }
  return constructedDecoderIdentifiers;
}

bool Decoding::ShouldDeferContextDecoder(const EncodingBase& encoding, const std::string& circuitIdentifier) {
  if (encoding.HasNoisyInitalization() || encoding.HasNoisyObservables()) {
    return false;
  }
  return circuitIdentifier == "Memory(AVG)" || circuitIdentifier == "Memory(WRST)";
}

std::string Decoding::BuildContextDecoderKey(const EncodingBase& encoding, const std::string& circuitIdentifier) {
  if (encoding.HasNoisyInitalization() || encoding.HasNoisyObservables() || encoding.UsesReadoutParityFaultModel() ||
      circuitIdentifier.rfind("Memory(", 0) != 0) {
    return FilesystemPathSanitizer(circuitIdentifier);
  }

  const std::size_t openParen = circuitIdentifier.find('(');
  const std::size_t closeParen = circuitIdentifier.rfind(')');
  if (openParen == std::string::npos || closeParen == std::string::npos || closeParen <= openParen) {
    return "Memory";
  }

  const std::string args = circuitIdentifier.substr(openParen + 1, closeParen - openParen - 1);
  const std::size_t readoutSeparator = args.find('|');
  const std::string readoutArgs = ((readoutSeparator == std::string::npos) ? args : args.substr(readoutSeparator + 1));
  for (const char character : readoutArgs) {
    if (character == 'X' || character == 'Y' || character == 'Z') {
      return std::string("Memory(") + character + ")";
    }
  }
  return "Memory";
}

std::unique_ptr<DecoderBase> Decoding::BuildDecoderForContext(
    const std::string& decoderIdentifier,
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier) {
  auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoderIdentifier);
  (void)decoderArgs;
  if (decoderType == "MWPM") {
    return std::make_unique<MWPM>(encoding, noise, circuitIdentifier);
  }
  throw std::invalid_argument(
      "The specified decoder '" + decoderIdentifier +
      "' has not been implemented or registered in the decoder factory.\n"
      "Please check src/Simulation/Decoding/ for the decoder implementation. And check \n"
      "src/Simulation/Decoding/Decoding.hpp to confirm the specified decoder is registered.\n");
}

void Decoding::SetDiagnosticOutput(std::map<std::string, DecoderDiagnostic>* output) {
  diagnosticOutput = output;
}

DecoderDiagnostic* Decoding::NativeDiagnosticOutput() {
  return diagnosticOutput ? &(*diagnosticOutput)[NATIVE_DECODER_IDENTIFIER] : nullptr;
}
