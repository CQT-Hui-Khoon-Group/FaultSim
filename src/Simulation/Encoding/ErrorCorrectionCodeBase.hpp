////////////////////////////////////////////////////////////
/// @file ErrorCorrectionCodeBase.hpp
/// @brief Header for the base class for quantum error correction codes.
///
/// This file contains the definition of the ErrorCorrectionCodeBase class, which is an
/// abstract base class for quantum error correction codes. It provides a common interface
/// for trial execution, fault-outcome caching, detector extraction, and decoding hooks.
/// Derived classes implement encoding-specific circuits and syndrome bookkeeping.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ERRORCORRECTIONCODEBASE_HPP
#define ERRORCORRECTIONCODEBASE_HPP

#include "EncodingBase.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

class Decoding;
class Noise;
class Simulator;

////////////////////////////////////////////////////////////
/// @struct FaultOutcomeBranchSpec
/// @brief Work item for one non-identity single-fault outcome simulation.
///
/// The fault-outcome generator flattens the localized schedule into these
/// branch specs before parallel simulation. Each spec contains the immutable
/// metadata needed to inject exactly one sampled fault branch into a fresh
/// simulator state.
////////////////////////////////////////////////////////////
struct FaultOutcomeBranchSpec {
  ////////////////////////////////////////////////////////////
  /// @brief Index of the localized fault site in the encoded schedule.
  ////////////////////////////////////////////////////////////
  std::size_t siteIndex = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Circuit operation location where this branch is injected.
  ////////////////////////////////////////////////////////////
  CircuitLocation circuitLocation;

  ////////////////////////////////////////////////////////////
  /// @brief Non-identity operation label injected for this branch.
  ////////////////////////////////////////////////////////////
  std::string operationLabel;

  ////////////////////////////////////////////////////////////
  /// @brief Fault slot within a schedule cycle (0 = pre, 1 = post).
  ////////////////////////////////////////////////////////////
  int prePostSlot = 1;

  ////////////////////////////////////////////////////////////
  /// @brief Serialized label-table index corresponding to @c operationLabel.
  ////////////////////////////////////////////////////////////
  std::uint16_t operationLabelIndex = 0;
};

////////////////////////////////////////////////////////////
/// @class ErrorCorrectionCodeBase
/// @brief Abstract base class for quantum error correction codes.
///
/// The ErrorCorrectionCodeBase class provides a common interface for implementing
/// quantum error correction codes. Derived classes own encoded-circuit construction and
/// syndrome/detector logic; this base supplies @c Run, fault-outcome generation from
/// localized sampling distributions, and shared decoding helpers.
////////////////////////////////////////////////////////////
class ErrorCorrectionCodeBase : public EncodingBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for the ErrorCorrectionCodeBase class.
    ///
    /// Registers @c MWPM alongside the native decoder in @c supportedDecoderIdentifiers.
    ///
    /// @param encodingIdentifier The identifier for the encoding scheme.
    /// @param simulatorIdentifier Quantum simulator backend (@c StabilizerState, @c StateVector, @c DensityMatrix).
    ////////////////////////////////////////////////////////////
    ErrorCorrectionCodeBase(
        const std::string& encodingIdentifier,
        const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for the base class.
    ////////////////////////////////////////////////////////////
    virtual ~ErrorCorrectionCodeBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Runs the ECC with the given noise and decoding backends.
    ///
    /// Evolves the encoded circuit, optionally initializes algorithmic decoders from
    /// cached fault outcomes, and records trial expectations per decoder and circuit id.
    ///
    /// @param noise Fault localization and channel sampling for trial evolution.
    /// @param decoding Decoder registry (native and/or MWPM, etc.).
    /// @param simulatorIdentifier Quantum simulator backend for trial evolution.
    /// @return Trial data keyed by decoder id then circuit configuration id.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, std::unordered_map<std::string, TrialData>> Run(
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier = "StabilizerState") override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes syndrome defects and builds per-decoder logical measurement registers.
    ///
    /// @param decoding Decoder registry (must be initialized when MWPM is requested).
    /// @param state Simulator after body and observable evolution.
    /// @param observable Pauli operator row used for readout axes.
    /// @return Map from decoder identifier to logical-qubit outcome signs (+1 / -1).
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Joint Pauli observable expectation per decoder on @p state.
    ///
    /// @param decoding Decoder registry.
    /// @param state Simulator after encoded body evolution (ideal observable circuits evolved inside).
    /// @param initialization Logical preparation label for ideal observable circuit lookup.
    /// @param observable Non-empty Pauli observable row.
    /// @return Map from decoder identifier to Pauli expectation.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves correction capacity details for the error correction scheme.
    ///
    /// @return @c codeDistances (Pauli error type to code distance).
    ////////////////////////////////////////////////////////////
    const std::unordered_map<char, std::uint16_t>& GetCorrectionCapacities() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves fault outcomes for the default initialization of this encoding.
    ///
    /// @param noise The noise object (localization must already be initialized).
    /// @param circuitIdentifier Circuit layout identifier used for cache paths.
    /// @return Cached or freshly generated fault events for the first configured initialization.
    ////////////////////////////////////////////////////////////
    virtual const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& circuitIdentifier) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves fault outcomes for a specific logical initialization.
    ///
    /// Uses per-initialization cache keys when @c noisyObservables is false; otherwise
    /// shares one table per experiment.
    ///
    /// @param noise The noise object (localization must already be initialized).
    /// @param circuitIdentifier Circuit layout identifier used for cache paths.
    /// @param initialization Pauli eigenstate label for the logical register.
    /// @return Cached or freshly generated fault events for @p initialization.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomesForInit(
        const Noise& noise,
        const std::string& circuitIdentifier,
        const PauliEigenstate& initialization) const;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Finalizes one evolved attempt and decides whether it is accepted.
    ///
    /// The default implementation accepts every attempt. Rejection-capable error
    /// detection codes may evolve ideal terminal checks on @p state and return
    /// @c false to make @c Run discard the attempt and sample a fresh fault
    /// configuration.
    ///
    /// @param state Simulator after encoded body evolution and before observable readout.
    /// @param initialization Logical preparation used for this evolved body state.
    /// @return @c true when the attempt should be retained; otherwise @c false.
    ////////////////////////////////////////////////////////////
    virtual bool FinalizeAttemptAndCheckAcceptance(
        Simulator& state,
        const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Maps a logical Pauli observable to physical coordinates for @c PeekPauliExpectation.
    ///
    /// Default returns @p observable unchanged (logical coordinates match physical qubits).
    ///
    /// @param observable Logical Pauli observable.
    /// @return Joint encoded Pauli on simulator qubit coordinates.
    ////////////////////////////////////////////////////////////
    virtual PauliOperator EncodeObservable(
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Lists detectors whose measured syndrome disagrees with the predicted frame.
    ///
    /// @param state Simulator after fault insertion and circuit evolution.
    /// @return Detector identities that fired relative to the encoding's predicted signs.
    ////////////////////////////////////////////////////////////
    virtual std::vector<Detector> ExtractDetectorFlips(
        const Simulator& state) const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Lists detector flips relative to decoder-training baseline.
    ///
    /// Default encodings use raw detector flips. Encodings with deterministic
    /// clean detector activity may override this to subtract a clean baseline
    /// for the provided logical initialization.
    ///
    /// @param state Simulator after fault insertion and circuit evolution.
    /// @param referenceInitialization Logical preparation label.
    /// @return Detector identities used as decoder defects.
    ////////////////////////////////////////////////////////////
    virtual std::vector<Detector> ExtractDecoderDetectorFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Maps logical observables to Pauli flip labels after a fault trial.
    ///
    /// @param state Simulator after observable readout evolution.
    /// @param referenceInitialization Preparation used to set expected logical eigenvalues.
    /// @return Logical coordinates to Pauli letters when a flip occurred; empty if none.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<QubitCoordinates, std::vector<char>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Merges decoder corrections with measured logical registers.
    ///
    /// @param decodedFlipsByDecoder Pauli corrections per decoder id.
    /// @param state Simulator after observable measurement.
    /// @param observable Observable row used for logical readout axes.
    /// @return Per-decoder logical measurement registers after applying corrections.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> ApplyDecodedCorrections(
        const std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>>& decodedFlipsByDecoder,
        const Simulator& state,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates fault outcomes by enumerating non-identity channel branches.
    ///
    /// For each localized site, reads @c GetSamplingDistribution and simulates every
    /// branch with label other than @c I and positive probability.  In non-verbose
    /// mode, flattened branches are simulated in parallel and then written back in
    /// deterministic branch order.
    ///
    /// @param noise The noise object (localization must already be initialized).
    /// @param initialization Logical preparation label for ideal-state setup.
    /// @param observable Logical observable used when extracting detector and logical flips.
    /// @return Fault hypergraph columns for decoder initialization.
    /// @note Encoding must have completed @c EncodeCircuit before calling this function.
    ////////////////////////////////////////////////////////////
    std::vector<FaultEvent> ComputeFaultOutcomes(
        const Noise& noise,
        const PauliEigenstate& initialization,
        const PauliOperator& observable);

    ////////////////////////////////////////////////////////////
    /// @brief Enumerates exact measurement outcomes for one non-identity fault label.
    ///
    /// @param branch Fault branch metadata to inject into a fresh simulator state.
    /// @param noise Noise model used for circuit evolution.
    /// @param initialization Logical preparation label for observable circuit lookup.
    /// @param referenceInitialization Logical preparation used for decoder flip extraction.
    /// @param observable Logical observable being sampled.
    /// @param simulatorIdentifier Quantum simulator backend.
    /// @param extractionMutex Guards extraction hooks that are not safe to call concurrently.
    /// @return Fault event containing every distinct conditioned detector/logical outcome class.
    ////////////////////////////////////////////////////////////
    FaultEvent BuildFaultOutcomeBranch(
        const FaultOutcomeBranchSpec& branch,
        const Noise& noise,
        const PauliEigenstate& initialization,
        const PauliEigenstate& referenceInitialization,
        const PauliOperator& observable,
        const std::string& simulatorIdentifier,
        std::mutex& extractionMutex);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves fault outcomes for a fully normalized cache context.
    ///
    /// @param noise Noise model with initialized localization.
    /// @param circuitIdentifier Circuit identifier used for cache namespacing.
    /// @param initialization Logical preparation context for fault-outcome extraction.
    /// @param observable Logical observable context for detector/logical flip extraction.
    /// @return Cached or newly generated fault events for the context.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomesForContext(
        const Noise& noise,
        const std::string& circuitIdentifier,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads fault outcomes from a cache file.
    ///
    /// @param faultOutcomesPath Path to the cached fault-outcomes binary file.
    /// @return Deserialized fault events.
    ////////////////////////////////////////////////////////////
    static std::vector<FaultEvent> LoadFaultOutcomes(
        const std::filesystem::path& faultOutcomesPath);

    ////////////////////////////////////////////////////////////
    /// @brief Saves fault outcomes to a cache file.
    ///
    /// @param faultOutcomesPath Path to the cached fault-outcomes binary file.
    /// @param faultOutcomesToSave The fault events to save.
    ////////////////////////////////////////////////////////////
    static void SaveFaultOutcomes(
        const std::filesystem::path& faultOutcomesPath,
        const std::vector<FaultEvent>& faultOutcomesToSave);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a filesystem-safe cache key for a Pauli initialization map.
    ///
    /// @param initialization Logical preparation eigenstate per qubit coordinate.
    /// @return Sanitized string key for per-init fault-outcome directories.
    ////////////////////////////////////////////////////////////
    static std::string BuildInitializationCacheKey(
        const PauliEigenstate& initialization);

    ///////////////////////////////////////////
    /// @brief Maps error types to their respective code distances.
    ///////////////////////////////////////////
    std::unordered_map<char, std::uint16_t> codeDistances;

    ///////////////////////////////////////////
    /// @brief Detectors registered during encoded-circuit construction.
    ///////////////////////////////////////////
    std::vector<Detector> detectors;

    ///////////////////////////////////////////
    /// @brief In-memory fault-outcome tables keyed by normalized cache context.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::string, std::vector<FaultEvent>> faultOutcomesByInitKey;

    ///////////////////////////////////////////
    /// @brief Most recently selected fault-outcome table (mutable cache alias).
    ///////////////////////////////////////////
    mutable std::vector<FaultEvent> faultOutcomes;
};

////////////////////////////////////////////////////////////
/// @brief Checks whether any fault outcome contains detector flips.
///
/// @param faultEvents Fault events to inspect.
/// @return Whether at least one outcome has a detector column.
////////////////////////////////////////////////////////////
bool FaultOutcomesContainDetectorColumn(
    const std::vector<FaultEvent>& faultEvents);

////////////////////////////////////////////////////////////
/// @brief Builds a canonical detector key for fault-outcome cache validation.
///
/// @param detector Detector identity to serialize.
/// @return Deterministic detector key.
////////////////////////////////////////////////////////////
std::string FaultOutcomeDetectorKey(
    const Detector& detector);

////////////////////////////////////////////////////////////
/// @brief Returns the fault-channel arity represented by a localized site.
///
/// @param noise Noise object whose two-qubit-channel setting is active.
/// @param circuitLocation Localized circuit operation.
/// @return @c 2 for genuine two-qubit fault channels; otherwise @c 1.
////////////////////////////////////////////////////////////
int FaultOutcomeChannelArity(
    const Noise& noise,
    const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Builds a canonical location key for a fault outcome.
///
/// @param circuitLocation Circuit location to serialize.
/// @return Deterministic location key.
////////////////////////////////////////////////////////////
std::string FaultOutcomeLocationKey(
    const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Builds a canonical event key from location and fault label.
///
/// @param circuitLocation Circuit location where the fault is inserted.
/// @param operationLabel Stabilizer-channel operation label.
/// @return Deterministic event key.
////////////////////////////////////////////////////////////
std::string FaultOutcomeEventKey(
    const CircuitLocation& circuitLocation,
    const std::string& operationLabel);

////////////////////////////////////////////////////////////
/// @brief Lists operation labels required in a single-fault outcome table.
///
/// Single-qubit-only localization uses all single-qubit stabilizer-channel
/// labels. Genuine two-qubit localization uses the active channel
/// decomposition for the localized site.
///
/// @param noise Noise object whose channel/localization settings are active.
/// @param circuitLocation Localized circuit operation.
/// @param channelIndex Channel index assigned to the localized site.
/// @param configuredPhysicalMetricValue Configured localization multiplier or absolute value.
/// @param noiseParameter Current configured physical noise parameter.
/// @return Sorted non-identity operation labels.
////////////////////////////////////////////////////////////
std::vector<std::string> FaultOutcomeOperationLabels(
    const Noise& noise,
    const CircuitLocation& circuitLocation,
    std::uint8_t channelIndex,
    double configuredPhysicalMetricValue,
    double noiseParameter);

////////////////////////////////////////////////////////////
/// @brief Verifies a cached fault table covers the active localization.
///
/// @param faultEvents Cached fault events.
/// @param noise Noise object whose localization defines expected sites.
/// @return Whether every required single-fault event is present.
////////////////////////////////////////////////////////////
bool FaultOutcomeCacheCoversLocalization(
    const std::vector<FaultEvent>& faultEvents,
    const Noise& noise);

////////////////////////////////////////////////////////////
/// @brief Verifies cached fault outcomes cover the registered detector model.
///
/// @param faultEvents Cached fault events.
/// @param registeredDetectors Detector model built by the encoding.
/// @return Whether the detector model is represented by the cache.
////////////////////////////////////////////////////////////
bool FaultOutcomeCacheMatchesDetectorModel(
    const std::vector<FaultEvent>& faultEvents,
    const std::vector<Detector>& registeredDetectors);

////////////////////////////////////////////////////////////
/// @brief Adds tiny artificial boundary columns for missing one-detector nodes.
///
/// @param faultEvents Fault-event table to extend.
/// @param registeredDetectors Detector model built by the encoding.
////////////////////////////////////////////////////////////
void AddMissingDetectorBoundaryFaultEvents(
    std::vector<FaultEvent>& faultEvents,
    const std::vector<Detector>& registeredDetectors);

////////////////////////////////////////////////////////////
/// @brief Builds a dense sign-sensitive initialization key over sorted logical qubits.
///
/// Missing initialization entries default to @c +Z. Positive signs are omitted;
/// negative signs use a leading underscore before the Pauli letter.
///
/// @param logicalQubits Logical register coordinates.
/// @param initialization Initialization label to encode.
/// @return Filesystem-safe dense Pauli string key.
////////////////////////////////////////////////////////////
std::string BuildDensePauliEigenstateCacheKey(
    const std::vector<QubitCoordinates>& logicalQubits,
    const PauliEigenstate& initialization);

////////////////////////////////////////////////////////////
/// @brief Builds a dense signless observable key over sorted logical qubits.
///
/// Missing observable entries default to @c Z and the observable eigenspace sign
/// is intentionally ignored.
///
/// @param logicalQubits Logical register coordinates.
/// @param observable Observable label to encode.
/// @return Filesystem-safe dense Pauli string key.
////////////////////////////////////////////////////////////
std::string BuildDenseObservableCacheKey(
    const std::vector<QubitCoordinates>& logicalQubits,
    const PauliOperator& observable);

////////////////////////////////////////////////////////////
/// @brief Builds the circuit cache segment shared by fault outcomes and MWPM.
///
/// All @c Memory(...) circuits collapse to @c Memory; other circuits keep their
/// standard filesystem-safe identifier.
///
/// @param circuitIdentifier Circuit identifier to normalize.
/// @return Filesystem-safe circuit cache key.
////////////////////////////////////////////////////////////
std::string BuildDecodingCircuitCacheKey(
    const std::string& circuitIdentifier);

////////////////////////////////////////////////////////////
/// @brief Builds the channel-only cache key used for MWPM topology.
///
/// @param noise Noise object whose channel identifier is active.
/// @return Filesystem-safe channel key without localization or metric.
////////////////////////////////////////////////////////////
std::string BuildNoiseChannelCacheKey(
    const Noise& noise);

////////////////////////////////////////////////////////////
/// @brief Builds the fault-outcome model segment for the active localization.
///
/// Single-qubit stabilizer-expanded localization uses
/// @c SingleQubitStabilizerFaults. Genuine two-qubit channel localization uses
/// the noise-channel key.
///
/// @param noise Noise object whose localization/channel settings are active.
/// @return Filesystem-safe fault model key.
////////////////////////////////////////////////////////////
std::string BuildFaultOutcomeModelCacheKey(
    const Noise& noise);

////////////////////////////////////////////////////////////
/// @brief Builds the in-memory key for one init/observable cache context.
///
/// @param encoding Encoding owning logical qubits and SPAM mode flags.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @return Stable context key for in-memory cache lookup.
////////////////////////////////////////////////////////////
std::string BuildFaultOutcomeContextCacheKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable);

////////////////////////////////////////////////////////////
/// @brief Resolves configured init/observable rows for a requested circuit id.
///
/// Each tuple is @c {initialization, observable, configuredCircuitId}. Memory
/// aggregate and component identifiers match through their shared @c Memory
/// cache key.
///
/// @param encoding Encoding whose configured rows are inspected.
/// @param circuitIdentifier Requested circuit id; empty means all rows.
/// @return Matching configured cache contexts.
////////////////////////////////////////////////////////////
std::vector<std::tuple<PauliEigenstate, PauliOperator, std::string>> ResolveFaultOutcomeCacheContexts(
    const EncodingBase& encoding,
    const std::string& circuitIdentifier);

////////////////////////////////////////////////////////////
/// @brief Builds the full path to one fault-outcome binary cache.
///
/// @param encoding Encoding owning the cache.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @return Full @c FaultOutcomes.bin path under @c Resources/Encodings.
////////////////////////////////////////////////////////////
std::filesystem::path BuildFaultOutcomeCachePath(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable);

////////////////////////////////////////////////////////////
/// @brief Builds the full MWPM topology cache root for one context.
///
/// @param encoding Encoding owning the cache.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @return Directory containing @c Topology.bin.
////////////////////////////////////////////////////////////
std::filesystem::path BuildMWPMTopologyCacheRoot(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable);

////////////////////////////////////////////////////////////
/// @brief Builds the stored MWPM topology context key for stale-cache rejection.
///
/// @param encoding Encoding owning the cache.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @return Stable topology context key.
////////////////////////////////////////////////////////////
std::string BuildMWPMTopologyCacheContextKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable);

#endif  // ERRORCORRECTIONCODEBASE_HPP
