////////////////////////////////////////////////////////////
/// @file ErrorCorrectionCodeBase.hpp
/// @brief Header for the base class for quantum error correction codes.
///
/// This file contains the definition of the ErrorCorrectionCodeBase class, which is an
/// abstract base class for quantum error correction codes. It provides a common interface
/// for trial execution, fault-outcome caching, detector extraction, and decoding hooks.
/// Derived classes implement encoding-specific circuits and syndrome bookkeeping.
/// Structural noise-support analysis selects relevant error-sector distances when
/// independent localized faults permit certification; other circuits remain conservative.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ERROR_CORRECTION_CODE_BASE_HPP
#define ERROR_CORRECTION_CODE_BASE_HPP

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "EncodingBase.hpp"

class Decoding;
class Noise;
class Simulator;

////////////////////////////////////////////////////////////
/// @brief Largest distance of a Pauli expectation from +1 or -1 at which a readout counts as deterministic.
////////////////////////////////////////////////////////////
inline constexpr double DETERMINISTIC_EXPECTATION_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @struct FaultOutcomeBranchSpec
/// @brief Work item for one literal single-site calibration operation.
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
    /// @copydoc EncodingBase::TraceFaultConfiguration
    ////////////////////////////////////////////////////////////
    CircuitExecutionTrace TraceFaultConfiguration(
        const std::string& circuitConfig,
        const SampledFaultConfiguration& faults,
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Constructor for the ErrorCorrectionCodeBase class.
    ///
    /// @param encodingIdentifier The identifier for the encoding scheme.
    ////////////////////////////////////////////////////////////
    ErrorCorrectionCodeBase(const std::string& encodingIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for the base class.
    ////////////////////////////////////////////////////////////
    virtual ~ErrorCorrectionCodeBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Runs the error-correcting code with the given noise and decoding backends.
    ///
    /// Evaluates shared proposals on all initializations until each has accepted or the attempt limit is reached.
    /// All outcomes and extra acceptances are retained per decoder and circuit id. The decoder registry
    /// must already be configured by the caller.
    ///
    /// @param noise Fault localization and channel sampling for trial evolution.
    /// @param decoding Decoder registry, such as the native decoder or minimum-weight perfect matching (MWPM).
    /// @param simulatorIdentifier Quantum simulator backend for trial evolution.
    /// @return Accepted trial vectors, rejected attempts and shared-proposal membership.
    ////////////////////////////////////////////////////////////
    EncodingRunResult Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier = "StabilizerState")
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes syndrome defects and builds per-decoder logical measurement registers.
    ///
    /// @param decoding Decoder registry (must be initialized when MWPM is requested).
    /// @param state Simulator after body and observable evolution.
    /// @param observable Pauli operator row used for readout axes.
    /// @param initialization Preparation axes for fidelity readout; omitted entries mean +Z.
    /// @return Map from decoder identifier to logical-qubit outcome signs (+1 / -1).
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, QubitOutcomes> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) = 0;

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
    /// @brief Gets the code distance for each Pauli component; correction capacity must be derived separately.
    ///
    /// @return @c codeDistances (Pauli error type to code distance).
    ////////////////////////////////////////////////////////////
    const std::unordered_map<char, std::uint16_t>& GetCodeDistances() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Gets certified error sectors for independent localized faults.
    ///
    /// Follows the X and Z parts of every active one- and two-qubit fault support across the complete target grid
    /// through the circuit; parts that reach the measurement of a reset qubit only flip syndrome bits and are dropped.
    /// No probability cutoff excludes support. Controlled-NOT (CNOT), CX, CZ and SWAP propagate parts exactly; any
    /// other two-qubit gate gives both parts to both operands when either operand carries a part. Unrecognized
    /// single-qubit operations and fault labels, sites of other arity, noisy preparation/readout, multi-block or
    /// multi-part layouts, and equal X/Z distances return both sectors.
    ///
    /// @param noise Prepared localization, placement, and target range.
    /// @param circuitIdentifier Requested constituent context.
    /// @return X/Z components; Y contributes both, including logical-only errors.
    /// @throws std::runtime_error If resolving the active channel support fails.
    ////////////////////////////////////////////////////////////
    std::set<char> GetRelevantErrorTypes(const Noise& noise, const std::string& circuitIdentifier) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves fault outcomes for the resolved circuit/initialization/observable contexts.
    ///
    /// @param noise The noise object (localization must already be initialized).
    /// @param circuitIdentifier Circuit layout identifier used for cache paths.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return The shared working table, populated from the resolved contexts, or empty if none.
    ///         Subsequent fault-outcome retrieval can replace its contents.
    /// @throws std::invalid_argument If constituent contexts assign different effects to one physical event.
    ////////////////////////////////////////////////////////////
    virtual const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Owned calibration tables with their preparation and measurement contexts.
    ///
    /// Each tuple holds initialization, observable, circuit identifier and physical events.
    ////////////////////////////////////////////////////////////
    using FaultOutcomeContextTable = std::tuple<PauliEigenstate, PauliOperator, std::string, std::vector<FaultEvent>>;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves each requested calibration context without pooling physical probabilities.
    ///
    /// @param noise Initialized noise localization.
    /// @param circuitIdentifier Requested context or aggregate memory identifier.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Owned context tables, safe across later calibration retrievals.
    ////////////////////////////////////////////////////////////
    std::vector<FaultOutcomeContextTable> GetFaultOutcomeContextTables(
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const;

    ////////////////////////////////////////////////////////////
    /// @brief Describes the encoding's whole resolved detector model without generating fault outcomes.
    ///
    /// Includes circuit layouts, detectors, readouts, register mappings and the ideal preparation
    /// tableaus/measurements of every state prepared so far. It therefore grows during training.
    ///
    /// @return Exact model description, or empty when ideal states are not stabilizer states.
    ////////////////////////////////////////////////////////////
    std::string GetDecoderCacheIdentity() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the detectors registered on this encoding so far.
    ///
    /// @return Registered detectors; training can add terminal detectors.
    ////////////////////////////////////////////////////////////
    const std::vector<Detector>& GetRegisteredDetectors() const;

    ////////////////////////////////////////////////////////////
    /// @brief Identifies what determines a saved fault table or decoder setup.
    ///
    /// Covers circuit layouts, the preparations of @p initializations and the ordered fault sites.
    /// Other states' preparations, readouts, contexts and detectors bound during training are excluded,
    /// so aggregate and single-state experiments of one state agree before and after training.
    /// Strength-dependent weights are excluded; operation support and placement are retained.
    /// Non-stabilizer ideal states are described in the calibration backend on a copy.
    ///
    /// @param noise Initialized noise localization supplying sites and fault operations.
    /// @param initializations Logical states covered by the saved table or setup.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Exact calibration identity, independent of probability-only weight changes.
    ////////////////////////////////////////////////////////////
    std::string GetFaultCalibrationIdentity(
        const Noise& noise,
        const std::vector<PauliEigenstate>& initializations,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves fault outcomes for a specific logical initialization.
    ///
    /// Selects the first resolved context matching the initialization, or uses a fidelity
    /// context when no match exists. Initialization remains part of the key in both readout modes.
    ///
    /// @param noise The noise object (localization must already be initialized).
    /// @param circuitIdentifier Circuit layout identifier used for cache paths.
    /// @param initialization Pauli eigenstate label for the logical register.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Cached or freshly generated fault events for @p initialization.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomesForInit(
        const Noise& noise,
        const std::string& circuitIdentifier,
        const PauliEigenstate& initialization,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const;

    ////////////////////////////////////////////////////////////
    /// @brief Calculates the joint detector/logical distribution of explicit literal faults.
    ///
    /// Does not multiply by occurrence probabilities or write fault-outcome caches.
    /// Executes combined faults jointly; singleton outcomes cannot simply be convolved.
    /// Like ordinary extraction, this mutates encoding extraction bookkeeping and
    /// must not run concurrently on the same encoding instance.
    ///
    /// @param faultConfiguration Fixed localized site and operation indices, including placement.
    /// @param noise Initialized localization used to validate and execute the configuration.
    /// @param initialization Logical reference preparation.
    /// @param observable Logical observable whose ideal readout circuit is used.
    /// @return Conditional outcome probabilities; branch identifiers (IDs) belong only to this configuration.
    /// @throws std::logic_error If the encoding has not been initialized.
    /// @throws std::invalid_argument If location, label, cycle, or placement indices disagree.
    /// @throws std::runtime_error If conditioned measurement branches fail the affine consistency checks.
    ////////////////////////////////////////////////////////////
    std::vector<FaultOutcome> ComputeFaultConfigurationOutcomes(
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise,
        const PauliEigenstate& initialization,
        const PauliOperator& observable);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Whether this encoding supplies exact symbolic detector/readout expressions.
    ///
    /// @return False by default, which selects conditioned-branch calibration.
    ////////////////////////////////////////////////////////////
    virtual bool UsesSymbolicFaultCalibration() const {
      return false;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Supplies joint parity expressions after a single symbolic faulty execution.
    ///
    /// Each pair labels one output bit with the detector or correction letters it toggles.
    ///
    /// @param state Final analyzed stabilizer state, including required logical projections.
    /// @param initialization Reference preparation used by ordinary extraction.
    /// @param reference Concrete output of the reference trajectory, fixing constant signs.
    /// @return Correlated detector/logical expressions; never independent marginal probabilities.
    /// @throws std::logic_error If the encoding does not override this function; the base supplies no parities.
    ////////////////////////////////////////////////////////////
    virtual std::vector<std::pair<FaultOutcome, AffineBit>> ExtractSymbolicFaultParities(
        const Simulator& state,
        const PauliEigenstate& initialization,
        const FaultOutcome& reference) const;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves one attempt while conditioning designated acceptance checks.
    ///
    /// The default implementation executes the prepared encoded body and returns one. Overrides may
    /// condition checks during evolution and perform terminal checks. A positive result
    /// accompanies a state on the passing trajectory; a zero result requires discarding it.
    /// Run accepts this trajectory with the returned probability; a rejection is recorded and the next shared
    /// proposal is evaluated on every initialization. Unrelated measurements remain stochastic.
    ///
    /// @param state Prepared simulator state updated by encoded body evolution.
    /// @param initialization Logical preparation for the attempt.
    /// @param faultConfiguration Fault configuration to apply during evolution.
    /// @param noise Configured noise and operation-placement policy.
    /// @param endingCycleIndex Exclusive end of the encoded body before observable readout.
    /// @return Product of conditional acceptance-check probabilities in [0, 1].
    ////////////////////////////////////////////////////////////
    virtual double EvolveAttemptAndConditionOnAcceptance(
        Simulator& state,
        const PauliEigenstate& initialization,
        const SampledFaultConfiguration& faultConfiguration,
        Noise& noise,
        std::size_t endingCycleIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the active extraction reference or the ordinary cached preparation.
    ///
    /// During synchronized fault extraction, derived detector bookkeeping must use
    /// this calibration reference independently of ordinary trial initialization caches.
    ///
    /// @param initialization Logical preparation whose cached state is requested outside extraction.
    /// @return Reference state, or nullptr when no ordinary preparation is cached.
    ////////////////////////////////////////////////////////////
    const Simulator* GetDetectorReferenceState(const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Non-owning reference valid only inside the synchronized outcome-extraction scope.
    ////////////////////////////////////////////////////////////
    const Simulator* activeFaultOutcomeReferenceState = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Preparation/readout key valid only during synchronized fault extraction.
    ////////////////////////////////////////////////////////////
    const std::pair<PauliEigenstate, PauliOperator>* activeFaultOutcomeReadout = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Maps a logical Pauli observable to physical coordinates for @c PeekPauliExpectation.
    ///
    /// Default returns @p observable unchanged (logical coordinates match physical qubits).
    ///
    /// @param observable Logical Pauli observable.
    /// @return Joint encoded Pauli on simulator qubit coordinates.
    ////////////////////////////////////////////////////////////
    virtual PauliOperator EncodeObservable(const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves random logical readout as part of conditioned fault-outcome extraction.
    ///
    /// The default implementation measures only nondeterministic encoded logical Paulis using existing data qubits.
    /// Basis changes and parity-accumulation gates are undone after measurement;
    /// the measurement collapse is retained. Detector extraction must precede this ideal readout.
    /// This helper is not used by ordinary Monte Carlo trials.
    ///
    /// @param state Post-circuit extraction state with an active conditioned-measurement session.
    /// @param initialization Logical axes whose signs are used by ExtractObservableFlips.
    ////////////////////////////////////////////////////////////
    virtual void ResolveFaultOutcomeLogicalMeasurements(Simulator& state, const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a nondeterministic encoded Pauli during conditioned calibration.
    ///
    /// Deterministic expectations are left unchanged. Otherwise, measures the joint parity
    /// on existing data qubits, then undoes the basis changes and parity-accumulation gates.
    /// The measurement collapse and its conditioned branch remain; no detector is added.
    ///
    /// @param state Calibration state with an active conditioned-measurement session.
    /// @param pauli Encoded Pauli whose eigenstate branch must be resolved.
    /// @throws std::logic_error If a nondeterministic Pauli has empty nonidentity support.
    ////////////////////////////////////////////////////////////
    static void ResolveFaultOutcomePauliMeasurement(Simulator& state, const PauliOperator& pauli);

    ////////////////////////////////////////////////////////////
    /// @brief Lists detectors whose measured syndrome disagrees with the predicted frame.
    ///
    /// @param state Simulator after fault insertion and circuit evolution.
    /// @return Detector identities that fired relative to the encoding's predicted signs.
    ////////////////////////////////////////////////////////////
    virtual std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const = 0;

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
    virtual QubitPauliCorrections ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a StabilizerState calibration reference without replacing execution states.
    ///
    /// Rebuilds non-stabilizer ideal preparation on an encoding copy to preserve
    /// the live detector model and preparation-round metadata.
    /// Non-parity preparation preludes are constructed before parallel fault workers.
    ///
    /// @param noise Noise model used to describe ideal preparation.
    /// @param initialization Logical preparation to reproduce.
    /// @return Stabilizer reference; noisy parity-model preparation starts with a fresh register.
    ////////////////////////////////////////////////////////////
    Simulator MakeFaultCalibrationReference(const Noise& noise, const PauliEigenstate& initialization);

    ////////////////////////////////////////////////////////////
    /// @brief Prepares immutable calibration batches against the extraction backend.
    ///
    /// @param referenceState Calibration reference shared by fault workers.
    /// @param initialization Key selecting coordinate registration for noisy preparation.
    /// @return Backend-compatible batches, or null when preparation uses the layout path.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const PreparedEncodingCircuits> PrepareFaultCalibrationCircuits(
        const Simulator& referenceState,
        const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates fault outcomes by enumerating literal calibration branches.
    ///
    /// Enumerates every FaultOutcomeOperationLabels() label at each localized site against a dedicated
    /// StabilizerState reference that leaves cached ordinary-trial states unchanged. Outside verbose mode,
    /// branches run in parallel with synchronized extraction and error handling. Artificial boundary events
    /// are added afterward.
    ///
    /// @param noise The noise object (localization must already be initialized).
    /// @param initialization Logical preparation label for ideal-state setup.
    /// @param observable Logical observable used when extracting detector and logical flips.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Fault hypergraph columns for decoder initialization.
    /// @throws std::runtime_error If the localized schedule and multiplier lists differ in length, or an operation
    ///         label is not in the serialized label table.
    /// @note Encoding must have completed @c EncodeCircuit before calling this function.
    ////////////////////////////////////////////////////////////
    std::vector<FaultEvent> ComputeFaultOutcomes(
        const Noise& noise,
        const PauliEigenstate& initialization,
        const PauliOperator& observable,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

    ////////////////////////////////////////////////////////////
    /// @brief Enumerates exact measurement outcomes for one literal operation label.
    ///
    /// Uses one symbolic execution when the encoding supplies output expressions;
    /// otherwise reconstructs affine effects using conditioned measurement probes.
    /// Neither path enumerates every raw measurement string.
    ///
    /// @param branch Fault branch metadata to inject into a fresh simulator state.
    /// @param noise Noise model used for circuit evolution.
    /// @param initialization Logical preparation label for observable circuit lookup.
    /// @param referenceInitialization Logical preparation used for decoder flip extraction.
    /// @param observable Logical observable being sampled.
    /// @param simulatorIdentifier Quantum simulator backend.
    /// @param referenceState Dedicated ideal state using the requested extraction backend.
    /// @param extractionMutex Guards extraction hooks that are not safe to call concurrently.
    /// @param calibrationCircuits Immutable extraction-backend batches, or null for layout execution.
    /// @param cleanReadoutReference Optional immutable clean output shared by the fault batch.
    /// @return Fault event containing every distinct conditioned detector/logical outcome class.
    ////////////////////////////////////////////////////////////
    FaultEvent BuildFaultOutcomeBranch(
        const FaultOutcomeBranchSpec& branch,
        const Noise& noise,
        const PauliEigenstate& initialization,
        const PauliEigenstate& referenceInitialization,
        const PauliOperator& observable,
        const std::string& simulatorIdentifier,
        const Simulator& referenceState,
        std::mutex& extractionMutex,
        const PreparedEncodingCircuits* calibrationCircuits,
        const Simulator* cleanReadoutReference = nullptr);

    ////////////////////////////////////////////////////////////
    /// @brief Reconstructs the affine measurement-outcome distribution of a fixed Clifford configuration.
    ///
    /// Encodings with symbolic parity hooks execute once and enumerate the image
    /// of the affine output map. Other encodings run zero, basis, and all-minus
    /// branch probes; random decisions are local to each fault configuration.
    /// Nondeterministic logical readout is measured after detector extraction and
    /// included in the conditional branches with its branch probability.
    ///
    /// @param faultConfiguration Literal single- or multi-fault insertion.
    /// @param noise Noise localization used to execute inserted operations.
    /// @param initialization Key selecting the ideal logical readout circuit.
    /// @param referenceInitialization Preparation used by detector/logical extraction hooks.
    /// @param observable Logical readout observable.
    /// @param simulatorIdentifier Stabilizer extraction backend.
    /// @param referenceState Dedicated ideal initialization in that backend.
    /// @param extractionMutex Serializes mutable extraction hooks.
    /// @param calibrationCircuits Immutable extraction-backend batches, or null for layout execution.
    /// @param cleanReadoutReference Optional immutable clean output shared by a calibration batch.
    /// @return Complete conditional parity classes, with configuration-local branch IDs.
    /// @throws std::runtime_error If branch counts, positions, probabilities, or parity
    ///         responses fail the fixed-circuit affine checks.
    ////////////////////////////////////////////////////////////
    std::vector<FaultOutcome> BuildFaultConfigurationOutcomes(
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise,
        const PauliEigenstate& initialization,
        const PauliEigenstate& referenceInitialization,
        const PauliOperator& observable,
        const std::string& simulatorIdentifier,
        const Simulator& referenceState,
        std::mutex& extractionMutex,
        const PreparedEncodingCircuits* calibrationCircuits,
        const Simulator* cleanReadoutReference = nullptr);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves fault outcomes for a fully normalized cache context.
    ///
    /// Reuses in-memory outcomes only when they cover the active localization.
    /// Disk-loaded outcomes also require a matching detector model. Missing,
    /// invalidated, unreadable, or incompatible caches are regenerated and saved.
    ///
    /// @param noise Noise model with initialized localization.
    /// @param circuitIdentifier Circuit identifier used in the cache path and context key.
    /// @param initialization Logical preparation context for fault-outcome extraction.
    /// @param observable Logical observable context for detector/logical flip extraction.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Cached or newly generated fault events for the context.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomesForContext(
        const Noise& noise,
        const std::string& circuitIdentifier,
        const PauliEigenstate& initialization,
        const PauliOperator& observable,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads fault outcomes from a cache file.
    ///
    /// Reads the native format written by SaveFaultOutcomes(), including the synthetic byte,
    /// and reconstructs branch IDs from outcome order. Regenerate derived caches after
    /// layout changes.
    /// Checks stream failures and detector-family names, but not probability normalization,
    /// allocation bounds, or trailing bytes. Model coverage is checked separately by the caller.
    /// With @p expectedChecksum, the whole file is first hashed from the same open stream that is then parsed, so
    /// the check covers exactly the parsed bytes even when another process replaces the file meanwhile.
    ///
    /// @param faultOutcomesPath Path to the cached fault-outcomes binary file.
    /// @param expectedChecksum 64-bit FNV-1a (Fowler-Noll-Vo) checksum the file must have, as SaveFaultOutcomes()
    ///        returns it; no check without a value.
    /// @return Deserialized fault events.
    /// @throws std::runtime_error If a read fails, the checksum does not match, or a synthetic flag is not zero or one.
    /// @throws std::invalid_argument If a detector-family name is unknown.
    ////////////////////////////////////////////////////////////
    static std::vector<FaultEvent> LoadFaultOutcomes(
        const std::filesystem::path& faultOutcomesPath,
        std::optional<std::uint64_t> expectedChecksum = std::nullopt);

    ////////////////////////////////////////////////////////////
    /// @brief Saves fault outcomes to a cache file.
    ///
    /// Replaces the file with a native uint64_t event count and event records. Each event starts
    /// with a uint8_t synthetic flag (zero or one), followed by the length-prefixed fault label, a uint64_t
    /// cycle, the length-prefixed location label, location coordinates, and outcomes.
    /// Outcomes contain a double probability, detector families with coordinate/cycle lists, and
    /// coordinate-to-Pauli-flip lists. Counts and string lengths are uint32_t, coordinate dimensions
    /// and entries uint16_t, and measurement cycles uint64_t. Branch IDs are implicit in outcome
    /// order. Map entries are sorted by coordinate; event/outcome order is preserved.
    /// Serializes in memory, then replaces the file atomically (WriteFileAtomically()), creating parent
    /// directories, so readers in other processes see either the previous or the complete new file.
    ///
    /// @param faultOutcomesPath Path to the cached fault-outcomes binary file.
    /// @param faultOutcomesToSave The fault events to save.
    /// @return 64-bit FNV-1a (Fowler-Noll-Vo) checksum of the written bytes, which the `.model` record stores.
    /// @throws std::runtime_error If a write fails or a field size exceeds the native format.
    /// @throws std::filesystem::filesystem_error If the folder cannot be created or the rename fails.
    ////////////////////////////////////////////////////////////
    static std::uint64_t SaveFaultOutcomes(
        const std::filesystem::path& faultOutcomesPath,
        const std::vector<FaultEvent>& faultOutcomesToSave);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a filesystem-safe cache key for a Pauli initialization map.
    ///
    /// @param initialization Logical preparation eigenstate per qubit coordinate.
    /// @return Sanitized key identifying @p initialization in in-memory lookup tables.
    ////////////////////////////////////////////////////////////
    static std::string BuildInitializationCacheKey(const PauliEigenstate& initialization);

    ////////////////////////////////////////////////////////////
    /// @brief Maps error types to their respective code distances.
    ////////////////////////////////////////////////////////////
    std::unordered_map<char, std::uint16_t> codeDistances;

    ////////////////////////////////////////////////////////////
    /// @brief Detectors registered during encoded-circuit construction.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> detectors;

    ////////////////////////////////////////////////////////////
    /// @brief In-memory fault-outcome tables keyed by normalized cache context.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::string, std::vector<FaultEvent>> faultOutcomesByInitKey;

    ////////////////////////////////////////////////////////////
    /// @brief Exact prepared-model identities associated with in-memory calibration tables.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::string, std::string> faultOutcomeModels;

    ////////////////////////////////////////////////////////////
    /// @brief Structurally certified support keyed by prepared model, noise, and complete target grid.
    ///
    /// Query access is serialized. This in-memory summary avoids repeated support
    /// analysis during adaptive stopping and bootstrap fits; it has no disk format.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::string, std::set<char>> relevantErrorTypesByIdentity;

    ////////////////////////////////////////////////////////////
    /// @brief Mutable working copy used to return selected fault-outcome data.
    ////////////////////////////////////////////////////////////
    mutable std::vector<FaultEvent> faultOutcomes;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes with the current trial's noise and preparation/readout context.
    ///
    /// @param decoding Configured algorithmic decoders.
    /// @param defects Observed detector flips.
    /// @param initialization Logical preparation.
    /// @param observable Logical readout; empty denotes fidelity.
    /// @return Logical correction/parity tags in each decoder's convention, keyed by decoder.
    /// @throws std::runtime_error If a trial is running and no configured row matches @p initialization and
    ///         @p observable.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, QubitPauliCorrections> DecodeReadoutContext(
        Decoding& decoding,
        const std::vector<Detector>& defects,
        const PauliEigenstate& initialization,
        const PauliOperator& observable);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Noise context scoped to a running trial; null for standalone readout calls.
    ////////////////////////////////////////////////////////////
    const Noise* readoutNoise = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Shared production/diagnostic execution; recording is compiled out for production.
    ///
    /// Production retries postselected failures with fresh faults and seeds. A replay
    /// executes only the saved attempt, including its acceptance decision, and never retries.
    /// Independent observable readouts start from copies of the accepted body state.
    ///
    /// @tparam recordExecution Whether to replay the faults and seed saved in @p trace and record the execution there.
    /// @param noise Configured noise model and localized channel schedule.
    /// @param decoding Configured decoders and their execution context.
    /// @param simulatorIdentifier Simulation backend identifier.
    /// @param trace Optional execution trace populated by the recording specialization.
    /// @return Accepted and rejected trial contributions indexed by decoder and circuit.
    /// @throws std::runtime_error If the encoding is not initialized or an acceptance probability is not finite or
    ///         lies outside [0, 1].
    /// @throws std::invalid_argument If this encoding does not support a configured decoder (CheckDecoderSupport()).
    /// @throws std::out_of_range If the decoded logical registers or expectations hold no entry for a configured
    ///         decoder.
    ////////////////////////////////////////////////////////////
    template <bool recordExecution>
    EncodingRunResult RunImpl(
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        CircuitExecutionTrace* trace);
};

////////////////////////////////////////////////////////////
/// @brief Checks whether any fault outcome contains detector flips.
///
/// @param faultEvents Fault events to inspect.
/// @return Whether at least one outcome has a detector column.
////////////////////////////////////////////////////////////
bool FaultOutcomesContainDetectorColumn(const std::vector<FaultEvent>& faultEvents);

////////////////////////////////////////////////////////////
/// @brief Builds a canonical detector key for fault-outcome cache validation.
///
/// @param detector Detector identity to serialize.
/// @return Deterministic detector key.
////////////////////////////////////////////////////////////
std::string FaultOutcomeDetectorKey(const Detector& detector);

////////////////////////////////////////////////////////////
/// @brief Returns the fault-channel arity represented by a localized site.
///
/// @param noise Noise object whose two-qubit-channel setting is active.
/// @param circuitLocation Localized circuit operation.
/// @return @c 2 for genuine two-qubit fault channels; otherwise @c 1.
////////////////////////////////////////////////////////////
int FaultOutcomeChannelArity(const Noise& noise, const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Builds a canonical location key for a fault outcome.
///
/// @param circuitLocation Circuit location to serialize.
/// @return Deterministic location key.
////////////////////////////////////////////////////////////
std::string FaultOutcomeLocationKey(const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Builds a canonical event key from location and fault label.
///
/// @param circuitLocation Circuit location where the fault is inserted.
/// @param operationLabel Stabilizer-channel operation label.
/// @return Deterministic event key.
////////////////////////////////////////////////////////////
std::string FaultOutcomeEventKey(const CircuitLocation& circuitLocation, const std::string& operationLabel);

////////////////////////////////////////////////////////////
/// @brief Lists operation labels required in a single-fault outcome table.
///
/// Adaptive single-qubit-only localization uses all single-qubit stabilizer-channel
/// labels. Genuine two-qubit localization uses the operations the channel samples at
/// every configured noise point. Channels whose exact decomposition comes from the stable
/// channel-distribution regions, and whose conditional distribution depends on the noise
/// parameter, use the union of stable channel supports needed across the configured noise
/// range so one decoder topology remains valid when weights are refreshed between
/// physical-metric points. Uniform policies use their fixed compact catalogues independently
/// of channel support.
///
/// @param noise Noise object whose channel/localization settings are active.
/// @param circuitLocation Localized circuit operation.
/// @param channelIndex Channel index assigned to the localized site.
/// @param configuredPhysicalMetricValue Configured localization multiplier or absolute value.
/// @param noiseParameter Current physical noise parameter, included in addition
///        to the configured range when positive.
/// @param mode Calibration policy; Adaptive retains the configured channel model.
/// @return Sorted calibration operation labels; uniform policies include identity.
////////////////////////////////////////////////////////////
std::vector<std::string> FaultOutcomeOperationLabels(
    const Noise& noise,
    const CircuitLocation& circuitLocation,
    std::uint8_t channelIndex,
    double configuredPhysicalMetricValue,
    double noiseParameter,
    DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

////////////////////////////////////////////////////////////
/// @brief Verifies a cached fault table covers the active localization.
///
/// @param faultEvents Cached fault events.
/// @param noise Noise object whose localization defines expected sites.
/// @param mode Calibration policy; Adaptive retains the configured channel model.
/// @return Whether every required location/label key is present. Extra events are permitted;
/// outcome probabilities and branch contents are not checked.
////////////////////////////////////////////////////////////
bool FaultOutcomeCacheCoversLocalization(
    const std::vector<FaultEvent>& faultEvents,
    const Noise& noise,
    DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

////////////////////////////////////////////////////////////
/// @brief Verifies cached fault outcomes cover the registered detector model.
///
/// @param faultEvents Cached fault events.
/// @param registeredDetectors Detector model built by the encoding.
/// @return Whether all nonempty registered detector keys occur in the outcomes; extra keys
/// are permitted. An empty registered model passes; otherwise the cache needs at least one detector column.
////////////////////////////////////////////////////////////
bool FaultOutcomeCacheMatchesDetectorModel(
    const std::vector<FaultEvent>& faultEvents,
    const std::vector<Detector>& registeredDetectors);

////////////////////////////////////////////////////////////
/// @brief Adds tiny artificial boundary columns for missing one-detector nodes.
///
/// Each added event copies the first event's location/label and has one detector, no logical
/// flips, probability 1e-12, and synthetic=true. The explicit flag distinguishes these
/// decoder-only events from physical faults with small probabilities. An empty input
/// table is left unchanged.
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
std::string BuildDecodingCircuitCacheKey(const std::string& circuitIdentifier);

////////////////////////////////////////////////////////////
/// @brief Builds the channel-only cache key used for MWPM topology.
///
/// @param noise Noise object whose channel identifier is active.
/// @return Filesystem-safe channel key without localization or metric, including the quantized
/// nonzero decomposition-approximation tolerance when configured.
////////////////////////////////////////////////////////////
std::string BuildNoiseChannelCacheKey(const Noise& noise);

////////////////////////////////////////////////////////////
/// @brief Builds the fault-outcome model segment for the active localization.
///
/// Adaptive uses @c SingleQubitStabilizerFaults for single-qubit stabilizer-expanded
/// localization and the noise-channel key for genuine two-qubit localization.
/// Uniform modes use their canonical decoder identifier across physical channels.
///
/// @param noise Noise object whose localization/channel settings are active.
/// @param mode Calibration policy; Adaptive retains the configured channel model.
/// @return Filesystem-safe fault model key.
////////////////////////////////////////////////////////////
std::string BuildFaultOutcomeModelCacheKey(
    const Noise& noise,
    DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

////////////////////////////////////////////////////////////
/// @brief Builds the in-memory key for one init/observable cache context.
///
/// @param encoding Encoding owning logical qubits and state preparation and measurement (SPAM) mode flags.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @param mode Calibration policy; Adaptive retains the configured channel model.
/// @return Stable context key for in-memory cache lookup.
////////////////////////////////////////////////////////////
std::string BuildFaultOutcomeContextCacheKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

////////////////////////////////////////////////////////////
/// @brief Resolves configured init/observable rows for a requested circuit id.
///
/// Each tuple is @c {initialization, observable, configuredCircuitId}. Memory
/// aggregate requests match components through their shared @c Memory cache key.
/// Cache-equivalent contexts are deduplicated by default. Disable coalescing when
/// every configured readout is needed, for example to select decoder observables.
/// If a nonempty request matches no configured identifier,
/// configured rows are reused under the requested identifier instead.
///
/// @param encoding Encoding whose configured rows are inspected.
/// @param circuitIdentifier Requested circuit id; empty means all rows.
/// @param coalesce Whether to merge rows sharing a fault-cache context.
/// @return Matching configured cache contexts.
////////////////////////////////////////////////////////////
std::vector<std::tuple<PauliEigenstate, PauliOperator, std::string>> ResolveFaultOutcomeCacheContexts(
    const EncodingBase& encoding,
    const std::string& circuitIdentifier,
    bool coalesce = true);

////////////////////////////////////////////////////////////
/// @brief Builds the full path to one fault-outcome binary cache.
///
/// @param encoding Encoding owning the cache.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @param mode Calibration policy; Adaptive retains the configured channel model.
/// @return Full @c FaultOutcomes.bin path under @c Resources/Encodings.
////////////////////////////////////////////////////////////
std::filesystem::path BuildFaultOutcomeCachePath(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

////////////////////////////////////////////////////////////
/// @brief Builds the full MWPM topology cache root for one context.
///
/// @param encoding Encoding owning the cache.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @param mode Calibration policy; Adaptive retains the configured channel model.
/// @return Directory containing @c Topology.bin.
////////////////////////////////////////////////////////////
std::filesystem::path BuildMWPMTopologyCacheRoot(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

////////////////////////////////////////////////////////////
/// @brief Builds the stored MWPM topology context key for stale-cache rejection.
///
/// @param encoding Encoding owning the cache.
/// @param noise Noise/localization context.
/// @param circuitIdentifier Circuit identifier used for cache identity.
/// @param initialization Initialization label.
/// @param observable Observable label.
/// @param mode Calibration policy; Adaptive retains the configured channel model.
/// @return Stable topology context key.
////////////////////////////////////////////////////////////
std::string BuildMWPMTopologyCacheContextKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

////////////////////////////////////////////////////////////
/// @brief Enumerates distinct outputs of fair affine measurement bits without enumerating all input assignments.
///
/// Binary column elimination removes invisible and dependent decisions. The remaining
/// rank determines the number of distinct joint outcomes, each with equal probability.
///
/// @param parities Output identities paired with their correlated negative-outcome bits.
/// @return Exact joint outcomes with deterministic configuration-local branch IDs.
/// @throws std::length_error If the number of distinct outcomes exceeds the container capacity.
////////////////////////////////////////////////////////////
std::vector<FaultOutcome> ExpandSymbolicFaultParities(const std::vector<std::pair<FaultOutcome, AffineBit>>& parities);

#endif  // ERROR_CORRECTION_CODE_BASE_HPP
