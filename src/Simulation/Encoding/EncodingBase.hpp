////////////////////////////////////////////////////////////
/// @file EncodingBase.hpp
/// @brief Abstract base class for encodings spanning quantum error correction codes and error mitigation protocols.
///
/// This file contains the definition of the EncodingBase class, which serves as an
/// abstract base class for various types of quantum encodings used in simulation,
/// including full error-correcting codes and mitigation-oriented schemes.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ENCODING_BASE_HPP
#define ENCODING_BASE_HPP

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <execution>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Forward Declaration
class Noise;

////////////////////////////////////////////////////////////
/// @struct EncodingRunResult
/// @brief Accepted trials and seeded rejected attempts produced by one encoding run.
///
/// Both maps use the same two-level result layout: an outer result identifier followed by the
/// circuit-configuration identifier. For accepted trials, the outer identifier is the decoder that
/// produced the logical result. For rejected configurations, it identifies the result stream to
/// which the rejection applies; an encoding may use a shared native result identifier or a
/// decoder-specific identifier. Encodings without rejection leave @c rejectedConfigurations empty.
////////////////////////////////////////////////////////////
struct EncodingRunResult {
    ////////////////////////////////////////////////////////////
    /// @brief All accepted trials keyed by decoder and circuit configuration.
    ///
    /// Shared proposals run complete initialization passes until every state accepts or the attempt limit is reached.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<TrialData>>> acceptedTrials;

    ////////////////////////////////////////////////////////////
    /// @brief Rejected attempts, including faults and seeds, keyed by result and circuit identifiers.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<RejectedTrialData>>>
        rejectedConfigurations;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered shared proposals, mapping each readout context to its attempt seed.
    ///
    /// Seeds identify records in the accepted/rejected streams, including repeated fault configurations.
    ////////////////////////////////////////////////////////////
    std::vector<std::map<std::string, std::uint64_t>> proposalSeeds;
};

////////////////////////////////////////////////////////////
/// @class EncodingBase
/// @brief Abstract base class for different types of encodings.
///
/// This class provides a common interface for encoding circuits and mapping logical
/// qubits to physical qubits, as well as declaring supported decoders and supplying their fault outcomes.
///
/// An implementation fills supportedDecoderIdentifiers in its constructor with the canonical decoder identifiers
/// it accepts, and distancePreservingDecoderIdentifiers with those that keep its code distance. Before a run,
/// Encoding::FilterSupportedDecoders drops configured decoders the encoding does not list; CheckDecoderSupport
/// throws for any that still reach it.
////////////////////////////////////////////////////////////
class EncodingBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Sets how many fault configurations one run of a rejecting encoding may attempt.
    ///
    /// A run repeats attempts until every initialization accepts or this many attempts were made;
    /// initializations still unaccepted then contribute only their rejections. Accepted / attempted counts estimate
    /// P(A|k), the probability that an attempt with k faults is accepted (event A), for any limit, so the limit bounds
    /// work, not the estimate.
    ///
    /// @param attempts Positive attempt limit (@c MaxAttemptsPerTrial).
    /// @throws std::invalid_argument If @p attempts is zero.
    ////////////////////////////////////////////////////////////
    static void SetMaximumAttemptsPerTrial(std::size_t attempts);

    ////////////////////////////////////////////////////////////
    /// @brief Gets the attempt limit for one run of a rejecting encoding.
    ///
    /// @return Attempt limit (@c MaxAttemptsPerTrial).
    ////////////////////////////////////////////////////////////
    static std::size_t GetMaximumAttemptsPerTrial();

    ////////////////////////////////////////////////////////////
    /// @brief Generates a full-width seed for one simulator attempt.
    ///
    /// @return A 64-bit seed; zero is a valid value.
    ////////////////////////////////////////////////////////////
    static std::uint64_t GenerateTrialSeed();

    ////////////////////////////////////////////////////////////
    /// @brief Saves the resolved circuit, ordered readouts, and encoding checks for replay.
    ///
    /// The snapshot holds this encoding's whole context list, so a composite saves every component's context in each
    /// component's folder. An existing snapshot compatible with @p circuitIdentifier's trials (ReplaySetupMatches()) is
    /// kept unchanged; it still holds that circuit's own context. Experiment::Export() deletes a folder's stored trials
    /// when ReplaySetupMatches() fails, before saving, so an incompatible snapshot here means a caller skipped that
    /// check. A new snapshot writes the encoding checks first, then @c setup.json atomically (WriteFileAtomically()).
    ///
    /// @param directory Experiment's ReplaySetup directory.
    /// @param circuitIdentifier Component circuit whose trials the directory's experiment folder stores.
    /// @throws std::runtime_error If the saved snapshot is incompatible or cannot be read, or writing fails.
    /// @throws std::filesystem::filesystem_error If the directory cannot be created or the written @c setup.json
    ///         cannot be renamed into place.
    ////////////////////////////////////////////////////////////
    void SaveReplaySetup(const std::filesystem::path& directory, const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a saved replay snapshot can replay the trials of one circuit with this encoding.
    ///
    /// Compares what those trials depend on with SaveReplaySetup()'s @c setup.json: the logical circuit body, the
    /// encoded circuit, the noisy initialization and readout flags, the declared width, and the initialization and
    /// observable entries of @p circuitIdentifier. Entries of other circuits are not compared. The saved encoding
    /// checks must hold exactly the bytes SaveReplayChecks() writes now; they are written to a temporary folder inside
    /// @p directory for the comparison.
    ///
    /// @param directory Experiment's ReplaySetup directory.
    /// @param circuitIdentifier Component circuit whose trials the directory's experiment folder stores.
    /// @return True when no snapshot exists or it matches; false when it or a checks file differs, is missing, or
    ///         cannot be read or parsed.
    /// @throws std::runtime_error If the temporary checks cannot be written.
    /// @throws std::filesystem::filesystem_error If the temporary folder cannot be created or removed.
    ////////////////////////////////////////////////////////////
    bool ReplaySetupMatches(const std::filesystem::path& directory, const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds an encoding from its saved replay setup.
    ///
    /// The caller must then initialize noise localization and decoding for the restored encoding.
    ///
    /// @param directory Experiment's ReplaySetup directory.
    /// @param noise Noise model for the original experiment.
    /// @param simulatorIdentifier Original simulator backend.
    /// @throws std::runtime_error If the snapshot or its saved checks are missing or damaged, or the saved encoded
    ///         circuit does not match this implementation; errors of Initialize() propagate.
    ////////////////////////////////////////////////////////////
    void LoadReplaySetup(const std::filesystem::path& directory, Noise& noise, const std::string& simulatorIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Saves encoding-specific checks in the supplied replay directory; the default does nothing.
    ///
    /// @param directory Replay directory for encoding-specific check data.
    ////////////////////////////////////////////////////////////
    virtual void SaveReplayChecks(const std::filesystem::path& directory) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads checks from the supplied replay directory before initialization; the default does nothing.
    ///
    /// @param directory Replay directory containing encoding-specific check data.
    ////////////////////////////////////////////////////////////
    virtual void LoadReplayChecks(const std::filesystem::path& directory);

    ////////////////////////////////////////////////////////////
    /// @brief Replays one saved attempt using its seed and optional sampled faults.
    ///
    /// Requires the original setup, noise strength, and decoder context. Encodings whose readouts share one state
    /// (None, CliNR) first execute the earlier readouts in their original order; error-correction codes start each
    /// readout from the accepted body. Rejected attempts are not retried. Saved faults must belong to the restored
    /// localized schedule and channel support. Exact reproduction also needs the original numerical environment
    /// (compiler, libraries and processor), since floating-point results can differ between them.
    ///
    /// @param circuitConfig Initialization/observable context to reproduce.
    /// @param trial Saved contribution, seed, and at most one fault configuration.
    /// @param noise Original noise model and localized schedule.
    /// @param decoding Decoders initialized for the restored context.
    /// @param simulatorIdentifier Original simulator backend.
    /// @return Recorded operations, outcomes, and decoder results for this attempt.
    /// @throws std::invalid_argument If the context or fault configuration is invalid.
    ////////////////////////////////////////////////////////////
    CircuitExecutionTrace ReplayTrial(
        const std::string& circuitConfig,
        const TrialData& trial,
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Records one seeded attempt without fault sampling, retries, or rendering.
    ///
    /// Direct backends apply their channels and require empty sampled faults.
    /// Use ReplayTrial() to supply a saved attempt's seed and faults together.
    ///
    /// @param circuitConfig Initialization/observable context to record.
    /// @param faults Fixed sampled faults, or empty for direct-channel execution.
    /// @param noise Initialized noise model and localized schedule.
    /// @param decoding Decoders initialized for this context.
    /// @param simulatorIdentifier Simulator backend to execute.
    /// @param seed Measurement seed; omission generates and records a fresh seed.
    /// @return Operations, measurements, acceptance, and decoder results.
    /// @throws std::runtime_error If the encoding is uninitialized or tracing is unsupported.
    /// @throws std::invalid_argument If the context or backend/fault combination is invalid.
    ////////////////////////////////////////////////////////////
    virtual CircuitExecutionTrace TraceFaultConfiguration(
        const std::string& circuitConfig,
        const SampledFaultConfiguration& faults,
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        std::optional<std::uint64_t> seed = std::nullopt);

    ////////////////////////////////////////////////////////////
    /// @brief Describes the circuit structure and ideal preparation without trial outcomes.
    ///
    /// Uses an encoding copy so description generation does not alter its execution state.
    ///
    /// @param circuitConfig Initialization/observable context to describe.
    /// @param noise Initialized noise model and localized schedule.
    /// @param simulatorIdentifier Simulator backend defining the register.
    /// @return Owned layouts, noise annotations, and available topology geometry.
    ////////////////////////////////////////////////////////////
    virtual CircuitDiagramDescription DescribeCircuit(
        const std::string& circuitConfig,
        Noise& noise,
        const std::string& simulatorIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructor for the EncodingBase class.
    ///
    /// Stores the encoding identifier. Backend selection is deferred to initialization and execution.
    ///
    /// @param encodingIdentifier The identifier for the encoding scheme.
    ////////////////////////////////////////////////////////////
    explicit EncodingBase(const std::string& encodingIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for the base class.
    ////////////////////////////////////////////////////////////
    virtual ~EncodingBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Initialization for the derived encoding class.
    ///
    /// Stores the supplied logical circuits and initialization/observable rows, resets derived
    /// state, and constructs the encoded circuits and their reusable prepared instructions.
    /// Prepared instructions are shared by encoding copies; initialized quantum states remain independent.
    /// The base implementation selects the first layout in the map as its logical body;
    /// callers must supply compatible component layouts
    /// or use an encoding with its own component handling.
    ///
    /// When a register width is declared, all indices from zero through width-1 are retained,
    /// even for an empty body or qubits untouched by its gates. Every operation coordinate in
    /// every supplied layout must be the canonical EncodeFlatQubitIndex representation of an
    /// index in that range. Without a declared width, qubits are inferred from the selected
    /// body's support. This parameter does not insert gates into the logical layouts.
    ///
    /// @param circuitLayouts Non-empty map of logical layouts keyed by component circuit identifiers. Must match
    ///        across all `(initialization, observable, circuit)` rows (same logical register and layout augmentation
    ///        as used when the circuit prepared these maps for simulation).
    /// @param initalStateObservableConfigs Map from `PauliEigenstate` (implicit +Z on omitted coordinates) to rows
    ///        `(PauliOperator observable, component circuit id)`. Must be non-empty. Empty observable `.second`
    ///        means fidelity (measure each logical qubit in its prepared basis); non-empty observable lists Pauli
    ///        letters on support qubits (identity on omitted coordinates) for joint product readout.
    /// @param noise The noise object that determines some structures of the encoded circuit.
    /// @param noisyLogicalInitialization True when logical initialization was treated as noisy during circuit
    ///        preparation.
    /// @param noisyLogicalObservables True when logical terminal measurement was treated as noisy during circuit
    ///        preparation.
    /// @param simulatorIdentifier Registered quantum-simulator backend identifier used for encoded-state
    ///        materialization.
    /// @param declaredLogicalQubitCount Optional positive flat-register width, including untouched qubits.
    /// @throws std::invalid_argument If either configuration map is empty, the declared width is zero,
    ///         a layout coordinate is noncanonical or outside the declared flat register,
    ///         or prepared coordinates exceed the encoded register capacity.
    ////////////////////////////////////////////////////////////
    virtual void Initialize(
        const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
        const CircuitConfigurationMap& initalStateObservableConfigs,
        Noise& noise,
        bool noisyLogicalInitialization,
        bool noisyLogicalObservables,
        const std::string& simulatorIdentifier = "StabilizerState",
        std::optional<std::uint64_t> declaredLogicalQubitCount = std::nullopt);

    ////////////////////////////////////////////////////////////
    /// @brief Sets up encoding-specific parameters before logical circuits are encoded.
    ///
    /// Implementations can derive cached state or internal parameters from the active noise model.
    ///
    /// @param noise The noise object that determines some structures of the encoding.
    ////////////////////////////////////////////////////////////
    virtual void Setup(Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Runs the encoding with the given noise and decoding.
    ///
    /// The base implementation only checks initialization and returns empty results;
    /// derived implementations perform trial evolution.
    ///
    /// @param noise The noise object that determines some structures of the encoding.
    /// @param decoding The decoding object that determines some structures of the encoding.
    /// @param simulatorIdentifier Registered quantum-simulator backend identifier used for trial evolution.
    /// @return Accepted trial data and, for rejection-capable encodings, rejected configurations.
    /// @throws std::runtime_error If the encoding is not initialized.
    ////////////////////////////////////////////////////////////
    virtual EncodingRunResult Run(
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Encodes all logical circuits into their encoded forms.
    ///
    /// Calls Setup(), caches EncodeState() in canonical initialization order when preparation is ideal,
    /// then calls EncodeCircuit(). Derived implementations populate the encoded circuit and width.
    /// Canonical order preserves shared preparation metadata after independent replay reconstruction.
    ///
    /// @param noise The noise object that determines some structures of the encoded circuit.
    /// @param simulatorIdentifier Quantum simulator backend for ideal-state materialization during encode.
    ////////////////////////////////////////////////////////////
    virtual void EncodeCircuits(Noise& noise, const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a single circuit for the encoding scheme.
    ///
    /// @param noise The noise object that determines some structures of the encoded circuit.
    ////////////////////////////////////////////////////////////
    virtual void EncodeCircuit(Noise& noise) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a single state for the encoding scheme.
    ///
    /// @param initializationState The initialization state to encode.
    /// @param noise The noise object that determines some structures of the encoded circuit.
    /// @param simulatorIdentifier Registered quantum-simulator backend identifier used for encoded-state
    ///        materialization.
    /// @return Simulator holding the encoded ideal register for this initialization.
    ////////////////////////////////////////////////////////////
    virtual Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether fault labels predict the requested readout parity; false selects a shared Pauli frame.
    ///
    /// @return True when decoding uses terminal readout-parity fault outcomes.
    ////////////////////////////////////////////////////////////
    virtual bool UsesReadoutParityFaultModel() const;

    ////////////////////////////////////////////////////////////
    /// @brief Gets the minimum logical-error weight for each protected Pauli component.
    ///
    /// Distances are not correctable-fault counts: a distance d code corrects
    /// floor((d-1)/2) arbitrary errors under a distance-preserving construction.
    ///
    /// @return A map where keys represent Pauli error types (e.g., 'X', 'Z')
    ///         and values are the respective code distances; empty for non-code encodings.
    ////////////////////////////////////////////////////////////
    virtual const std::unordered_map<char, std::uint16_t>& GetCodeDistances() const;

    ////////////////////////////////////////////////////////////
    /// @brief Gets physically relevant error components for correction-distance selection.
    ///
    /// The base implementation retains every advertised component. Excluding a sector
    /// requires a structural guarantee. Absent detector flips alone are insufficient.
    ///
    /// @param noise Prepared localized noise and configured target range.
    /// @param circuitIdentifier Circuit context being fitted or sampled.
    /// @return Error components (X and Z, with Y activating both).
    ////////////////////////////////////////////////////////////
    virtual std::set<char> GetRelevantErrorTypes(const Noise& noise, const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the decoder identifiers registered by this encoding.
    ///
    /// @return Read-only reference to the supported identifiers, valid for this object's lifetime.
    ////////////////////////////////////////////////////////////
    const std::unordered_set<std::string>& GetSupportedDecoderIdentifiers() const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether this encoding supports the requested decoders.
    ///
    /// Concrete encodings explicitly declare native and algorithmic decoder support.
    ///
    /// @param decoderIdentifiers Canonical decoder identifiers requested for the simulation.
    /// @return True if at least one supported non-native decoder is requested; false for
    ///         native-only or empty requests.
    /// @throws std::invalid_argument If any requested decoder is unsupported.
    ////////////////////////////////////////////////////////////
    virtual bool CheckDecoderSupport(const std::vector<std::string>& decoderIdentifiers) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a decoder preserves the advertised code distance.
    ///
    /// The result is true only when the encoding explicitly registers the
    /// encoding-decoder combination as distance preserving.
    ///
    /// @param decoderIdentifier Decoder identifier, canonicalized before the lookup.
    /// @return Whether the combination is registered as distance preserving.
    /// @throws std::invalid_argument If the decoder name is neither Native, None nor a registered decoder.
    ////////////////////////////////////////////////////////////
    bool DecoderPreservesCodeDistance(const std::string& decoderIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves fault outcomes used to initialize algorithmic decoders.
    ///
    /// The base implementation returns an empty collection.
    ///
    /// @param noise Noise model for the encoded circuit.
    /// @param circuitIdentifier Circuit layout identifier used for cache paths.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Fault events generated by this encoding.
    ////////////////////////////////////////////////////////////
    virtual const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const;

    ////////////////////////////////////////////////////////////
    /// @brief Augmented logical circuit used by localization and encoding (single pipeline per experiment).
    ///
    /// @return Logical circuit layout after circuit-level augmentation.
    ////////////////////////////////////////////////////////////
    const CircuitLayout& GetLogicalCircuit() const;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered logical register coordinates for the logical circuit.
    ///
    /// @return Logical qubit coordinates in canonical order.
    ////////////////////////////////////////////////////////////
    const std::vector<QubitCoordinates>& GetLogicalQubits() const;

    ////////////////////////////////////////////////////////////
    /// @brief Number of logical qubits in the logical register.
    ///
    /// @return Count of logical qubits in the active register.
    ////////////////////////////////////////////////////////////
    std::size_t GetLogicalQubitCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Encoded circuit as a stack of sub-circuit batches (single pipeline).
    ///
    /// @return Encoded circuit batches in execution order.
    ////////////////////////////////////////////////////////////
    const std::vector<std::vector<CircuitLayout>>& GetEncodedCircuit() const;

    ////////////////////////////////////////////////////////////
    /// @brief Encoded qubit count for the encoded register.
    ///
    /// @return Number of physical/encoded qubits used by the encoding.
    ////////////////////////////////////////////////////////////
    std::uint64_t GetEncodedQubitCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Initialization label to list of `(observable, component circuit id)` pairs.
    ///
    /// @return Circuit configuration rows grouped by logical initialization.
    ////////////////////////////////////////////////////////////
    const CircuitConfigurationMap& GetCircuitConfigurations() const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the identifier for the encoding scheme.
    ///
    /// Returns the stored identifier, applying path sanitization only when requested.
    ///
    /// @param filesystemSafe Whether to escape characters that are unsafe in filenames.
    /// @return A string representing the encoding scheme identifier.
    ////////////////////////////////////////////////////////////
    std::string GetEncodingIdentifier(bool filesystemSafe = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves whether the encoding has noisy initialization.
    ///
    /// @return True if the encoding has noisy initialization, false otherwise.
    ////////////////////////////////////////////////////////////
    bool HasNoisyInitalization() const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves whether the encoding has noisy observables.
    ///
    /// @return True if the encoding has noisy observables, false otherwise.
    ////////////////////////////////////////////////////////////
    bool HasNoisyObservables() const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the EncodingBase object.
    ///
    /// @return A unique pointer to a copy of the EncodingBase derived object.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<EncodingBase> Clone() const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Per-trial sample fidelity for an empty observable (match prepared eigenstates).
    ///
    /// @param initialization Prepared logical eigenstate signs.
    /// @param qubitsToCheck Logical qubits whose measurement outcomes are required.
    /// @param measurementRegister Measured eigenvalue samples keyed by qubit coordinates (@c +/-1 deterministic, @c
    ///        +/-2 random).
    /// @return Joint sampled indicator: 1 if all signs match, otherwise 0; random results use their sampled sign.
    /// @throws std::runtime_error If a qubit in @p qubitsToCheck is missing from @p measurementRegister.
    ////////////////////////////////////////////////////////////
    double ComputeSampleFidelity(
        const PauliEigenstate& initialization,
        const std::vector<QubitCoordinates>& qubitsToCheck,
        const QubitOutcomes& measurementRegister) const;

    ////////////////////////////////////////////////////////////
    /// @brief Per-trial signed Pauli-product sample for a noisy observable readout.
    ///
    /// @param observable Pauli operator whose stored support defines the sampled product.
    ///        Axis letters and global sign are not applied here; basis selection and sign
    ///        adjustment are the caller's responsibility.
    /// @param measurementRegister Measured eigenvalue samples keyed by qubit coordinates
    ///        (sample sign used; @c +/-2 randomness magnitude ignored).
    /// @return Product of support outcome signs, @c +1.0 or @c -1.0, as a
    ///         single-shot estimator of the Pauli observable expectation.
    /// @throws std::runtime_error If a support qubit is missing from @p measurementRegister.
    ////////////////////////////////////////////////////////////
    double ComputeSampleObservableExpectation(const PauliOperator& observable, const QubitOutcomes& measurementRegister)
        const;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Adds encoding-specific coordinates to a completed diagnostic trace; the default adds none.
    ///
    /// Called only after recorded execution, never during ordinary trials.
    ///
    /// @param trace Completed execution and decoder records to annotate.
    ////////////////////////////////////////////////////////////
    virtual void CompleteCircuitTrace(CircuitExecutionTrace& trace) const;

    ////////////////////////////////////////////////////////////
    /// @brief Validates the context and backend/fault combination, then resolves the trace seed.
    ///
    /// @param circuitConfig Concrete initialization and observable configuration.
    /// @param faults Sampled fault configuration to replay.
    /// @param simulatorIdentifier Simulation backend identifier.
    /// @param seed Random seed used to reproduce the selected trial.
    /// @return Trace holding the context, sampled faults, and resolved seed.
    /// @throws std::runtime_error If the encoding is not initialized.
    /// @throws std::invalid_argument If a direct backend receives sampled faults, or @p circuitConfig does not match
    ///         exactly one configuration row.
    ////////////////////////////////////////////////////////////
    CircuitExecutionTrace InitializeCircuitTrace(
        const std::string& circuitConfig,
        const SampledFaultConfiguration& faults,
        const std::string& simulatorIdentifier,
        std::optional<std::uint64_t> seed) const;

    ////////////////////////////////////////////////////////////
    /// @brief Borrowed sink used only while rebuilding an ideal preparation description on a copy.
    ////////////////////////////////////////////////////////////
    SimulatorBase::ExecutionRecord* preparationRecord = nullptr;

    ////////////////////////////////////////////////////////////
    /// @struct PreparedEncodingCircuits
    /// @brief Prepared batches and auxiliary circuits for one simulator coordinate mapping.
    ///
    /// Published through shared const pointers so encoding copies reuse instruction storage.
    ////////////////////////////////////////////////////////////
    struct PreparedEncodingCircuits {
        ////////////////////////////////////////////////////////////
        /// @brief One prepared circuit per encodedCircuit batch, retaining its interleaved layouts.
        ////////////////////////////////////////////////////////////
        std::vector<std::shared_ptr<const SimulatorBase::PreparedCircuit>> batches;

        ////////////////////////////////////////////////////////////
        /// @brief Fixed auxiliary circuits in GetPreparationAuxiliaryCircuits return order.
        ////////////////////////////////////////////////////////////
        std::vector<std::shared_ptr<const SimulatorBase::PreparedCircuit>> auxiliary;

        ////////////////////////////////////////////////////////////
        /// @brief Registration order for fresh noisy-initialization states; empty for cached ideal states.
        ////////////////////////////////////////////////////////////
        std::vector<QubitCoordinates> coordinates;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Prepared circuits keyed by initialization; shared by encoding copies.
    ///
    /// Ideal initializations have mapping-specific collections. Noisy initializations
    /// share one collection built against the same fresh-register mapping.
    ////////////////////////////////////////////////////////////
    std::unordered_map<PauliEigenstate, std::shared_ptr<const PreparedEncodingCircuits>, ProjectHash<PauliEigenstate>>
        preparedEncodedCircuits;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares stable batches after layouts and initialization states exist.
    ///
    /// Registers missing coordinates without changing initialized quantum states,
    /// then prepares encoded batches and derived auxiliary layouts for each mapping.
    ///
    /// @param simulatorIdentifier Backend used by the initialized encoding.
    ////////////////////////////////////////////////////////////
    void PrepareEncodedCircuits(const std::string& simulatorIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Returns fixed auxiliary layouts to prepare with the encoded pipeline.
    ///
    /// The base returns no auxiliary layouts; derived encodings supply their retained layouts.
    ///
    /// @return Borrowed layouts retained by the encoding throughout preparation.
    ////////////////////////////////////////////////////////////
    virtual std::vector<const CircuitLayout*> GetPreparationAuxiliaryCircuits() const;

    ////////////////////////////////////////////////////////////
    /// @brief Identifier for the encoding scheme.
    ////////////////////////////////////////////////////////////
    std::string encodingIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the encoding has not completed initialization.
    ////////////////////////////////////////////////////////////
    bool uninitialized = true;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the encoding treats initialization as noisy.
    ////////////////////////////////////////////////////////////
    bool noisyInitalization = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the encoding treats observable readout as noisy.
    ////////////////////////////////////////////////////////////
    bool noisyObservables = false;

    ////////////////////////////////////////////////////////////
    /// @brief Map from Pauli eigenstate configurations to encoded ideal states.
    ///
    /// Stores the ideal encoded states for each initialization configuration
    /// when initialization is not noisy.
    ////////////////////////////////////////////////////////////
    std::unordered_map<PauliEigenstate, Simulator, ProjectHash<PauliEigenstate>> encodedIdealInitalizationStates;

    ////////////////////////////////////////////////////////////
    /// @brief Augmented logical layout shared by all component rows after `Initialize`.
    ////////////////////////////////////////////////////////////
    CircuitLayout logicalCircuit;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit flat register width, retained for reconstructing idle logical qubits.
    ////////////////////////////////////////////////////////////
    std::optional<std::uint64_t> replayDeclaredWidth;

    ////////////////////////////////////////////////////////////
    /// @brief Logical coordinates in lexicographic order, inferred from the body or declared width.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> logicalQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Map from logical qubit coordinates to their index in @c logicalQubits.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::size_t, ProjectHash<QubitCoordinates>> logicalQubitID;

    ////////////////////////////////////////////////////////////
    /// @brief Number of logical qubits (`logicalQubits.size()` cached for convenience).
    ////////////////////////////////////////////////////////////
    std::size_t logicalQubitCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Single encoded circuit pipeline (sub-circuit batches).
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<CircuitLayout>> encodedCircuit;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal readout circuits keyed by initialization and observable.
    ////////////////////////////////////////////////////////////
    std::unordered_map<
        std::pair<PauliEigenstate, PauliOperator>,
        std::vector<std::vector<CircuitLayout>>,
        ProjectHash<std::pair<PauliEigenstate, PauliOperator>>>
        encodedIdealObservableCircuits;

    ////////////////////////////////////////////////////////////
    /// @brief Number of qubits in the encoded register.
    ////////////////////////////////////////////////////////////
    std::uint64_t encodedQubitCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Initialization label to `(observable, component circuit id)` list.
    ////////////////////////////////////////////////////////////
    CircuitConfigurationMap circuitConfigurations;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical decoder identifiers explicitly registered by the concrete encoding.
    ///
    /// Filled by the implementation's constructor. An @c MWPM (minimum-weight perfect matching) entry accepts every
    /// MWPM mode; configured decoders that are not listed are dropped by Encoding::FilterSupportedDecoders.
    ////////////////////////////////////////////////////////////
    std::unordered_set<std::string> supportedDecoderIdentifiers;

    ////////////////////////////////////////////////////////////
    /// @brief Supported decoders explicitly registered as preserving the advertised code distance.
    ///
    /// Filled by the implementation's constructor with canonical identifiers; DecoderPreservesCodeDistance() matches
    /// them exactly.
    ////////////////////////////////////////////////////////////
    std::unordered_set<std::string> distancePreservingDecoderIdentifiers;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Attempt limit shared by every rejecting encoding; set from the configuration before simulation.
    ////////////////////////////////////////////////////////////
    inline static std::size_t maximumAttemptsPerTrial = 100;
};

#endif  // ENCODING_BASE_HPP
