////////////////////////////////////////////////////////////
/// @file RotatedSurfaceCode.hpp
/// @brief Rotated surface-code geometry, circuit construction, and decoder hooks.
///
/// This file declares an ErrorCorrectionCodeBase implementation for
/// rotated surface-code workflows. The implementation exposes patch geometry,
/// stabilizer metadata, syndrome records, encoded logical circuits, and decoder
/// hooks used by FaultSim's MWPM integration.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ROTATED_SURFACE_CODE_HPP
#define ROTATED_SURFACE_CODE_HPP

#include <cstddef>
#include <Simulation/Numerics/FidelityFitting.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ErrorCorrectionCodeBase.hpp"

////////////////////////////////////////////////////////////
/// @struct RotatedStabilizerSpec
/// @brief Metadata for one rotated-patch stabilizer measurement.
///
/// Captures the check support, ancilla, coupling order, and clean-round
/// expectation used when building syndrome-extraction circuits.
////////////////////////////////////////////////////////////
struct RotatedStabilizerSpec {
    ////////////////////////////////////////////////////////////
    /// @brief Stable index within a patch.
    ////////////////////////////////////////////////////////////
    std::size_t stabilizerId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Pauli type measured by this stabilizer.
    ////////////////////////////////////////////////////////////
    char pauliType = 'Z';

    ////////////////////////////////////////////////////////////
    /// @brief Data-qubit support of the check.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> support;

    ////////////////////////////////////////////////////////////
    /// @brief Ancilla qubit used to record the check.
    ////////////////////////////////////////////////////////////
    QubitCoordinates ancilla;

    ////////////////////////////////////////////////////////////
    /// @brief CNOT-layer index (0–3) assigned to each entry of support.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> scheduleOrder;

    ////////////////////////////////////////////////////////////
    /// @brief Expected sign for a clean detector round.
    ////////////////////////////////////////////////////////////
    std::int8_t expectedSign = 1;
};

////////////////////////////////////////////////////////////
/// @struct RotatedPatchGeometry
/// @brief Coordinates and logical representatives for one rotated patch.
///
/// Groups the physical data/ancilla coordinates and the current logical
/// representatives for a single logical block.
////////////////////////////////////////////////////////////
struct RotatedPatchGeometry {
    ////////////////////////////////////////////////////////////
    /// @brief Logical block index.
    ////////////////////////////////////////////////////////////
    std::size_t logicalBlockId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Odd rotated-code distance.
    ////////////////////////////////////////////////////////////
    std::size_t distance = 3;

    ////////////////////////////////////////////////////////////
    /// @brief Logical cell coordinate assigned by the router.
    ////////////////////////////////////////////////////////////
    QubitCoordinates latticeCell;

    ////////////////////////////////////////////////////////////
    /// @brief Data qubits in row-major rotated-patch order.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> dataQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Syndrome ancillas in stabilizer order.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> syndromeQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Active logical X representative.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> logicalXRepresentative;

    ////////////////////////////////////////////////////////////
    /// @brief Active logical Z representative.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> logicalZRepresentative;
};

////////////////////////////////////////////////////////////
/// @struct RotatedMeasurementRecord
/// @brief One detector-producing syndrome measurement record.
///
/// Connects an encoded measurement cycle to simulator measurement-register
/// cycles and the detector identity emitted for decoding.
////////////////////////////////////////////////////////////
struct RotatedMeasurementRecord {
    ////////////////////////////////////////////////////////////
    /// @brief Logical block index.
    ////////////////////////////////////////////////////////////
    std::size_t logicalBlockId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer index within the block.
    ////////////////////////////////////////////////////////////
    std::size_t stabilizerId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Syndrome round index.
    ////////////////////////////////////////////////////////////
    std::size_t roundIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Encoded layout cycle for this measurement.
    ////////////////////////////////////////////////////////////
    std::uint64_t measurementCycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Simulator measurement-register cycle bound after evolution.
    ////////////////////////////////////////////////////////////
    std::uint64_t simulatorMeasurementCycle = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Prior simulator measurement cycle used as a first-round reference.
    ////////////////////////////////////////////////////////////
    std::uint64_t referenceSimulatorMeasurementCycle = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a prior reference measurement cycle is available.
    ////////////////////////////////////////////////////////////
    bool hasReferenceSimulatorMeasurementCycle = false;

    ////////////////////////////////////////////////////////////
    /// @brief Ancilla coordinate measured by this record.
    ////////////////////////////////////////////////////////////
    QubitCoordinates ancilla;

    ////////////////////////////////////////////////////////////
    /// @brief Detector identity passed to algorithmic decoders.
    ////////////////////////////////////////////////////////////
    Detector detectorIdentity;

    ////////////////////////////////////////////////////////////
    /// @brief Predicted clean sign.
    ////////////////////////////////////////////////////////////
    std::int8_t predictedSign = 1;
};

////////////////////////////////////////////////////////////
/// @struct RotatedLogicalFrame
/// @brief Software frame for one rotated logical patch.
///
/// Tracks whether logical X/Z representative supports have been exchanged.
////////////////////////////////////////////////////////////
struct RotatedLogicalFrame {
    ////////////////////////////////////////////////////////////
    /// @brief True when X/Z representatives have been swapped by the frame.
    ////////////////////////////////////////////////////////////
    bool representativesSwapped = false;
};

////////////////////////////////////////////////////////////
/// @struct RotatedPatchRouteStep
/// @brief One scheduled space-time route between logical patches.
///
/// Records source/target cells and a diagnostic Manhattan path. This metadata
/// does not insert physical movement operations into the encoded circuit.
////////////////////////////////////////////////////////////
struct RotatedPatchRouteStep {
    ////////////////////////////////////////////////////////////
    /// @brief Logical circuit cycle that requested the route.
    ////////////////////////////////////////////////////////////
    int logicalCycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Source logical block.
    ////////////////////////////////////////////////////////////
    std::size_t sourceBlockId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Target logical block.
    ////////////////////////////////////////////////////////////
    std::size_t targetBlockId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Source router cell.
    ////////////////////////////////////////////////////////////
    QubitCoordinates sourceCell;

    ////////////////////////////////////////////////////////////
    /// @brief Target router cell.
    ////////////////////////////////////////////////////////////
    QubitCoordinates targetCell;

    ////////////////////////////////////////////////////////////
    /// @brief Manhattan path through code-beat space.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> spaceTimePath;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the source and target representative-swap flags differ.
    ////////////////////////////////////////////////////////////
    bool rotatesDuringMove = false;
};

////////////////////////////////////////////////////////////
/// @struct RotatedFaultEventFingerprint
/// @brief Compact stable fingerprint for rotated fault-event deduplication.
///
/// Uses two mixed 64-bit lanes to compare fault-event identities without storing
/// the full event payload in deduplication sets.
////////////////////////////////////////////////////////////
struct RotatedFaultEventFingerprint {
    ////////////////////////////////////////////////////////////
    /// @brief First mixed fingerprint lane.
    ////////////////////////////////////////////////////////////
    std::uint64_t first = 1469598103934665603ULL;

    ////////////////////////////////////////////////////////////
    /// @brief Second mixed fingerprint lane.
    ////////////////////////////////////////////////////////////
    std::uint64_t second = 1099511628211ULL;

    ////////////////////////////////////////////////////////////
    /// @brief Compares two fingerprints for exact equality.
    ///
    /// @param rhs Fingerprint to compare against.
    /// @return True when both fingerprint lanes match.
    ////////////////////////////////////////////////////////////
    bool operator==(const RotatedFaultEventFingerprint& rhs) const;
};

////////////////////////////////////////////////////////////
/// @struct RotatedFaultEventFingerprintHash
/// @brief Hash functor for rotated fault-event fingerprints.
///
/// Adapts `RotatedFaultEventFingerprint` for unordered containers used during
/// fault-event deduplication.
////////////////////////////////////////////////////////////
struct RotatedFaultEventFingerprintHash {
    ////////////////////////////////////////////////////////////
    /// @brief Combines both fingerprint lanes into a hash value.
    ///
    /// @param fingerprint Fingerprint to hash.
    /// @return Hash value suitable for unordered containers.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const RotatedFaultEventFingerprint& fingerprint) const;
};

////////////////////////////////////////////////////////////
/// @class RotatedSurfaceCode
/// @brief Implements a rotated surface-code workflow for FaultSim.
///
/// The class builds odd-distance rotated-patch geometry, emits detector-producing
/// syndrome rounds, compiles logical Clifford gates onto patch data representatives,
/// and exposes native/MWPM decoding hooks through ErrorCorrectionCodeBase.
////////////////////////////////////////////////////////////
class RotatedSurfaceCode : public ErrorCorrectionCodeBase {
  public:

    ////////////////////////////////////////////////////////////
    /// @brief Gets the encoding's configured-estimator fidelity model and paired uncertainty.
    ///
    /// Retains the existing logistic model, endpoint policy and correction constraints.
    ///
    /// @param args Normalized encoding arguments.
    /// @param request Constituent estimator observations and structural fit metadata.
    /// @return Owned predictor and cross-k paired uncertainty draws.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(
        const std::string& args, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @brief Adds code-specific physical geometry to the diagnostic circuit description.
    ///
    /// @param circuitConfig Concrete initialization and observable configuration.
    /// @param noise Configured noise model and localized channel schedule.
    /// @param simulatorIdentifier Simulation backend identifier.
    /// @return Concrete circuit geometry and conceptual operation description.
    ////////////////////////////////////////////////////////////
    CircuitDiagramDescription DescribeCircuit(
        const std::string& circuitConfig,
        Noise& noise,
        const std::string& simulatorIdentifier) const override;

    ////////////////////////////////////////////////////////////
    /// @copydoc EncodingBase::TraceFaultConfiguration
    /// @note Uses the same noise-dependent decoder context as Run().
    ////////////////////////////////////////////////////////////
    CircuitExecutionTrace TraceFaultConfiguration(
        const std::string& circuitConfig,
        const SampledFaultConfiguration& faults,
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Constructor for the RotatedSurfaceCode class.
    ///
    /// @param encodingArgs Text inside RotatedSurfaceCode parentheses.
    /// @param simulatorIdentifier Quantum simulator backend identifier.
    ////////////////////////////////////////////////////////////
    RotatedSurfaceCode(const std::string& encodingArgs, const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for the RotatedSurfaceCode class.
    ////////////////////////////////////////////////////////////
    ~RotatedSurfaceCode() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes rotated surface-code arguments to an odd distance.
    ///
    /// Supports @c "3", empty/default, @c "distance=3", and legacy
    /// @c "qubits=3,depth=..." forms.
    ///
    /// @param encodingArgs Raw argument string.
    /// @return Canonical distance string.
    /// @throws std::invalid_argument if the distance is even, less than 3, or malformed.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes the logical circuit into rotated-patch subcircuits.
    ///
    /// @param noise Noise policy used for syndrome-round depth.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Runs trials with the active noise available to context decoders.
    ///
    /// @param noise Fault localization and channel sampling for trial evolution.
    /// @param decoding Decoder registry used for native and MWPM corrections.
    /// @param simulatorIdentifier Quantum simulator backend for trial evolution.
    /// @return Accepted trial data keyed by decoder then circuit configuration; the rejected map
    ///         is empty because rotated-surface-code trials are not configuration-rejected.
    ////////////////////////////////////////////////////////////
    EncodingRunResult Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier = "StabilizerState") override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares a product of logical Pauli eigenstates by ideal projection.
    ///
    /// Rebuilds patch metadata, resets data, and requests positive random branches
    /// during syndrome projection. Y states additionally use a logical measurement
    /// and correction. This conditioned preparation is separate from noisy trial evolution.
    ///
    /// @param initializationState Logical Pauli eigenstate labels.
    /// @param noise Passed to the syndrome builder; preparation uses one ideal round.
    /// @param simulatorIdentifier Backend used to materialize the state.
    /// @return Simulator holding the encoded state.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes syndrome defects into per-decoder logical measurement registers.
    ///
    /// @param decoding Decoder registry used to process extracted defects.
    /// @param state Simulator state after circuit evolution.
    /// @param observable Logical observable whose support is being decoded.
    /// @param initialization Preparation axes for fidelity readout.
    /// @return Logical measurement registers keyed by decoder id.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) override;

    ////////////////////////////////////////////////////////////
    /// @brief Joint Pauli observable expectation per decoder after ideal readout evolution.
    ///
    /// @param decoding Decoder registry used to process extracted defects.
    /// @param state Simulator state after circuit evolution.
    /// @param initialization Logical preparation used as the expected reference.
    /// @param observable Logical observable to evaluate.
    /// @return Unsigned-observable Pauli expectation with decoder frame corrections,
    /// keyed by decoder id. The input observable's global sign is not applied here.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves decoder-training fault outcomes for configured readout axes.
    ///
    /// Ideal-SPAM composite memory rows may share the same noisy body while using
    /// different logical readout bases. This override trains MWPM against those
    /// readout contexts and stores them under a body-derived cache identity.
    /// For ideal memory, joins X/Z probes by physical event and detector pattern,
    /// requiring consistent probabilities and unambiguous logical correction parity.
    ///
    /// @param noise Noise model with initialized localization.
    /// @param circuitIdentifier Circuit identifier from the owning circuit.
    /// @return Combined fault outcomes for the configured decoder contexts.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomes(const Noise& noise, const std::string& circuitIdentifier) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Native decoder hook; currently returns no corrections.
    ///
    /// @param defects Fired detector identities; do not affect the current result.
    /// @param state Unused simulator state.
    /// @return Empty logical-flip map.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>> Decode(
        const std::vector<Detector>& defects,
        const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns generated patch geometry for a logical block.
    ///
    /// @param logicalBlockId Block index.
    /// @return Rotated patch geometry.
    ////////////////////////////////////////////////////////////
    const RotatedPatchGeometry& GetPatchGeometry(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns generated stabilizer metadata for a logical block.
    ///
    /// @param logicalBlockId Block index.
    /// @return Stabilizer specifications.
    ////////////////////////////////////////////////////////////
    const std::vector<RotatedStabilizerSpec>& GetStabilizerSpecs(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured code distance.
    ///
    /// @return Odd rotated-code distance.
    ////////////////////////////////////////////////////////////
    std::size_t GetDistance() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the route schedule produced for two-patch operations.
    ///
    /// @return 3D route steps in logical scheduling order.
    ////////////////////////////////////////////////////////////
    const std::vector<RotatedPatchRouteStep>& GetRouteSchedule() const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of this encoding.
    ///
    /// @return A unique pointer to a copied RotatedSurfaceCode.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Resolves detector-round identities to bound measurement cycles and the terminal readout boundary.
    ///
    /// @param trace Recorded execution, measurements, and decoder diagnostics.
    ////////////////////////////////////////////////////////////
    void CompleteCircuitTrace(CircuitExecutionTrace& trace) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Combines ideal-memory probes by physical fault and detector parity.
    ///
    /// Branch identifiers are local to each probe. Outcomes with equal detector
    /// patterns are grouped within each probe and their probabilities are summed.
    /// Groups are joined only when their probabilities agree and each probe
    /// determines a unique logical parity. The primary probe validates the result;
    /// its individual branches and synthetic boundary events are retained.
    /// Boundary events are identified by FaultEvent::synthetic, never by a probability cutoff.
    ///
    /// @param primaryFaults Outcomes whose detectors, probabilities, and identifiers are retained.
    /// @param xFaults Outcomes measured in the logical X basis.
    /// @param zFaults Outcomes measured in the logical Z basis.
    /// @param primaryInitialization Primary logical preparation; omitted qubits use Z.
    /// @return Outcomes with joint X/Z correction components.
    /// @throws std::runtime_error If probe distributions cannot be joined consistently.
    ////////////////////////////////////////////////////////////
    static std::vector<FaultEvent> CombineMemoryProbeOutcomes(
        const std::vector<FaultEvent>& primaryFaults,
        const std::vector<FaultEvent>& xFaults,
        const std::vector<FaultEvent>& zFaults,
        const PauliEigenstate& primaryInitialization);

    ////////////////////////////////////////////////////////////
    /// @brief Maps a logical Pauli observable onto rotated-patch representatives.
    ///
    /// @param observable Logical observable using logical-qubit coordinates.
    /// @return Encoded Pauli representative, ignoring the input observable's global sign.
    ////////////////////////////////////////////////////////////
    PauliOperator EncodeObservable(const PauliOperator& observable) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts detector flips from syndrome measurement records.
    ///
    /// @param state Simulator after circuit evolution.
    /// @return Fired detector identities.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts detector defects after subtracting the clean baseline.
    ///
    /// Rotated syndrome extraction can produce deterministic clean detector
    /// activity for a given logical initialization.  MWPM should see only the
    /// baseline-relative defects, so this override removes the cached clean
    /// detector set for @p referenceInitialization from the raw detector flips.
    ///
    /// @param state Simulator after fault insertion and circuit evolution.
    /// @param referenceInitialization Logical preparation used to choose the baseline.
    /// @return Fired detector identities relative to the clean baseline.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDecoderDetectorFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts logical observable flips relative to an initialization.
    ///
    /// @param state Simulator after logical readout.
    /// @param referenceInitialization Expected logical eigenstate signs.
    /// @return Logical Pauli flips.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Lists logical states used to train decoder observable contexts.
    ///
    /// @param circuitIdentifier Circuit identifier from the owning circuit.
    /// @return Logical initialization labels used for decoder training.
    ////////////////////////////////////////////////////////////
    std::vector<PauliEigenstate> BuildDecoderTrainingInitializations(const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Finds the component circuit id for a configured readout row.
    ///
    /// @param initialization Logical preparation label for the configured row.
    /// @param observable Logical observable label for the configured row.
    /// @return First matching component identifier, or an empty string if no row matches.
    ////////////////////////////////////////////////////////////
    std::string FindDecoderCircuitIdentifier(const PauliEigenstate& initialization, const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Caches a missing ideal decoder-training state using StabilizerState.
    ///
    /// Does nothing when noisy initialization is enabled or the state is already cached.
    ///
    /// @param noise Noise model used by ideal-state encoding.
    /// @param initialization Logical preparation label to materialize.
    ////////////////////////////////////////////////////////////
    void EnsureDecoderTrainingInitialization(const Noise& noise, const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds all patch geometry and stabilizer metadata.
    ////////////////////////////////////////////////////////////
    void BuildPatches();

    ////////////////////////////////////////////////////////////
    /// @brief Builds one patch geometry object.
    ///
    /// @param logicalBlockId Logical block index.
    /// @return Generated patch geometry.
    ////////////////////////////////////////////////////////////
    RotatedPatchGeometry BuildPatchGeometry(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds stabilizer specifications for a patch.
    ///
    /// The support of an interior check is ordered northwest, northeast, southwest, southeast.
    /// Its schedule values are CNOT-layer indices. X and Z checks use mirrored hook-safe orders;
    /// truncated boundary checks retain the layers of the corresponding interior schedule so a
    /// single ancilla hook cannot shorten the logical operator crossing the patch.
    ///
    /// @param patchGeometry Patch geometry to inspect.
    /// @return Stabilizer specifications.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedStabilizerSpec> BuildStabilizerSpecs(const RotatedPatchGeometry& patchGeometry) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns data qubits for a logical block.
    ///
    /// @param logicalBlockId Logical block index.
    /// @return Data qubits.
    ////////////////////////////////////////////////////////////
    const std::vector<QubitCoordinates>& GetDataQubits(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the logical representative for a readout axis.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param axis Pauli axis X, Y, or Z.
    /// @return Frame-adjusted Z support for Z, or frame-adjusted X support otherwise.
    /// Y construction uses both supports through BuildLogicalPauliOperator.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetLogicalRepresentative(std::size_t logicalBlockId, char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the logical Pauli operator for the current frame.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param axis Pauli axis X, Y, or Z.
    /// @return Encoded logical Pauli operator.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildLogicalPauliOperator(std::size_t logicalBlockId, char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies a logical Pauli representative to the simulator state.
    ///
    /// @param state Simulator to mutate.
    /// @param logicalBlockId Logical block index.
    /// @param axis Logical Pauli axis X, Y, or Z.
    ////////////////////////////////////////////////////////////
    void ApplyLogicalPauliOperation(Simulator& state, std::size_t logicalBlockId, char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Measures a logical Pauli representative with a circuit-level ancilla.
    ///
    /// The measurement is implemented through basis changes, CNOT parity extraction,
    /// and an ancilla Z measurement so it is available to every simulator backend.
    ///
    /// @param state Simulator to mutate.
    /// @param logicalBlockId Logical block index that supplies the measurement ancilla.
    /// @param pauli Logical Pauli representative to measure.
    /// @return Measured eigenvalue sign.
    ////////////////////////////////////////////////////////////
    std::int8_t MeasureLogicalPauliSign(Simulator& state, std::size_t logicalBlockId, const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a syndrome-measurement schedule for one block.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param noise Unused noise policy; emitted operations are not evolved here.
    /// @param rounds Number of rounds to emit; zero is promoted to one.
    /// @param registerDetectors Whether detector records should be registered.
    /// @return Syndrome circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildSyndromeMeasurementCircuit(
        std::size_t logicalBlockId,
        const Noise& noise,
        std::size_t rounds,
        bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a logical operation circuit.
    ///
    /// @param logicalOperation Logical operation name.
    /// @param logicalQubits Logical qubits touched by the operation.
    /// @param logicalCycleIndex Logical cycle index.
    /// @param noise Noise policy.
    /// @return Encoded subcircuits for the operation.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitLayout> EncodeLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<QubitCoordinates>& logicalQubits,
        int logicalCycleIndex,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one logical reset.
    ///
    /// @param resetOperation Reset primitive.
    /// @param logicalBlockId Logical block index.
    /// @param noise Noise policy.
    /// @return Encoded reset circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeReset(const std::string& resetOperation, std::size_t logicalBlockId, const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one logical measurement.
    ///
    /// @param measurementOperation Measurement primitive.
    /// @param logicalBlockId Logical block index.
    /// @return Encoded measurement circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeMeasurement(const std::string& measurementOperation, std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a transversal single-qubit Clifford.
    ///
    /// @param logicalOperation Logical operation.
    /// @param logicalBlockId Logical block index.
    /// @return Encoded Clifford circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeSingleQubitGate(const std::string& logicalOperation, std::size_t logicalBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a pairwise transversal two-qubit Clifford.
    ///
    /// @param logicalOperation Logical two-qubit operation.
    /// @param controlBlockId Control block.
    /// @param targetBlockId Target block.
    /// @return Encoded two-qubit circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeTwoQubitGate(
        const std::string& logicalOperation,
        std::size_t controlBlockId,
        std::size_t targetBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Builds diagnostic Manhattan-route metadata without moving physical qubits.
    ///
    /// @param sourceBlockId Source patch block.
    /// @param targetBlockId Target patch block.
    /// @param logicalCycleIndex Logical cycle being scheduled.
    /// @return Route metadata.
    ////////////////////////////////////////////////////////////
    RotatedPatchRouteStep BuildRouteStep(std::size_t sourceBlockId, std::size_t targetBlockId, int logicalCycleIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds an ideal logical readout circuit.
    ///
    /// @param logicalQubit Logical qubit coordinate.
    /// @param axis Pauli readout axis.
    /// @return Readout circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildLogicalReadoutCircuit(const QubitCoordinates& logicalQubit, char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Binds registered syndrome records to simulator cycles.
    ///
    /// Uses the active fault-extraction reference when present; ordinary decoding
    /// obtains the initialization measurement prefix from its cached trial state.
    ///
    /// @param state Simulator measurement register to inspect.
    /// @param referenceInitialization Exact ideal initialization prefix, when known.
    ////////////////////////////////////////////////////////////
    void EnsureSyndromeMeasurementCyclesBound(const Simulator& state, const PauliEigenstate* referenceInitialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts detector flips with an optional exact initialization prefix.
    ///
    /// @param state Simulator after syndrome evolution.
    /// @param referenceInitialization Exact ideal initialization prefix, when known.
    /// @return Fired detector identities.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlipsForInitialization(
        const Simulator& state,
        const PauliEigenstate* referenceInitialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads a recorded syndrome sign, falling back to its predicted sign if missing.
    ///
    /// @param state Simulator measurement register.
    /// @param record Measurement record to read.
    /// @return Measured sign.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadSyndromeSign(const Simulator& state, const RotatedMeasurementRecord& record) const;

    ////////////////////////////////////////////////////////////
    /// @brief Maps the terminal stabilizer expectation to -1 if negative, +1 otherwise.
    ///
    /// @param state Simulator data state.
    /// @param spec Stabilizer specification to evaluate.
    /// @return Stabilizer sign.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadTerminalSyndromeSign(const Simulator& state, const RotatedStabilizerSpec& spec) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads the latest complete logical-support measurement, or peeks at the state.
    ///
    /// @param state Simulator measurement register.
    /// @param logicalQubit Logical qubit coordinate.
    /// @param axis Pauli readout axis.
    /// @param readout Explicit physical representative after an ideal inverse, or null for the body frame.
    /// @return Recorded sign, or a deterministic signed Pauli expectation.
    /// @throws std::runtime_error If measurements are absent, or incomplete support has no deterministic fallback.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadLogicalSign(
        const Simulator& state,
        const QubitCoordinates& logicalQubit,
        char axis,
        const PauliOperator* readout = nullptr) const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves the readout axis from explicit observable or preparation metadata.
    ///
    /// @param initialization Preparation axes for fidelity readout.
    /// @param logicalQubit Logical qubit coordinate.
    /// @param observable Observable metadata from the run.
    /// @return Explicit observable or preparation axis; unspecified preparation means Z.
    ////////////////////////////////////////////////////////////
    char ResolveReadoutAxis(
        const PauliEigenstate& initialization,
        const QubitCoordinates& logicalQubit,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies logical Pauli corrections to decoded registers.
    ///
    /// @param registers Registers to update.
    /// @param decodedFlipsByDecoder Decoder corrections.
    /// @param observable Observable metadata.
    /// @param initialization Preparation axes for fidelity readout.
    ////////////////////////////////////////////////////////////
    void ApplyLogicalCorrections(
        std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>>& registers,
        const std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>>& decodedFlipsByDecoder,
        const PauliOperator& observable,
        const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns or computes the fault-free rotated detector baseline.
    ///
    /// The result is cached by initialization key so cold MWPM topology
    /// construction can subtract deterministic clean syndrome activity without
    /// recomputing the ideal circuit for every fault branch.
    ///
    /// @param referenceInitialization Logical preparation used for the ideal run.
    /// @return Detector identities from the active extraction or cached trial reference, or an empty
    /// baseline when the requested ideal initialization is unavailable.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> CleanDetectorBaseline(const PauliEigenstate& referenceInitialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Configured odd code distance.
    ////////////////////////////////////////////////////////////
    std::size_t distance = 3;

    ////////////////////////////////////////////////////////////
    /// @brief Patch geometry by logical block id.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, RotatedPatchGeometry> patchGeometries;

    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer specifications by logical block id.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::vector<RotatedStabilizerSpec>> stabilizerSpecsByBlock;

    ////////////////////////////////////////////////////////////
    /// @brief Software logical frame by logical block id.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, RotatedLogicalFrame> logicalFrames;

    ////////////////////////////////////////////////////////////
    /// @brief Physical fidelity representatives in the restored preparation frame, keyed by preparation.
    ////////////////////////////////////////////////////////////
    std::unordered_map<PauliEigenstate, std::unordered_map<QubitCoordinates, PauliOperator>> fidelityReadoutPaulis;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Noise model active during Run for lazy context decoders.
    ////////////////////////////////////////////////////////////
    const Noise* activeDecodeNoise = nullptr;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief 3D route schedule emitted while compiling two-patch operations.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedPatchRouteStep> routeSchedule;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered syndrome measurement records.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedMeasurementRecord> measurementRecords;

    ////////////////////////////////////////////////////////////
    /// @brief Clean detector baseline by initialization cache key.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::string, std::vector<Detector>> cleanDetectorBaselineByInitKey;

    ////////////////////////////////////////////////////////////
    /// @brief Monotonic encoded-layout cycle counter for detector records.
    ////////////////////////////////////////////////////////////
    std::uint64_t encodedLayoutStepCounter = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether record-to-simulator cycle binding is current.
    ////////////////////////////////////////////////////////////
    mutable bool syndromeCycleBindingComplete = false;
};

////////////////////////////////////////////////////////////
/// @brief Appends all cycles from one circuit layout to another.
///
/// @param destination Circuit layout to extend.
/// @param source Circuit layout whose cycles are appended in order.
////////////////////////////////////////////////////////////
void AppendRotatedCircuitLayouts(CircuitLayout& destination, const CircuitLayout& source);

////////////////////////////////////////////////////////////
/// @brief Converts a simulator measurement value to a rotated readout sign.
///
/// @param measurement Raw measurement value from the simulator register.
/// @return @f$-1@f$ for negative values and @f$+1@f$ otherwise.
////////////////////////////////////////////////////////////
std::int8_t RotatedMeasurementSign(std::int8_t measurement);

////////////////////////////////////////////////////////////
/// @brief Builds a deterministic pseudo-random seed for rotated initialization.
///
/// @param initializationState Logical initialization labels.
/// @param distance Rotated patch distance.
/// @return Stable seed derived from sorted logical qubits and labels.
////////////////////////////////////////////////////////////
std::uint32_t RotatedInitializationSeed(const PauliEigenstate& initializationState, std::size_t distance);

////////////////////////////////////////////////////////////
/// @brief Toggles one detector in a keyed symmetric-difference map.
///
/// @param activeDetectors Detector map keyed by canonical detector identity.
/// @param detector Detector to add or remove.
////////////////////////////////////////////////////////////
void ToggleRotatedDetector(std::unordered_map<std::string, Detector>& activeDetectors, const Detector& detector);

////////////////////////////////////////////////////////////
/// @brief Mixes one scalar into a rotated fault-event fingerprint.
///
/// @param fingerprint Fingerprint updated in place.
/// @param value Scalar value to mix.
////////////////////////////////////////////////////////////
void MixRotatedFingerprint(RotatedFaultEventFingerprint& fingerprint, std::uint64_t value);

////////////////////////////////////////////////////////////
/// @brief Mixes a string into a rotated fault-event fingerprint.
///
/// @param fingerprint Fingerprint updated in place.
/// @param value String value to mix.
////////////////////////////////////////////////////////////
void MixRotatedFingerprint(RotatedFaultEventFingerprint& fingerprint, const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Mixes a qubit coordinate into a rotated fault-event fingerprint.
///
/// @param fingerprint Fingerprint updated in place.
/// @param qubit Qubit coordinate to mix.
////////////////////////////////////////////////////////////
void MixRotatedFingerprint(RotatedFaultEventFingerprint& fingerprint, const QubitCoordinates& qubit);

////////////////////////////////////////////////////////////
/// @brief Hashes detector family, sorted coordinates, and sorted measurement cycles.
///
/// @param detector Detector identity to fingerprint.
/// @return Deterministic detector fingerprint.
////////////////////////////////////////////////////////////
RotatedFaultEventFingerprint BuildRotatedDetectorFingerprint(const Detector& detector);

////////////////////////////////////////////////////////////
/// @brief Hashes a fault event after sorting location qubits and outcome contents.
///
/// Used for deduplication without a full-payload equality check; hash collisions
/// are possible, and location-qubit order is intentionally not distinguished.
/// The synthetic-event flag is included so decoder-only boundary events are not
/// identified with otherwise identical physical events.
///
/// @param faultEvent Fault event to fingerprint.
/// @return Deterministic fault-event fingerprint.
////////////////////////////////////////////////////////////
RotatedFaultEventFingerprint BuildRotatedFaultEventFingerprint(const FaultEvent& faultEvent);

////////////////////////////////////////////////////////////
/// @brief Computes a deterministic symmetric difference of two detector lists.
///
/// @param first First detector list.
/// @param second Second detector list.
/// @return Detectors occurring an odd number of times across both inputs, ordered by key.
////////////////////////////////////////////////////////////
std::vector<Detector> SymmetricDifferenceRotatedDetectors(
    const std::vector<Detector>& first,
    const std::vector<Detector>& second);

////////////////////////////////////////////////////////////
/// @brief Trims surrounding characters recognized by std::isspace.
///
/// @param value String to trim.
/// @return Trimmed substring.
////////////////////////////////////////////////////////////
std::string TrimRotatedArgument(const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Extracts the rotated-code distance from supported argument formats.
///
/// Accepts empty/default, bare integers, @c distance=, @c qubits=, and legacy
/// colon-delimited distance fields.
///
/// @param encodingArgs Raw argument string.
/// @return Parsed distance value, before odd/minimum validation.
/// @throws std::invalid_argument if no supported distance format is present.
////////////////////////////////////////////////////////////
std::size_t ExtractRotatedDistanceValue(const std::string& encodingArgs);

////////////////////////////////////////////////////////////
/// @brief Returns syndrome-round count required for the active localization policy.
///
/// @param noise Noise model whose localization policy is active.
/// @param distance Rotated patch distance.
/// @return @p distance for fault-tolerant localization, otherwise @c 1.
////////////////////////////////////////////////////////////
std::size_t GetRotatedRoundCount(const Noise& noise, std::size_t distance);

////////////////////////////////////////////////////////////
/// @brief Multiplies measurement signs over a logical readout support.
///
/// @param measurementRound Measurement values from one simulator round.
/// @param support Qubits whose signs are multiplied.
/// @return Product sign over @p support.
/// @throws std::runtime_error if any support qubit is missing.
////////////////////////////////////////////////////////////
std::int8_t ProductRotatedMeasurementSigns(
    const std::unordered_map<QubitCoordinates, std::int8_t>& measurementRound,
    const std::vector<QubitCoordinates>& support);

////////////////////////////////////////////////////////////
/// @brief Checks whether one measurement round contains all support qubits.
///
/// @param measurementRound Measurement values from one simulator round.
/// @param support Qubits expected in the round.
/// @return Whether every support qubit is present.
////////////////////////////////////////////////////////////
bool RotatedRoundContainsSupport(
    const std::unordered_map<QubitCoordinates, std::int8_t>& measurementRound,
    const std::vector<QubitCoordinates>& support);

////////////////////////////////////////////////////////////
/// @brief Expected logical sign for a rotated initialization label.
///
/// Missing initialization labels default to @f$+1@f$.
///
/// @param initializationState Logical initialization labels.
/// @param logicalQubit Logical qubit to inspect.
/// @return Expected sign for @p logicalQubit.
////////////////////////////////////////////////////////////
std::int8_t RotatedExpectedSign(const PauliEigenstate& initializationState, const QubitCoordinates& logicalQubit);

////////////////////////////////////////////////////////////
/// @brief Decoder correction letters that anticommute with a readout axis.
///
/// @param axis Logical readout axis.
/// @return Pauli correction letters to emit for that axis.
////////////////////////////////////////////////////////////
std::vector<char> RotatedCorrectionLettersForAxis(char axis);

////////////////////////////////////////////////////////////
/// @brief Advances simulator cycle index beyond all existing measurement rounds.
///
/// @param simulator Simulator whose cycle index is updated in place.
////////////////////////////////////////////////////////////
void AdvanceRotatedSimulatorCycleIndexPastMeasurements(Simulator& simulator);

#endif  // ROTATED_SURFACE_CODE_HPP
