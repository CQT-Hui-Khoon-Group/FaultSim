////////////////////////////////////////////////////////////
/// @file RotatedSurfaceCode.hpp
/// @brief Rotated surface-code shaped error-correction implementation.
///
/// This file defines a current ErrorCorrectionCodeBase implementation for
/// rotated surface-code workflows. The implementation exposes patch geometry,
/// stabilizer metadata, syndrome records, encoded logical circuits, and decoder
/// hooks used by FaultSim's MWPM integration.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ROTATED_SURFACE_CODE_HPP
#define ROTATED_SURFACE_CODE_HPP

#include "ErrorCorrectionCodeBase.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct RotatedStabilizerSpec
/// @brief Metadata for one rotated-patch stabilizer measurement.
////////////////////////////////////////////////////////////
struct RotatedStabilizerSpec {
  ///////////////////////////////////////////
  /// @brief Stable index within a patch.
  ///////////////////////////////////////////
  int stabilizerId = 0;

  ///////////////////////////////////////////
  /// @brief Pauli type measured by this stabilizer.
  ///////////////////////////////////////////
  char pauliType = 'Z';

  ///////////////////////////////////////////
  /// @brief Data-qubit support of the check.
  ///////////////////////////////////////////
  std::vector<QubitCoordinates> support;

  ///////////////////////////////////////////
  /// @brief Ancilla qubit used to record the check.
  ///////////////////////////////////////////
  QubitCoordinates ancilla;

  ///////////////////////////////////////////
  /// @brief Deterministic coupling order for the support qubits.
  ///////////////////////////////////////////
  std::vector<int> scheduleOrder;

  ///////////////////////////////////////////
  /// @brief Expected sign for a clean detector round.
  ///////////////////////////////////////////
  std::int8_t expectedSign = 1;

  ///////////////////////////////////////////
  /// @brief Whether the first outcome is deterministic in the current flow.
  ///////////////////////////////////////////
  bool deterministicFirstOutcome = true;
};

////////////////////////////////////////////////////////////
/// @struct RotatedPatchGeometry
/// @brief Coordinates and logical representatives for one rotated patch.
////////////////////////////////////////////////////////////
struct RotatedPatchGeometry {
  ///////////////////////////////////////////
  /// @brief Logical block index.
  ///////////////////////////////////////////
  int logicalBlockId = 0;

  ///////////////////////////////////////////
  /// @brief Odd rotated-code distance.
  ///////////////////////////////////////////
  int distance = 3;

  ///////////////////////////////////////////
  /// @brief Logical cell coordinate assigned by the router.
  ///////////////////////////////////////////
  QubitCoordinates latticeCell;

  ///////////////////////////////////////////
  /// @brief Data qubits in row-major rotated-patch order.
  ///////////////////////////////////////////
  std::vector<QubitCoordinates> dataQubits;

  ///////////////////////////////////////////
  /// @brief Syndrome ancillas in stabilizer order.
  ///////////////////////////////////////////
  std::vector<QubitCoordinates> syndromeQubits;

  ///////////////////////////////////////////
  /// @brief Active logical X representative.
  ///////////////////////////////////////////
  std::vector<QubitCoordinates> logicalXRepresentative;

  ///////////////////////////////////////////
  /// @brief Active logical Z representative.
  ///////////////////////////////////////////
  std::vector<QubitCoordinates> logicalZRepresentative;
};

////////////////////////////////////////////////////////////
/// @struct RotatedMeasurementRecord
/// @brief One detector-producing syndrome measurement record.
////////////////////////////////////////////////////////////
struct RotatedMeasurementRecord {
  ///////////////////////////////////////////
  /// @brief Logical block index.
  ///////////////////////////////////////////
  int logicalBlockId = 0;

  ///////////////////////////////////////////
  /// @brief Stabilizer index within the block.
  ///////////////////////////////////////////
  int stabilizerId = 0;

  ///////////////////////////////////////////
  /// @brief Syndrome round index.
  ///////////////////////////////////////////
  int roundIndex = 0;

  ///////////////////////////////////////////
  /// @brief Encoded layout cycle for this measurement.
  ///////////////////////////////////////////
  std::uint64_t measurementCycleIndex = 0;

  ///////////////////////////////////////////
  /// @brief Simulator measurement-register cycle bound after evolution.
  ///////////////////////////////////////////
  std::uint64_t simulatorMeasurementCycle = 0;

  ///////////////////////////////////////////
  /// @brief Prior simulator measurement cycle used as a first-round reference.
  ///////////////////////////////////////////
  std::uint64_t referenceSimulatorMeasurementCycle = 0;

  ///////////////////////////////////////////
  /// @brief Whether a prior reference measurement cycle is available.
  ///////////////////////////////////////////
  bool hasReferenceSimulatorMeasurementCycle = false;

  ///////////////////////////////////////////
  /// @brief Ancilla coordinate measured by this record.
  ///////////////////////////////////////////
  QubitCoordinates ancilla;

  ///////////////////////////////////////////
  /// @brief Detector identity passed to algorithmic decoders.
  ///////////////////////////////////////////
  Detector detectorIdentity;

  ///////////////////////////////////////////
  /// @brief Predicted clean sign.
  ///////////////////////////////////////////
  std::int8_t predictedSign = 1;
};

////////////////////////////////////////////////////////////
/// @struct RotatedLogicalFrame
/// @brief Software frame for one rotated logical patch.
////////////////////////////////////////////////////////////
struct RotatedLogicalFrame {
  ///////////////////////////////////////////
  /// @brief Sign multiplier for logical X readout.
  ///////////////////////////////////////////
  std::int8_t xSign = 1;

  ///////////////////////////////////////////
  /// @brief Sign multiplier for logical Z readout.
  ///////////////////////////////////////////
  std::int8_t zSign = 1;

  ///////////////////////////////////////////
  /// @brief Sign multiplier for logical Y readout.
  ///////////////////////////////////////////
  std::int8_t ySign = 1;

  ///////////////////////////////////////////
  /// @brief True when X/Z representatives have been swapped by the frame.
  ///////////////////////////////////////////
  bool representativesSwapped = false;
};

////////////////////////////////////////////////////////////
/// @struct RotatedPatchRouteStep
/// @brief One scheduled space-time route between logical patches.
////////////////////////////////////////////////////////////
struct RotatedPatchRouteStep {
  ///////////////////////////////////////////
  /// @brief Logical circuit cycle that requested the route.
  ///////////////////////////////////////////
  int logicalCycleIndex = 0;

  ///////////////////////////////////////////
  /// @brief Source logical block.
  ///////////////////////////////////////////
  int sourceBlockId = 0;

  ///////////////////////////////////////////
  /// @brief Target logical block.
  ///////////////////////////////////////////
  int targetBlockId = 0;

  ///////////////////////////////////////////
  /// @brief Source router cell.
  ///////////////////////////////////////////
  QubitCoordinates sourceCell;

  ///////////////////////////////////////////
  /// @brief Target router cell.
  ///////////////////////////////////////////
  QubitCoordinates targetCell;

  ///////////////////////////////////////////
  /// @brief Manhattan path through code-beat space.
  ///////////////////////////////////////////
  std::vector<QubitCoordinates> spaceTimePath;

  ///////////////////////////////////////////
  /// @brief True when orientation alignment is fused into the move.
  ///////////////////////////////////////////
  bool rotatesDuringMove = false;
};

////////////////////////////////////////////////////////////
/// @struct RotatedFaultEventFingerprint
/// @brief Compact stable fingerprint for rotated fault-event deduplication.
////////////////////////////////////////////////////////////
struct RotatedFaultEventFingerprint {
  ///////////////////////////////////////////
  /// @brief First mixed fingerprint lane.
  ///////////////////////////////////////////
  std::uint64_t first = 1469598103934665603ULL;

  ///////////////////////////////////////////
  /// @brief Second mixed fingerprint lane.
  ///////////////////////////////////////////
  std::uint64_t second = 1099511628211ULL;

  ////////////////////////////////////////////////////////////
  /// @brief Compares two fingerprints for exact equality.
  ///
  /// @param rhs Fingerprint to compare against.
  /// @return True when both fingerprint lanes match.
  ////////////////////////////////////////////////////////////
  bool operator==(
      const RotatedFaultEventFingerprint& rhs) const;
};

////////////////////////////////////////////////////////////
/// @struct RotatedFaultEventFingerprintHash
/// @brief Hash functor for rotated fault-event fingerprints.
////////////////////////////////////////////////////////////
struct RotatedFaultEventFingerprintHash {
  ////////////////////////////////////////////////////////////
  /// @brief Combines both fingerprint lanes into a hash value.
  ///
  /// @param fingerprint Fingerprint to hash.
  /// @return Hash value suitable for unordered containers.
  ////////////////////////////////////////////////////////////
  std::size_t operator()(
      const RotatedFaultEventFingerprint& fingerprint) const;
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
    /// @brief Constructor for the RotatedSurfaceCode class.
    ///
    /// @param encodingArgs Text inside RotatedSurfaceCode parentheses.
    /// @param simulatorIdentifier Quantum simulator backend identifier.
    ////////////////////////////////////////////////////////////
    RotatedSurfaceCode(
        const std::string& encodingArgs,
        const std::string& simulatorIdentifier = "StabilizerState");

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
    static std::string NormalizeArgumentFormat(
        const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes the logical circuit into rotated-patch subcircuits.
    ///
    /// @param noise Noise policy used for syndrome-round depth.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(
        Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Runs trials with the active noise available to context decoders.
    ///
    /// @param noise Fault localization and channel sampling for trial evolution.
    /// @param decoding Decoder registry used for native and MWPM corrections.
    /// @param simulatorIdentifier Quantum simulator backend for trial evolution.
    /// @return Trial data keyed by decoder id then circuit configuration id.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, TrialData>> Run(
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier = "StabilizerState") override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares an ideal encoded product-state representative.
    ///
    /// @param initializationState Logical Pauli eigenstate labels.
    /// @param noise Reserved for future projection policies.
    /// @param simulatorIdentifier Backend used to materialize the state.
    /// @return Simulator holding the encoded state.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes syndrome defects into per-decoder logical measurement registers.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable) override;

    ////////////////////////////////////////////////////////////
    /// @brief Joint Pauli observable expectation per decoder after ideal readout evolution.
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
    ///
    /// @param noise Noise model with initialized localization.
    /// @param circuitIdentifier Circuit identifier from the owning circuit.
    /// @return Combined fault outcomes for the configured decoder contexts.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& circuitIdentifier) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Native decoder for fired rotated-patch detectors.
    ///
    /// @param defects Fired detector identities.
    /// @param state Simulator containing the measurement register.
    /// @return Logical Pauli flips inferred from terminal detector records.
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
    const RotatedPatchGeometry& GetPatchGeometry(
        int logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns generated stabilizer metadata for a logical block.
    ///
    /// @param logicalBlockId Block index.
    /// @return Stabilizer specifications.
    ////////////////////////////////////////////////////////////
    const std::vector<RotatedStabilizerSpec>& GetStabilizerSpecs(
        int logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured code distance.
    ///
    /// @return Odd rotated-code distance.
    ////////////////////////////////////////////////////////////
    int GetDistance() const;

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
    /// @brief Maps a logical Pauli observable onto rotated-patch representatives.
    ///
    /// @param observable Logical observable using logical-qubit coordinates.
    /// @return Encoded Pauli representative on rotated surface-code data qubits.
    ////////////////////////////////////////////////////////////
    PauliOperator EncodeObservable(
        const PauliOperator& observable) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts detector flips from syndrome measurement records.
    ///
    /// @param state Simulator after circuit evolution.
    /// @return Fired detector identities.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlips(
        const Simulator& state) const override;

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
    /// @brief Builds the fault-outcome cache id, sharing ideal-SPAM memory rows.
    ////////////////////////////////////////////////////////////
    std::string BuildFaultOutcomeCircuitCacheKey(
        const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Lists logical states used to train decoder observable contexts.
    ////////////////////////////////////////////////////////////
    std::vector<PauliEigenstate> BuildDecoderTrainingInitializations(
        const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Finds the component circuit id for a configured readout row.
    ////////////////////////////////////////////////////////////
    std::string FindDecoderCircuitIdentifier(
        const PauliEigenstate& initialization,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Materializes an ideal decoder-training state when it was not a row input.
    ////////////////////////////////////////////////////////////
    void EnsureDecoderTrainingInitialization(
        const Noise& noise,
        const PauliEigenstate& initialization) const;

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
    RotatedPatchGeometry BuildPatchGeometry(
        int logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds stabilizer specifications for a patch.
    ///
    /// @param patchGeometry Patch geometry to inspect.
    /// @return Stabilizer specifications.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedStabilizerSpec> BuildStabilizerSpecs(
        const RotatedPatchGeometry& patchGeometry) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns data qubits for a logical block.
    ///
    /// @param logicalBlockId Logical block index.
    /// @return Data qubits.
    ////////////////////////////////////////////////////////////
    const std::vector<QubitCoordinates>& GetDataQubits(
        int logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the logical representative for a readout axis.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param axis Pauli axis X, Y, or Z.
    /// @return Representative support.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetLogicalRepresentative(
        int logicalBlockId,
        char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the logical Pauli operator for the current frame.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param axis Pauli axis X, Y, or Z.
    /// @return Encoded logical Pauli operator.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildLogicalPauliOperator(
        int logicalBlockId,
        char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies a logical Pauli representative to the simulator state.
    ///
    /// @param state Simulator to mutate.
    /// @param logicalBlockId Logical block index.
    /// @param axis Logical Pauli axis X, Y, or Z.
    ////////////////////////////////////////////////////////////
    void ApplyLogicalPauliOperation(
        Simulator& state,
        int logicalBlockId,
        char axis) const;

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
    std::int8_t MeasureLogicalPauliSign(
        Simulator& state,
        int logicalBlockId,
        const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a syndrome-measurement schedule for one block.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param noise Noise policy.
    /// @param rounds Number of rounds to emit.
    /// @param registerDetectors Whether detector records should be registered.
    /// @return Syndrome circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildSyndromeMeasurementCircuit(
        int logicalBlockId,
        const Noise& noise,
        int rounds,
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
    CircuitLayout EncodeReset(
        const std::string& resetOperation,
        int logicalBlockId,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one logical measurement.
    ///
    /// @param measurementOperation Measurement primitive.
    /// @param logicalBlockId Logical block index.
    /// @return Encoded measurement circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeMeasurement(
        const std::string& measurementOperation,
        int logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a transversal single-qubit Clifford.
    ///
    /// @param logicalOperation Logical operation.
    /// @param logicalBlockId Logical block index.
    /// @return Encoded Clifford circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeSingleQubitGate(
        const std::string& logicalOperation,
        int logicalBlockId);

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
        int controlBlockId,
        int targetBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a Manhattan route through code-beat space.
    ///
    /// @param sourceBlockId Source patch block.
    /// @param targetBlockId Target patch block.
    /// @param logicalCycleIndex Logical cycle being scheduled.
    /// @return Route metadata.
    ////////////////////////////////////////////////////////////
    RotatedPatchRouteStep BuildRouteStep(
        int sourceBlockId,
        int targetBlockId,
        int logicalCycleIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds an ideal logical readout circuit.
    ///
    /// @param logicalQubit Logical qubit coordinate.
    /// @param axis Pauli readout axis.
    /// @return Readout circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildLogicalReadoutCircuit(
        const QubitCoordinates& logicalQubit,
        char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Binds registered syndrome records to simulator cycles.
    ///
    /// @param state Simulator measurement register to inspect.
    ////////////////////////////////////////////////////////////
    void EnsureSyndromeMeasurementCyclesBound(
        const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads a clean syndrome sign from one record.
    ///
    /// @param state Simulator measurement register.
    /// @param record Measurement record to read.
    /// @return Measured sign.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadSyndromeSign(
        const Simulator& state,
        const RotatedMeasurementRecord& record) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads the terminal perfect stabilizer sign from data.
    ///
    /// @param state Simulator data state.
    /// @param spec Stabilizer specification to evaluate.
    /// @return Stabilizer sign.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadTerminalSyndromeSign(
        const Simulator& state,
        const RotatedStabilizerSpec& spec) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads the latest logical sign for one logical qubit.
    ///
    /// @param state Simulator measurement register.
    /// @param logicalQubit Logical qubit coordinate.
    /// @param axis Pauli readout axis.
    /// @return Logical sign.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadLogicalSign(
        const Simulator& state,
        const QubitCoordinates& logicalQubit,
        char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Infers readout axis from the observable or latest support.
    ///
    /// @param state Simulator measurement register.
    /// @param logicalQubit Logical qubit coordinate.
    /// @param observable Observable metadata from the run.
    /// @return Pauli axis.
    ////////////////////////////////////////////////////////////
    char InferReadoutAxis(
        const Simulator& state,
        const QubitCoordinates& logicalQubit,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies logical Pauli corrections to decoded registers.
    ///
    /// @param registers Registers to update.
    /// @param decodedFlipsByDecoder Decoder corrections.
    /// @param observable Observable metadata.
    ////////////////////////////////////////////////////////////
    void ApplyLogicalCorrections(
        std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>>& registers,
        const std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>>& decodedFlipsByDecoder,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns or computes the fault-free rotated detector baseline.
    ///
    /// The result is cached by initialization key so cold MWPM topology
    /// construction can subtract deterministic clean syndrome activity without
    /// recomputing the ideal circuit for every fault branch.
    ///
    /// @param referenceInitialization Logical preparation used for the ideal run.
    /// @return Detector identities that fire in the clean circuit.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> CleanDetectorBaseline(
        const PauliEigenstate& referenceInitialization) const;

    ///////////////////////////////////////////
    /// @brief Configured odd code distance.
    ///////////////////////////////////////////
    int distance = 3;

    ///////////////////////////////////////////
    /// @brief Patch geometry by logical block id.
    ///////////////////////////////////////////
    std::unordered_map<int, RotatedPatchGeometry> patchGeometries;

    ///////////////////////////////////////////
    /// @brief Stabilizer specifications by logical block id.
    ///////////////////////////////////////////
    std::unordered_map<int, std::vector<RotatedStabilizerSpec>> stabilizerSpecsByBlock;

    ///////////////////////////////////////////
    /// @brief Software logical frame by logical block id.
    ///////////////////////////////////////////
    std::unordered_map<int, RotatedLogicalFrame> logicalFrames;

  protected:
    ///////////////////////////////////////////
    /// @brief Noise model active during Run for lazy context decoders.
    ///////////////////////////////////////////
    const Noise* activeDecodeNoise = nullptr;

  private:

    ///////////////////////////////////////////
    /// @brief 3D route schedule emitted while compiling two-patch operations.
    ///////////////////////////////////////////
    std::vector<RotatedPatchRouteStep> routeSchedule;

    ///////////////////////////////////////////
    /// @brief Ordered syndrome measurement records.
    ///////////////////////////////////////////
    std::vector<RotatedMeasurementRecord> measurementRecords;

    ///////////////////////////////////////////
    /// @brief Clean detector baseline by initialization cache key.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::string, std::vector<Detector>> cleanDetectorBaselineByInitKey;

    ///////////////////////////////////////////
    /// @brief Monotonic encoded-layout cycle counter for detector records.
    ///////////////////////////////////////////
    std::uint64_t encodedLayoutStepCounter = 0;

    ///////////////////////////////////////////
    /// @brief Whether record-to-simulator cycle binding is current.
    ///////////////////////////////////////////
    mutable bool syndromeCycleBindingComplete = false;

};

////////////////////////////////////////////////////////////
/// @brief Appends all cycles from one circuit layout to another.
///
/// @param destination Circuit layout to extend.
/// @param source Circuit layout whose cycles are appended in order.
////////////////////////////////////////////////////////////
void AppendRotatedCircuitLayouts(
    CircuitLayout& destination,
    const CircuitLayout& source);

////////////////////////////////////////////////////////////
/// @brief Converts a simulator measurement value to a rotated readout sign.
///
/// @param measurement Raw measurement value from the simulator register.
/// @return @f$-1@f$ for negative values and @f$+1@f$ otherwise.
////////////////////////////////////////////////////////////
std::int8_t RotatedMeasurementSign(
    std::int8_t measurement);

////////////////////////////////////////////////////////////
/// @brief Builds a deterministic pseudo-random seed for rotated initialization.
///
/// @param initializationState Logical initialization labels.
/// @param distance Rotated patch distance.
/// @return Stable seed derived from sorted logical qubits and labels.
////////////////////////////////////////////////////////////
std::uint32_t RotatedInitializationSeed(
    const PauliEigenstate& initializationState,
    int distance);

////////////////////////////////////////////////////////////
/// @brief Toggles one detector in a keyed symmetric-difference map.
///
/// @param activeDetectors Detector map keyed by canonical detector identity.
/// @param detector Detector to add or remove.
////////////////////////////////////////////////////////////
void ToggleRotatedDetector(
    std::unordered_map<std::string, Detector>& activeDetectors,
    const Detector& detector);

////////////////////////////////////////////////////////////
/// @brief Mixes one scalar into a rotated fault-event fingerprint.
///
/// @param fingerprint Fingerprint updated in place.
/// @param value Scalar value to mix.
////////////////////////////////////////////////////////////
void MixRotatedFingerprint(
    RotatedFaultEventFingerprint& fingerprint,
    std::uint64_t value);

////////////////////////////////////////////////////////////
/// @brief Mixes a string into a rotated fault-event fingerprint.
///
/// @param fingerprint Fingerprint updated in place.
/// @param value String value to mix.
////////////////////////////////////////////////////////////
void MixRotatedFingerprint(
    RotatedFaultEventFingerprint& fingerprint,
    const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Mixes a qubit coordinate into a rotated fault-event fingerprint.
///
/// @param fingerprint Fingerprint updated in place.
/// @param qubit Qubit coordinate to mix.
////////////////////////////////////////////////////////////
void MixRotatedFingerprint(
    RotatedFaultEventFingerprint& fingerprint,
    const QubitCoordinates& qubit);

////////////////////////////////////////////////////////////
/// @brief Builds a compact exact-shape fingerprint for a detector identity.
///
/// @param detector Detector identity to fingerprint.
/// @return Deterministic detector fingerprint.
////////////////////////////////////////////////////////////
RotatedFaultEventFingerprint BuildRotatedDetectorFingerprint(
    const Detector& detector);

////////////////////////////////////////////////////////////
/// @brief Builds a compact exact-shape fingerprint for one fault event.
///
/// @param faultEvent Fault event to fingerprint.
/// @return Deterministic fault-event fingerprint.
////////////////////////////////////////////////////////////
RotatedFaultEventFingerprint BuildRotatedFaultEventFingerprint(
    const FaultEvent& faultEvent);

////////////////////////////////////////////////////////////
/// @brief Computes a deterministic symmetric difference of two detector lists.
///
/// @param first First detector list.
/// @param second Second detector list.
/// @return Detectors that appear in exactly one input, ordered by detector key.
////////////////////////////////////////////////////////////
std::vector<Detector> SymmetricDifferenceRotatedDetectors(
    const std::vector<Detector>& first,
    const std::vector<Detector>& second);

////////////////////////////////////////////////////////////
/// @brief Trims ASCII whitespace around a rotated-code argument fragment.
///
/// @param value String to trim.
/// @return Trimmed substring.
////////////////////////////////////////////////////////////
std::string TrimRotatedArgument(
    const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Checks whether a string contains only decimal digits.
///
/// @param value Candidate integer string.
/// @return Whether @p value is non-empty and all characters are digits.
////////////////////////////////////////////////////////////
bool IsRotatedIntegerString(
    const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Parses a positive integer from a rotated-code argument value.
///
/// @param value Raw value to trim and parse.
/// @param source Source argument used in error messages.
/// @return Parsed integer.
/// @throws std::invalid_argument if @p value is not decimal digits.
////////////////////////////////////////////////////////////
int ParseRotatedPositiveInteger(
    const std::string& value,
    const std::string& source);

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
int ExtractRotatedDistanceValue(
    const std::string& encodingArgs);

////////////////////////////////////////////////////////////
/// @brief Returns syndrome-round count required for the active localization policy.
///
/// @param noise Noise model whose localization policy is active.
/// @param distance Rotated patch distance.
/// @return @p distance for fault-tolerant localization, otherwise @c 1.
////////////////////////////////////////////////////////////
int GetRotatedRoundCount(
    const Noise& noise,
    int distance);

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
std::int8_t RotatedExpectedSign(
    const PauliEigenstate& initializationState,
    const QubitCoordinates& logicalQubit);

////////////////////////////////////////////////////////////
/// @brief Decoder correction letters that anticommute with a readout axis.
///
/// @param axis Logical readout axis.
/// @return Pauli correction letters to emit for that axis.
////////////////////////////////////////////////////////////
std::vector<char> RotatedCorrectionLettersForAxis(
    char axis);

////////////////////////////////////////////////////////////
/// @brief Advances simulator cycle index beyond all existing measurement rounds.
///
/// @param simulator Simulator whose cycle index is updated in place.
////////////////////////////////////////////////////////////
void AdvanceRotatedSimulatorCycleIndexPastMeasurements(
    Simulator& simulator);

#endif  // ROTATED_SURFACE_CODE_HPP

// ////////////////////////////////////////////////////////////
// /// @file RotatedSurfaceCode.hpp
// /// @brief Rotated surface code implementation for quantum error correction and fault-tolerant computation.
// ///
// /// This file contains the definition of the RotatedSurfaceCode class, which implements
// /// the rotated surface code for quantum error correction in FaultSim. The class provides
// /// comprehensive functionality for encoding logical circuits, generating physical circuits,
// /// constructing decoder graphs, and managing syndrome extraction for fault-tolerant
// /// quantum computation using topological error correction.
// ///
// /// Author: Mark Myers II with the aid of Cursor
// /// Tabsize: 2 spaces
// ////////////////////////////////////////////////////////////

// #ifndef ROTATED_SURFACE_CODE_HPP
// #define ROTATED_SURFACE_CODE_HPP

// #include <Simulation/Simulator/StabilizerState.hpp>

// #include <cmath>
// #include <iostream>
// #include <sstream>
// #include <stdexcept>
// #include <string>
// #include <unordered_map>
// #include <unordered_set>
// #include <utility>
// #include <vector>

// #include "EncodingBase.hpp"

// using PatchParameters = std::tuple<int, int, std::string, std::string, std::string, std::string, std::string, std::vector<std::tuple<int, int>>, std::tuple<int, int>>;

// ////////////////////////////////////////////////////////////
// /// @class RotatedSurfaceCode
// /// @brief Represents the rotated surface code encoding scheme.
// ///
// /// This class implements the rotated surface code for quantum error correction.
// /// It provides functions to encode logical operations, manage qubits, and generate
// /// the corresponding physical circuits and decoder graphs. The rotated surface
// /// code uses a rectangular or square patch defined by code distances in the X and Z directions.
// ////////////////////////////////////////////////////////////
// class RotatedSurfaceCode : public EncodingBase {
//   public:
//     ////////////////////////////////////////////////////////////
//     /// @brief Constructor for the RotatedSurfaceCode class.
//     ///
//     /// Initializes the rotated surface code using the logical circuit layout and
//     /// the specified code distances in X and Z directions.
//     ///
//     /// @param logicalLayout The logical circuit layout to be encoded.
//     /// @param observedQubits The qubits measurements outcomes being tracked in circuit.
//     /// @param codeDistances A map specifying the code distances (e.g., {"X": 3, "Z": 5}).
//     /// @param noise The noise object that determines some structures of the encoded circuit.
//     ////////////////////////////////////////////////////////////
//     RotatedSurfaceCode(
//         const CircuitLayout& logicalLayout,
//         const std::unordered_map<QubitCoordinates, std::vector<int>>& observedQubits,
//         const std::unordered_map<std::string, int>& codeDistances,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////
//     /// @brief Constructs the mapping between logical and physical qubits.
//     ///
//     /// This function populates the `logicalEncodingCoordinateMapping` by mapping
//     /// logical qubits to their corresponding physical qubits based on the rotated
//     /// surface code structure.
//     ////////////////////////////////////////////////////////////
//     void Setup() override;

//     ////////////////////////////////////////////////////////////
//     /// @brief Expands the entire logical circuit into a physical circuit.
//     ///
//     /// This method takes the previously constructed map and assembles the full physical
//     /// circuit. It stores the expanded circuit layout in the class.
//     ///
//     /// @param noise The noise object that determines some structures of the encoded circuit.
//     ////////////////////////////////////////////////////////////
//     void EncodeCircuit(
//         const Noise& noise) override;

//     ////////////////////////////////////////////////////////////
//     /// @brief Encodes a specific logical operation into a physical circuit.
//     ///
//     /// This function takes a logical operation and a set of logical qubits (represented as
//     /// vectors of coordinates) and returns the corresponding physical circuit layout
//     /// for the encoded operation.
//     ///
//     /// @param logicalOperation The logical operation to be encoded.
//     /// @param logicalQubits The logical qubits involved in the operation.
//     /// @param logicalCycleIndex The logical instruction cycle where this operation is taking place.
//     /// @param noise The noise object that determines some structures of the encoded circuit.
//     ///
//     /// @return The encoded logical operation circuit.
//     ////////////////////////////////////////////////////////////
//     virtual CircuitLayout EncodeLogicalOperation(
//         const std::string& logicalOperation,
//         const std::vector<QubitCoordinates>& logicalQubits,
//         const int logicalCycleIndex,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////////////////////////////////////////////
//     /// @brief Generates stabilizers for a rotated surface code patch.
//     ///
//     /// This function constructs the stabilizers (both bulk and boundary) for a patch of the rotated
//     /// surface code defined by width and height, boundary conditions, checkerboard pattern, and the
//     /// presence of long stabilizers. It returns a structured list of stabilizers, each consisting of
//     /// ancillary qubits and their associated data qubits along with the Pauli type ("X", "Z", etc.).
//     ///
//     /// Only two of the four boundary direction vectors (top, right, left, bottom) are allowed to
//     /// contain two separate strings (i.e., for split boundaries). An exception is thrown if more
//     /// than two boundary vectors are split.
//     ///
//     /// @param patchParameters Containing:
//     ///        - width The width of the patch in 2D coordinates.
//     ///        - height The height of the patch in 2D coordinates.
//     ///        - topBoundaries A string specifying the top boundary types. Max 2 elements.
//     ///        - rightBoundaries A string specifying the right boundary types. Max 2 elements.
//     ///        - leftBoundaries A string specifying the left boundary types. Max 2 elements.
//     ///        - bottomBoundaries A string specifying the bottom boundary types. Max 2 elements.
//     ///        - checkerPattern The pattern indicating whether the top-left stabilizer is "X" or "Z".
//     ///        - longStabilizers A list of (row, col) positions indicating locations of long stabilizers.
//     ///          If row == -1, then the entire column is filled with long stabilizers.
//     ///        - coordinateOffset The offset for the patch on the qubit grid.
//     /// @param reversedSchedule Reverse the schedule for the tabilizer measurments.
//     /// @return A tuple containing a map of logical operators and a vector of stabilizers where each stabilizer is a tuple containing:
//     ///         - A vector of ancilla qubit coordinates (vector<vector<int>>)
//     ///         - A vector of tuples ("PauliType", vector<std::vector<int>>) for each stabilizer type and data qubits involved.
//     ////////////////////////////////////////////////////////////////////////////////////////////////////
//     std::tuple<std::vector<Stabilizer>, std::unordered_map<std::string, std::unordered_set<QubitCoordinates>>>
//     GeneratePatchStabilizers(
//         const PatchParameters& patchParameters,
//         const bool reversedSchedule = false);

//     std::tuple<
//         PatchParameters,
//         std::unordered_set<QubitCoordinates>,
//         std::unordered_set<QubitCoordinates>>
//     ConvertToYPatch(
//         PatchParameters patchParameters);

//     std::tuple<
//         CircuitLayout,
//         std::unordered_set<QubitCoordinates>,
//         std::unordered_set<QubitCoordinates>,
//         std::unordered_map<QubitCoordinates, std::vector<std::pair<QubitCoordinates, int>>>,
//         std::unordered_map<QubitCoordinates, std::vector<QubitCoordinates>>,
//         std::unordered_map<std::string, std::unordered_map<QubitCoordinates, int>>>
//     GenerateSwitchCircuit(
//         const PatchParameters& patchParameters,
//         const std::string& basis,
//         bool reversed = false);

//     ////////////////////////////////////////////////////////////
//     /// @brief Performs syndrome extraction for X and Z stabilizers.
//     ///
//     /// This function takes in the X and Z stabilizer generators, and applies
//     /// syndrome extraction for a specified number of rounds. Each stabilizer
//     /// generator consists of an ancillary qubit and a set of neighboring data qubits.
//     ///
//     /// The syndrome extraction involves measuring the ancillary qubits based
//     /// on the interaction with their neighboring data qubits, across multiple rounds.
//     ///
//     /// @param patchStabilizers the collection of stabilizers that make up the patch and which need to be measured
//     ///
//     /// @param rounds The number of rounds of syndrome extraction to perform.
//     ///
//     /// @return A CircuitLayout object representing the full syndrome extraction
//     /// circuit across all rounds.
//     ////////////////////////////////////////////////////////////
//     CircuitLayout SyndromeExtraction(
//         const std::vector<Stabilizer>& patchStabilizers,
//         int rounds);

//     ////////////////////////////////////////////////////////////
//     /// @brief Retrieves the data qubit coordinates for a logical qubit.
//     ///
//     /// This function returns the coordinates of the data qubits that belong to
//     /// the logical qubit's patch in a rotated surface code. These data qubits
//     /// are responsible for storing the logical information and are typically
//     /// arranged in a grid around the logical qubit.
//     ///
//     /// @param logicalQubit A vector of integers representing the logical qubit's coordinates.
//     ///
//     /// @return A vector of vectors, where each inner vector represents the
//     ///         (column, row) coordinates of a data qubit in the logical qubit's patch.
//     ////////////////////////////////////////////////////////////
//     std::unordered_set<QubitCoordinates> GetDataQubitCoordinates(
//         const std::vector<Stabilizer>& patchStabilizers);

//     ////////////////////////////////////////////////////////////
//     /// @brief Retrieves the ancillary qubit coordinates (X and Z) for a logical qubit.
//     ///
//     /// This function returns the coordinates of the ancillary qubits for a logical qubit's
//     /// patch in a rotated surface code. These qubits are used for measuring X-type and Z-type
//     /// stabilizers and are placed in specific positions relative to the data qubits.
//     ///
//     /// @param logicalQubit A vector of integers representing the logical qubit's coordinates.
//     ///
//     /// @return A tuple containing two vectors of vectors:
//     ///         - The first vector contains the (column, row) coordinates of the X-type ancillary qubits.
//     ///         - The second vector contains the (column, row) coordinates of the Z-type ancillary qubits.
//     ////////////////////////////////////////////////////////////
//     std::tuple<std::unordered_set<QubitCoordinates>, std::unordered_set<QubitCoordinates>> GetAncillaryQubitCoordinates(
//         const std::vector<Stabilizer>& patchStabilizers);

//     ////////////////////////////////////////////////////////////
//     /// @brief Encodes a logical identity operation.
//     ///
//     /// @param logicalQubit The logical qubit that is idle.
//     /// @param logicalCycleIndex The cycle index at which the operation starts.
//     /// @param noise The noise model to apply.
//     /// @return A CircuitLayout for the encoded identity.
//     ////////////////////////////////////////////////////////////
//     CircuitLayout EncodeIdentity(
//         const QubitCoordinates& logicalQubit,
//         const int logicalCycleIndex,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////
//     /// @brief Encodes a logical reset operation.
//     ///
//     /// @param resetState The type of reset (e.g., "RX", "RZ").
//     /// @param logicalQubit The logical qubit to reset.
//     /// @param logicalCycleIndex The cycle index at which the operation starts.
//     /// @param noise The noise model to apply.
//     /// @return A CircuitLayout for the encoded reset.
//     ////////////////////////////////////////////////////////////
//     CircuitLayout EncodeReset(
//         const std::string& resetState,
//         const QubitCoordinates& logicalQubit,
//         const int logicalCycleIndex,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////
//     /// @brief Encodes a logical measurement operation.
//     ///
//     /// @param measurementBasis The measurement basis (e.g., "MZ", "MX").
//     /// @param logicalQubit The logical qubit to measure.
//     /// @param logicalCycleIndex The cycle index at which the operation starts.
//     /// @param noise The noise model to apply.
//     /// @return A CircuitLayout for the encoded measurement.
//     ////////////////////////////////////////////////////////////
//     CircuitLayout EncodeMeasurement(
//         const std::string& measurementBasis,
//         const QubitCoordinates& logicalQubit,
//         const int logicalCycleIndex,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////
//     /// @brief Encodes a logical Hadamard operation.
//     ///
//     /// @param logicalQubit The logical qubit to apply Hadamard to.
//     /// @param logicalCycleIndex The cycle index at which the operation starts.
//     /// @param noise The noise model to apply.
//     /// @return A CircuitLayout for the encoded Hadamard.
//     ////////////////////////////////////////////////////////////
//     CircuitLayout EncodeHadamard(
//         const QubitCoordinates& logicalQubit,
//         const int logicalCycleIndex,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////
//     /// @brief Encodes a logical Phase (S) operation.
//     ///
//     /// @param logicalQubit The logical qubit to apply the Phase gate to.
//     /// @param logicalCycleIndex The cycle index at which the operation starts.
//     /// @param noise The noise model to apply.
//     /// @return A CircuitLayout for the encoded Phase.
//     ////////////////////////////////////////////////////////////
//     CircuitLayout EncodePhase(
//         const QubitCoordinates& logicalQubit,
//         const int logicalCycleIndex,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////
//     /// @brief Encodes a logical CNOT operation between two logical qubits.
//     ///
//     /// @param twoLogicalQubits A list of two logical qubits: control and target.
//     /// @param logicalCycleIndex The cycle index at which the operation starts.
//     /// @param noise The noise model to apply.
//     /// @return A CircuitLayout for the encoded CNOT.
//     ////////////////////////////////////////////////////////////
//     CircuitLayout EncodeCNOT(
//         const std::vector<QubitCoordinates>& twoLogicalQubits,
//         const int logicalCycleIndex,
//         const Noise& noise);

//     ////////////////////////////////////////////////////////////
//     /// @brief Implementation of GetCorrectionCapacity for RotatedSurfaceCode.
//     ///
//     /// This function provides correction capacity details for the rotated surface code.
//     ///
//     /// @return A map containing the correction capacities for X, and Z errors.
//     ////////////////////////////////////////////////////////////
//     std::unordered_map<std::string, int> GetCorrectionCapacities() const override;

//     ////////////////////////////////////////////////////////////
//     /// @brief Decodes observations for the rotated surface code.
//     ///
//     /// This function interprets measurement outcomes to decode
//     /// logical observables based on the rotated surface code
//     /// structure. Given the unique handling of syndrome
//     /// extraction in surface codes, this function converts
//     /// measured syndromes into logical qubit states, taking
//     /// into account any syndrome changes due to noise or errors.
//     ///
//     /// @param measurementRegister A map where each cycle index
//     ///                            contains a map from qubit
//     ///                            vectors to their measurement
//     ///                            outcomes (-1 or +1).
//     /// @param decoding The `Decoding` object for managing
//     ///                 logical decoding processes.
//     /// @return A map where each key is a decoder name (string)
//     ///         and each value is the decoded observation string
//     ///         (e.g., "0", "1", "00", "11", etc.), representing
//     ///         logical qubit states.
//     ////////////////////////////////////////////////////////////
//     std::unordered_map<std::string, std::string> DecodeObservations(
//         const std::unordered_map<QubitCoordinates, std::unordered_map<int, int>>& measurementRegister,
//         const Decoding& decoding) const override;

//     ////////////////////////////////////////////////////////////
//     /// @brief Identifies defects in the measurement register by detecting outcome changes across cycles.
//     ///
//     /// This function inspects the measurement outcomes for each qubit in the `measurementRegister`, tracking
//     /// changes in measurement results across consecutive cycles to identify defects. A defect is marked for
//     /// a qubit if its measurement outcome differs between two consecutive cycles.
//     ///
//     /// @param measurementRegister An unordered map where:
//     ///        - The key is a vector representing the coordinates of a qubit.
//     ///        - The value is a map of cycle indices (int) to measurement outcomes (int).
//     ///
//     /// @return std::vector<std::vector<int>> A list of qubit coordinates with detected defects.
//     ////////////////////////////////////////////////////////////
//     std::unordered_map<int, std::vector<QubitCoordinates>> DetectDefects(
//         const std::unordered_map<QubitCoordinates, std::unordered_map<int, int>>& measurementRegister) const;

//     //////////////////////////////////////////////////////////////////////////////////////////////////
//     /// @brief Calculates the effects of faults on the circuit.
//     ///
//     /// This function analyzes the quantum circuit associated with the rotated surface code and
//     /// determines how faults propagate through it. It traverses the circuit operations, identifies
//     /// possible fault locations, and computes their impact on stabilizers and logical operators.
//     /// The resulting fault data is used to build the decoding graph for error correction.
//     ///
//     /// This method should be called after the circuit has been fully constructed and before
//     /// decoding begins, as it populates internal structures required for syndrome decoding.
//     //////////////////////////////////////////////////////////////////////////////////////////////////
//     void CalcluateCircuitFaultEffects();

//     ////////////////////////////////////////////////////////////
//     /// @brief Creates a clone of the RotatedSurfaceCode object.
//     ///
//     /// This function creates a copy of the current RotatedSurfaceCode object and returns
//     /// it as a unique pointer to an EncodingBase object.
//     ///
//     /// @return A unique pointer to a copy of the RotatedSurfaceCode object.
//     ////////////////////////////////////////////////////////////
//     std::unique_ptr<EncodingBase> Clone() const override {
//       return std::make_unique<RotatedSurfaceCode>(*this);
//     }

//   private:
//     std::unordered_map<int, PatchParameters> patchInformation;

//     std::unordered_map<int, std::vector<int>> logicalGridMapping;
//     std::unordered_map<int, std::vector<int>> encodedCoordianteMapping;

//     std::unordered_map<QubitCoordinates, std::vector<int>> encodedMeasurmentLocations;
//     std::unordered_map<int, std::unordered_map<std::vector<int>, std::vector<std::unordered_map<std::pair<std::vector<int>, int>, int>>>> detectorInformation;
//     std::unordered_map<int, std::unordered_map<std::vector<int>, std::vector<std::vector<int>>>> nextDetectorMultiplier;

//     std::unordered_map<int, std::unordered_map<std::string, std::unordered_map<std::vector<int>, std::vector<int>>>> logicalMeasurementMultipliers;
//     std::unordered_map<int, std::unordered_map<int, std::unordered_map<std::vector<int>, std::vector<int>>>> logicalMeasurementConstructions;

//     std::unordered_map<std::pair<CircuitLocation, std::string>, std::vector<std::tuple<std::tuple<std::vector<int>, std::vector<int>>, double>>> circuitFaultEffects;
// };

// ////////////////////////////////////////////////////////////
// /// @brief Parses the encoding arguments for a rotated surface code.
// ///
// /// This function parses a string of the format "X:13|Z:13" into a map,
// /// where the Pauli operators (X, Z) are the keys and their respective
// /// distances are the values. This is used to configure the code distances
// /// for different axes in a rotated surface code.
// ///
// /// @param encodingArgs The string containing the encoding configuration in the format "X:distance|Z:distance".
// /// @return A map where the key is the Pauli operator (X, Y, Z) and the value is the corresponding distance.
// /// @throws std::invalid_argument If the encodingArgs format is invalid.
// ////////////////////////////////////////////////////////////
// std::unordered_map<std::string, int> parseRotatedSurfaceCodeArgs(const std::string& encodingArgs);

// std::pair<int, int> FlipVertical(int x, int y, int N);

// std::pair<int, int> FlipHorizontal(int x, int y, int N);

// std::pair<int, int> Rotate90(int x, int y, int N);

// std::pair<int, int> RotateMinus90(int x, int y, int N);

// std::pair<int, int> FlipAntiDiagonal(int x, int y, int N);

// #endif  // ROTATED_SURFACE_CODE_HPP
