////////////////////////////////////////////////////////////
/// @file RotatedSurfaceCode.hpp
/// @brief Rotated surface-code geometry, circuit construction, and decoder hooks.
///
/// Declares patch geometry, idle-memory syndrome schedules, nearest-neighbor
/// Clifford surgery and signed measurement flows. Decoder hooks bind the compiled
/// detector/readout model to execution, fault calibration and replay. Conceptual
/// boundary descriptions are generated separately for visualization.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ROTATED_SURFACE_CODE_HPP
#define ROTATED_SURFACE_CODE_HPP

#include <cstddef>
#include <array>
#include <Simulation/Numerics/FidelityFitting.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ErrorCorrectionCodeBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Signed measurement product relating the input and output of a surgery primitive.
///
/// For a verified Pauli flow, input = sign * output * product(measurements).
/// Cycle indices are relative to the start of the physical primitive.
/// These records describe ordinary random outcomes; they do not postselect them.
////////////////////////////////////////////////////////////
struct RotatedMeasurementParity {
    ////////////////////////////////////////////////////////////
    /// @brief True when the measurement product has a fixed minus sign.
    ////////////////////////////////////////////////////////////
    bool negative = false;

    ////////////////////////////////////////////////////////////
    /// @brief Physical measurement locations as (local cycle, coordinate) pairs.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::uint64_t, QubitCoordinates>> measurements;
};

////////////////////////////////////////////////////////////
/// @brief One exact Clifford relation used while compiling surgery detectors.
///
/// Input and output operators have positive signs; the parity owns any constant
/// minus sign. A basis of these relations retains surviving products of checks
/// at merges and moving boundaries as well as individually surviving checks.
////////////////////////////////////////////////////////////
struct RotatedSurgeryFlow {
    ////////////////////////////////////////////////////////////
    /// @brief Input Pauli support; identity denotes a preparation relation.
    ////////////////////////////////////////////////////////////
    PauliOperator input{false, {}};

    ////////////////////////////////////////////////////////////
    /// @brief Output Pauli support; identity denotes a measurement relation.
    ////////////////////////////////////////////////////////////
    PauliOperator output{false, {}};

    ////////////////////////////////////////////////////////////
    /// @brief Signed measurement product connecting the input and output.
    ////////////////////////////////////////////////////////////
    RotatedMeasurementParity parity;
};

////////////////////////////////////////////////////////////
/// @brief Signed local detector relations and the checks left open at a surgery output.
///
/// Detector products are deterministic under the stated ideal input checks.
/// Output-check products must be compared with a later round or terminal readout;
/// their measured signs are not silently replaced by plus one.
////////////////////////////////////////////////////////////
struct RotatedSurgeryDetectorModel {
    ////////////////////////////////////////////////////////////
    /// @brief Independent measurement-only checks, indexed in physical execution order.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedMeasurementParity> detectors;

    ////////////////////////////////////////////////////////////
    /// @brief Surviving output Paulis and their signed measurement references.
    ////////////////////////////////////////////////////////////
    std::map<PauliOperator, RotatedMeasurementParity> outputChecks;
};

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
/// @brief One physical deformation stage and its surviving patch checks.
///
/// The circuit includes initialization, motion, readout or syndrome extraction.
/// Output checks describe the code space after the stage, including untouched
/// checks carried through ancilla preparation; they are not assumptions that
/// random measurement outcomes equal plus one. The
/// compiler uses this same geometry for detector construction and visualization.
////////////////////////////////////////////////////////////
struct RotatedSurgeryStage {
    ////////////////////////////////////////////////////////////
    /// @brief Owning logical cycle for noise localization; zero for standalone primitives.
    ////////////////////////////////////////////////////////////
    std::size_t logicalCycle = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Deformation label for diagnostics and the conceptual schedule.
    ////////////////////////////////////////////////////////////
    std::string label;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered nearest-neighbor physical layers, with no rendering work.
    ////////////////////////////////////////////////////////////
    CircuitLayout circuit;

    ////////////////////////////////////////////////////////////
    /// @brief Extra cycles of the serial idle-check baseline eliminated by concurrent scheduling.
    ///
    /// Each disjoint idle patch would otherwise receive its same six-layer check
    /// round after the active primitive. Overlap preserves both gate order and
    /// every primitive hold; zero denotes a stage without this optimization.
    ////////////////////////////////////////////////////////////
    std::size_t serialIdleCycles = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Data sites retained at the output of this stage.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> data;

    ////////////////////////////////////////////////////////////
    /// @brief Output stabilizer supports and their final-round measurement sites.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedStabilizerSpec> checks;

    ////////////////////////////////////////////////////////////
    /// @brief Primitive-owned domain walls and twist motion during this stage.
    ///
    /// Spatial coordinates use the physical doubled grid; time is local to this
    /// stage. These annotations accompany verified boundary transitions. Ordinary
    /// CSS side boundaries are obtained from the surviving checks during visualization.
    /// No images, meshes or output files are constructed during simulation.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitSpacetimeDefect> transitions;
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
    /// @brief Adds preparation, body and observation surfaces for one concrete experiment.
    ///
    /// Uses resolved logical states and observables, including analytical ideal
    /// readout. Geometry is visualization-only and never alters physical schedules.
    ///
    /// @param description Existing circuit description, including recorded ideal layouts.
    /// @param initialization Concrete logical Pauli eigenstates and signs.
    /// @param observable Pauli product; empty support denotes the fidelity observable.
    ////////////////////////////////////////////////////////////
    void DescribeExperimentSpacetime(CircuitDiagramDescription& description,
        const PauliEigenstate& initialization, const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Uses execution-matched readout calibration for compiled surgery circuits.
    ///
    /// Preserves the existing idle-memory calibration path. Surgery preparation,
    /// random parity outcomes and logical output axes require the same prepared
    /// register and readout boundary as normal execution.
    ///
    /// @return True for a compiled Clifford body or noisy Y boundary; false for legacy idle memory.
    ////////////////////////////////////////////////////////////
    bool UsesReadoutParityFaultModel() const override;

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
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>> DecodeLogicalRegisters(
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
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Combined fault outcomes for the configured decoder contexts.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::adaptive) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Native decoder hook; currently returns no corrections.
    ///
    /// @param defects Fired detector identities; do not affect the current result.
    /// @param state Unused simulator state.
    /// @return Empty logical-flip map.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> Decode(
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
    /// @brief Constructs the nearest-neighbor round opening an in-place Y boundary.
    ///
    /// Implements the transition schedule of Gidney, arXiv:2302.07395. Coordinates
    /// are doubled and shifted: data sites are (2*x+1,2*y+1), and check sites are
    /// even/even. Each interaction joins diagonally adjacent sites on this rotated
    /// square grid. The input has X checks on its top/bottom edges; the output
    /// changes its top/right boundary and measures the top-left data qubit in Y.
    /// This round alone is neither a complete distance-protected Y measurement
    /// nor an S gate: callers must retain signed measurement flows and append the
    /// required boundary rounds and final readout before using its parity.
    ///
    /// @param codeDistance Odd patch distance, at least three.
    /// @return Eight physical layers using existing reset, Clifford and measurement gates.
    /// @throws std::invalid_argument If the distance is even or less than three.
    /// @throws std::overflow_error If coordinates cannot represent the patch.
    ////////////////////////////////////////////////////////////
    static CircuitLayout BuildYBoundaryTransition(std::size_t codeDistance);

    ////////////////////////////////////////////////////////////
    /// @brief Completes the local Y-boundary transition with protected boundary rounds and readout.
    ///
    /// Uses Gidney's in-place Y measurement (arXiv:2302.07395): the transition,
    /// floor(d/2) boundary rounds and a final round with mixed X/Z data readout.
    /// Input coordinates/orientation match BuildYBoundaryTransition. All random
    /// measurement records must enter the signed parity and detector construction.
    /// This consumes the logical patch; it is not itself a logical S gate.
    ///
    /// @param codeDistance Odd patch distance, at least three.
    /// @return Physical stages, with no surviving data/checks after final readout.
    /// @throws std::invalid_argument If the distance is even or less than three.
    /// @throws std::overflow_error If coordinates cannot represent the patch.
    ////////////////////////////////////////////////////////////
    static std::vector<RotatedSurgeryStage> BuildYReadoutSurgery(std::size_t codeDistance);

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the Y basis in place by time reversing the protected Y readout.
    ///
    /// Exchanges resets and measurements and inverts each Clifford layer. The
    /// final patch has the input geometry of BuildYReadoutSurgery. Its logical-Y
    /// sign records measurement parity without postselection;
    /// callers must propagate that parity as a logical Pauli-frame correction.
    /// No X-prepared resource, logical S gate, or patch extension is required.
    /// Stages contain physical gate layers; their count is not a count of
    /// equal-duration syndrome rounds. Ideal memory initialization uses EncodeState
    /// without this noisy-boundary construction.
    ///
    /// @param codeDistance Odd patch distance, at least three.
    /// @return floor(d/2)+2 nearest-neighbor preparation stages.
    /// @throws std::invalid_argument If the distance is even or less than three.
    /// @throws std::overflow_error If coordinates cannot represent the patch.
    ////////////////////////////////////////////////////////////
    static std::vector<RotatedSurgeryStage> BuildYPreparationSurgery(std::size_t codeDistance);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the local Hadamard deformation with explicit physical return swaps.
    ///
    /// Follows the extension, boundary change, contraction and return construction
    /// of Geher et al. (arXiv:2312.11605), retaining distance rounds at each extended
    /// boundary. Input/output data occupy odd x in [1,2d-1] and odd y in [2d+1,4d-1]
    /// on the doubled square grid. X runs along a row, Z along a column. The output
    /// has the original geometry and the logical axes are exchanged, up to signed
    /// measurement byproducts. Return motion uses three CNOT layers per swap,
    /// not an uncounted permutation. Callers must assemble local detector parities
    /// and propagate logical byproducts; the returned stages do not postselect.
    ///
    /// @param codeDistance Odd patch distance, at least three.
    /// @return Ordered physical stages with their surviving data and output checks.
    /// @throws std::invalid_argument If the distance is even or less than three.
    /// @throws std::overflow_error If coordinates cannot represent the construction.
    ////////////////////////////////////////////////////////////
    static std::vector<RotatedSurgeryStage> BuildHadamardSurgery(std::size_t codeDistance);

    ////////////////////////////////////////////////////////////
    /// @brief Builds nearest-neighbor CNOT surgery using an L-shaped three-patch layout.
    ///
    /// The control occupies [1,2d-1] squared, an X-prepared ancilla sits 2d+2
    /// columns to its right, and the target sits 2d+2 rows above the ancilla.
    /// Horizontal ZZ and vertical XX merges retain d syndrome rounds, followed
    /// by splits and ancilla Z readout. Random parity outcomes must be retained
    /// as logical Pauli byproducts without postselection. Output data/check metadata
    /// excludes the measured ancilla. No direct nonlocal transversal gate is used.
    ///
    /// @param codeDistance Odd patch distance, at least three.
    /// @return Ordered physical preparation, merge, split and readout stages.
    /// @throws std::invalid_argument If the distance is even or less than three.
    /// @throws std::overflow_error If coordinates cannot represent the construction.
    ////////////////////////////////////////////////////////////
    static std::vector<RotatedSurgeryStage> BuildCnotSurgery(std::size_t codeDistance);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a local logical S by extending, splitting and measuring a Y branch.
    ///
    /// Data occupy [1,2d-1] squared. A temporary extension along positive x is
    /// split off and consumed by protected in-place Y readout; no independent
    /// Y resource, full logical CNOT or resource reinitialization is required.
    /// The surviving data retain concurrent syndrome extraction during readout.
    /// Signed measurement byproducts must be propagated by the caller. Neither
    /// split parities nor Y-readout outcomes are postselected.
    ///
    /// @param codeDistance Odd patch distance, at least three.
    /// @return Physical S stages, ending with only the original data patch and checks.
    /// @throws std::invalid_argument If the distance is even or less than three.
    /// @throws std::overflow_error If coordinates cannot represent the construction.
    ////////////////////////////////////////////////////////////
    static std::vector<RotatedSurgeryStage> BuildPhaseSurgery(std::size_t codeDistance);

    ////////////////////////////////////////////////////////////
    /// @brief Compiles local signed detector products across a physical surgery schedule.
    ///
    /// Retains surviving products at changing boundaries and shortens the parity
    /// basis before publication. All indices refer to concatenated physical layers.
    /// Initial checks describe ideal code preparation without constraining
    /// noisy outcomes. Pass no initial checks for noisy preparation.
    /// Each stage's exact basis and endpoint factorization serve all output queries;
    /// this compile-local reuse preserves the signed measurement references.
    ///
    /// @param stages Physical stages and their output check supports.
    /// @param initialChecks Signed commuting input stabilizers with expectation plus one.
    /// @return Closed detector parities and open output-check references.
    /// @throws std::invalid_argument If a stated output check has no physical flow.
    ////////////////////////////////////////////////////////////
    static RotatedSurgeryDetectorModel BuildSurgeryDetectorModel(
        const std::vector<RotatedSurgeryStage>& stages,
        const std::vector<PauliOperator>& initialChecks);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a primitive's exact signed Pauli flow into physical measurement records.
    ///
    /// Uses Clifford stabilizer elimination at compilation time without sampled
    /// outcomes or postselection. The returned parity is deterministic but is not
    /// promised to have minimum weight; callers choose local input/output checks
    /// and must separately verify detector geometry and circuit fault distance.
    /// Supports the physical reset, measurement, H, S/St, SqrtX/SqrtXt, Pauli,
    /// CNOT/CX, CY, CZ, XCY and SWAP primitives used by surgery schedules.
    ///
    /// @param circuit Physical layers; operations within a layer must have disjoint targets.
    /// @param input Signed input Pauli product; identity requests a preparation flow.
    /// @param output Signed output Pauli product; identity requests a measurement flow.
    /// @return Signed product of measurement records implementing the requested flow.
    /// @throws std::invalid_argument If the circuit is unsupported or the flow does not exist.
    ////////////////////////////////////////////////////////////
    static RotatedMeasurementParity GetSurgeryMeasurementParity(
        const CircuitLayout& circuit,
        const PauliOperator& input,
        const PauliOperator& output);


    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of this encoding.
    ///
    /// @return A unique pointer to a copied RotatedSurfaceCode.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Enables exact single-pass calibration for memory and Clifford surgery.
    /// @return True for the rotated-code detector/readout model.
    ////////////////////////////////////////////////////////////
    bool UsesSymbolicFaultCalibration() const override { return true; }

    ////////////////////////////////////////////////////////////
    /// @brief Reads existing detector and logical parities as shared affine expressions.
    /// @copydetails ErrorCorrectionCodeBase::ExtractSymbolicFaultParities
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<FaultOutcome, AffineBit>> ExtractSymbolicFaultParities(
        const Simulator& state, const PauliEigenstate& initialization, const FaultOutcome& reference) const override;
    ////////////////////////////////////////////////////////////
    /// @brief Compiles nontrivial Clifford bodies before allocating their ideal input states.
    ///
    /// Idle memory keeps its original geometry and ideal preparation/readout.
    /// Surgery reserves all physical sites before simulator construction; rendering
    /// is deferred to the normal visualization pipeline.
    ///
    /// @param noise Configured localization used by encoding initialization.
    ////////////////////////////////////////////////////////////
    void Setup(Noise& noise) override;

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
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override;

  public:
    ////////////////////////////////////////////////////////////
    /// @brief Compiles Clifford operations onto reusable nearest-neighbor patch cells.
    ///
    /// Logical data occupy consecutive diagonal cells. Workspace is prepared
    /// and consumed inside each primitive, never maintained as an idle patch.
    /// Nonadjacent CNOTs use physical surgery SWAPs and restore their placement
    /// afterwards. Unaffected patches receive
    /// concurrent syndrome rounds. This conservative schedule preserves primitive
    /// holds; it does not claim globally minimum space-time volume.
    ///
    /// @param codeDistance Odd patch distance, at least three.
    /// @param circuit Unitary logical Clifford layers in execution order.
    /// @param qubits Stable logical register order, including idle qubits.
    /// @return Physical stages with complete surviving checks on the shared grid.
    /// @throws std::invalid_argument If a logical operation or register is invalid.
    /// @throws std::overflow_error If physical coordinates exceed their representation.
    ////////////////////////////////////////////////////////////
    static std::vector<RotatedSurgeryStage> BuildCliffordSurgery(
        std::size_t codeDistance,
        const CircuitLayout& circuit,
        const std::vector<QubitCoordinates>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Describes the finalized physical schedule as boundary sheets and twist worldlines.
    ///
    /// Called only when a visualization description is requested. X/Z denote
    /// missing detection-event parity independently of the adjacent check's Pauli letter.
    /// Preparation/readout faces follow actual reset/measurement bases; primitive
    /// domain walls follow the corresponding boundary-type exchange; prefix H
    /// sheets meet the stage interface without a half-cycle gap.
    /// External ideal boundaries remain open here; DescribeExperimentSpacetime
    /// derives their caps from the resolved initialization and observation; titles have no effect.
    /// Destructive branches persist through their readout layer. Resets and
    /// vacated sites of physical SWAP motion do not create logical temporal caps.
    /// A rectangular patch's omitted corner sites are suppressed in the conceptual
    /// outline. Rigid transfers connect old and new footprints with sloped sheets
    /// over their physical transfer prefix; stationary syndrome holds stay vertical.
    ///
    /// @param stages Finalized compiled stages in execution order.
    /// @param inputPatches Physical patch geometry before the first stage.
    /// @return Owned geometry in physical layout units and physical circuit cycles.
    ////////////////////////////////////////////////////////////
    static std::vector<CircuitSpacetimeDefect> DescribeSurgerySpacetime(
        const std::vector<RotatedSurgeryStage>& stages,
        const std::vector<RotatedSurgeryStage>& inputPatches);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Finalized physical stages for a Clifford body or noisy Y boundary; empty for legacy idle memory.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedSurgeryStage> surgeryStages;

    ////////////////////////////////////////////////////////////
    /// @brief Regular data and reusable routing patches at the compiler's input boundary.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedSurgeryStage> surgeryInputPatches;

    ////////////////////////////////////////////////////////////
    /// @brief Deterministic detector products and open terminal checks from the compiled body.
    ////////////////////////////////////////////////////////////
    RotatedSurgeryDetectorModel surgeryDetectorModel;

    ////////////////////////////////////////////////////////////
    /// @brief Earliest compiled measurement used to bind local cycles to the execution register.
    ///
    /// Ideal preparation may prepend measurements. Replay skips those records on
    /// this coordinate before locating the body; all parity terms then use the
    /// same physical-cycle offset. Empty only for a measurement-free schedule.
    ////////////////////////////////////////////////////////////
    std::optional<std::pair<std::uint64_t, QubitCoordinates>> surgeryMeasurementAnchor;

    ////////////////////////////////////////////////////////////
    /// @brief Body-generated measurement signs for canonical logical output X/Y/Z operators.
    ////////////////////////////////////////////////////////////
    std::map<PauliOperator, RotatedMeasurementParity> surgeryByproducts;

    ////////////////////////////////////////////////////////////
    /// @brief Destructive logical readout products, before applying body byproducts.
    ////////////////////////////////////////////////////////////
    std::map<QubitCoordinates, RotatedMeasurementParity> surgeryReadoutParities;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal logical input generators propagated through the requested Clifford body.
    ////////////////////////////////////////////////////////////
    std::map<std::pair<QubitCoordinates, char>, PauliOperator> surgeryFidelityImages;

    ////////////////////////////////////////////////////////////
    /// @brief Binds a signed physical measurement product to a concrete simulator execution.
    ///
    /// Binding skips the selected ideal preparation's measurements and uses each
    /// site's ordinal, so differing preparation lengths do not shift detector
    /// references. Missing required records raise errors; plus outcomes cannot be assumed.
    ///
    /// @param state Simulator containing body measurements.
    /// @param parity Compiled signed measurement expression.
    /// @param initialization Preparation key for the execution or calibration reference.
    /// @param expression Optional symbolic parity using the same resolved measurement occurrences.
    /// @return Product of the recorded signs and the expression's constant sign.
    /// @throws std::runtime_error If a required measurement is absent.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadSurgeryParity(
        const Simulator& state,
        const RotatedMeasurementParity& parity,
        const PauliEigenstate& initialization,
        AffineBit* expression = nullptr) const;

    ////////////////////////////////////////////////////////////
    /// @brief Gets a complete signed Pauli-flow basis for a physical surgery stage.
    ///
    /// Converts existing physical gate labels once and eliminates Clifford flows
    /// exactly. Explicit untouched sites retain their identity flow, allowing
    /// checks on idle neighboring patches to pass through resource preparation.
    ///
    /// @param circuit Ordered physical layers with disjoint targets in each layer.
    /// @param untouched Additional coordinates needed by input/output constraints.
    /// @return Independent input/output relations with local measurement locations.
    /// @throws std::invalid_argument If a physical instruction or layer is invalid.
    ////////////////////////////////////////////////////////////
    static std::vector<RotatedSurgeryFlow> GetSurgeryFlowBasis(
        const CircuitLayout& circuit,
        const std::vector<QubitCoordinates>& untouched);

    ////////////////////////////////////////////////////////////
    /// @brief Gets signed measurement parities by factoring a shared flow basis once.
    ///
    /// Factors the endpoint Pauli relations once for all supplied queries,
    /// sharing the exact solver across logical observables or stage output checks.
    /// A query never changes the factorization used by subsequent queries. Reuse
    /// is local to compilation; no persistent cache or runtime state is introduced.
    /// The basis must include identity flows for any untouched input/output sites.
    ///
    /// @param basis Complete signed input/output relations for the physical schedule.
    /// @param queries Ordered pairs of signed input and output Pauli products.
    /// @return Matching ordered parities; a missing optional denotes a nonexistent flow.
    /// @throws std::invalid_argument If a requested Pauli axis is invalid.
    ////////////////////////////////////////////////////////////
    static std::vector<std::optional<RotatedMeasurementParity>> GetSurgeryParitiesFromBasis(
        const std::vector<RotatedSurgeryFlow>& basis,
        const std::vector<std::pair<PauliOperator, PauliOperator>>& queries);

    ////////////////////////////////////////////////////////////
    /// @brief Builds one CSS boundary patch and its six-layer syndrome round.
    ///
    /// Bounds give inclusive odd data coordinates; boundary letters name the
    /// checks retained on left, right, bottom and top edges. Absorbing-boundary
    /// colors use a separate convention. For Y-boundary terminal patches, sites
    /// touching fewer than two checks are removed. Used only by physical surgery construction.
    ///
    /// @param bounds Inclusive data bounds {minimum x, maximum x, minimum y, maximum y}.
    /// @param boundaries Check letters on {left, right, bottom, top} edges.
    /// @param xParity Even checkerboard residue of x+y for X ancillas, zero or two.
    /// @return Data, checks and one reset/couple/measure round on the doubled grid.
    ////////////////////////////////////////////////////////////
    static RotatedSurgeryStage BuildSurgeryBoundaryPatch(
        const std::array<int, 4>& bounds,
        const std::array<char, 4>& boundaries,
        int xParity);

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
    /// @return Canonical Z support for Z, or canonical X support otherwise.
    /// Y construction uses both supports through BuildLogicalPauliOperator.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetLogicalRepresentative(std::size_t logicalBlockId, char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the canonical physical logical Pauli operator at the patch boundary.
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
    /// @brief Builds a legacy idle-memory operation or its X/Z preparation/readout.
    ///
    /// Nontrivial Clifford bodies and noisy Y boundaries are handled by the
    /// surgery compiler before this path. Unsupported body operations throw;
    /// there is no transversal or diagnostic-only routing fallback here.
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
    /// @param initialization Preparation key needed to bind surgery byproducts; absent for idle-memory helpers.
    /// @param expression Optional symbolic sign, retaining readout and byproduct correlations.
    /// @return Recorded sign, or a deterministic signed Pauli expectation.
    /// @throws std::runtime_error If measurements are absent, or incomplete support has no deterministic fallback.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadLogicalSign(
        const Simulator& state,
        const QubitCoordinates& logicalQubit,
        char axis,
        const PauliOperator* readout = nullptr,
        const PauliEigenstate* initialization = nullptr,
        AffineBit* expression = nullptr) const;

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
        std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>>& registers,
        const std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>>& decodedFlipsByDecoder,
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
    /// @brief Physical fidelity representatives at readout, keyed by logical preparation.
    ///
    /// Idle memory uses its original preparation axes. Surgery uses their signed
    /// images under the requested Clifford body; measurement byproducts are applied
    /// separately when reading these operators.
    ////////////////////////////////////////////////////////////
    std::unordered_map<PauliEigenstate, std::unordered_map<QubitCoordinates, PauliOperator, ProjectHash<QubitCoordinates>>, ProjectHash<PauliEigenstate>> fidelityReadoutPaulis;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Noise model active during Run for lazy context decoders.
    ////////////////////////////////////////////////////////////
    const Noise* activeDecodeNoise = nullptr;

  private:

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
    const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>& measurementRound,
    const std::vector<QubitCoordinates>& support);

////////////////////////////////////////////////////////////
/// @brief Checks whether one measurement round contains all support qubits.
///
/// @param measurementRound Measurement values from one simulator round.
/// @param support Qubits expected in the round.
/// @return Whether every support qubit is present.
////////////////////////////////////////////////////////////
bool RotatedRoundContainsSupport(
    const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>& measurementRound,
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
