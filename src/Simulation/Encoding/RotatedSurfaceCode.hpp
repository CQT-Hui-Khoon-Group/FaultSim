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

#include <Simulation/Numerics/FidelityFitting.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ErrorCorrectionCodeBase.hpp"

////////////////////////////////////////////////////////////
/// @struct RotatedMeasurementParity
/// @brief Signed measurement product relating the input and output of a surgery primitive.
///
/// For a verified Pauli flow, input = sign * output * product(measurements).
/// Cycle indices count layers from the start of the circuit the parity was solved for; compiled detector,
/// byproduct and readout parities count from the start of the full surgery schedule.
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
/// @struct RotatedSurgeryFlow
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
/// @struct RotatedSurgeryDetectorModel
/// @brief Signed local detector relations and the checks left open at a surgery output.
///
/// Detector products are deterministic under the stated ideal input checks.
/// Output-check products must be compared with a later round or terminal readout;
/// their measured signs are not silently replaced by plus one.
////////////////////////////////////////////////////////////
struct RotatedSurgeryDetectorModel {
    ////////////////////////////////////////////////////////////
    /// @brief Independent measurement-only checks, grouped by stage in execution order, shortest product first
    /// within a stage.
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
    /// @brief Controlled-NOT (CNOT) layer index (0–3) assigned to each entry of support.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> scheduleOrder;

    ////////////////////////////////////////////////////////////
    /// @brief Expected sign for a clean detector round.
    ////////////////////////////////////////////////////////////
    std::int8_t expectedSign = 1;
};

////////////////////////////////////////////////////////////
/// @struct RotatedSurgeryStage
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
    /// Calderbank-Shor-Steane (CSS) side boundaries are obtained from the surviving checks during visualization.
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
    /// @brief Data qubits: row-major for idle memory, sorted by (x, y) coordinate on the surgery grid.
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
/// Connects one stabilizer measurement to the detector identity emitted for decoding. Its measurement-register cycles
/// depend on the simulator state being read and are matched separately (RotatedRecordCycles).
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
/// @struct RotatedRecordCycles
/// @brief Measurement-register cycles of one syndrome record in one simulator state.
///
/// Each detector read matches its own table, so reads of different states never see each other's cycles.
////////////////////////////////////////////////////////////
struct RotatedRecordCycles {
    ////////////////////////////////////////////////////////////
    /// @brief Cycle holding this record's measurement; absent when the state has no matching measurement.
    ////////////////////////////////////////////////////////////
    std::optional<std::uint64_t> measurement;

    ////////////////////////////////////////////////////////////
    /// @brief Cycle of the same ancilla's preceding measurement, used as a first-round reference.
    ////////////////////////////////////////////////////////////
    std::optional<std::uint64_t> previous;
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
    std::uint64_t first = FNV1A_64_OFFSET_BASIS;

    ////////////////////////////////////////////////////////////
    /// @brief Second mixed fingerprint lane.
    ////////////////////////////////////////////////////////////
    std::uint64_t second = FNV1A_64_PRIME;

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
/// syndrome rounds, compiles logical Clifford bodies into nearest-neighbor lattice-surgery stages,
/// and exposes minimum-weight perfect matching (MWPM) decoding hooks through ErrorCorrectionCodeBase; MWPM is
/// the only supported decoder.
///
/// Configured as `RotatedSurfaceCode(d)` with odd d at least three. On a square grid, H uses patch deformation
/// (BuildHadamardSurgery()), CNOT an ancilla patch (BuildCnotSurgery()) and S extension, splitting and protected
/// in-place Y readout (BuildPhaseSurgery()); other Cliffords are built from these. Logical qubits occupy consecutive
/// diagonal cells, and longer-range interactions use surgery SWAPs and then restore the placement
/// (BuildCliffordSurgery()). Signed measurement products set detector events and Pauli-frame corrections in
/// simulation, calibration and replay.
////////////////////////////////////////////////////////////
class RotatedSurfaceCode : public ErrorCorrectionCodeBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Gets the encoding's configured-estimator fidelity model and paired uncertainty.
    ///
    /// Uses the bounded stretched model with large-fault fidelity 1/2 (GetBoundedStretchedFidelityPredictor()).
    ///
    /// @param args Normalized encoding arguments.
    /// @param request Constituent estimator observations and structural fit metadata.
    /// @return Owned predictor and cross-k paired uncertainty draws.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @brief Adds code-specific physical geometry to the diagnostic circuit description.
    ///
    /// For compiled surgery, also records resource counts in the spacetime notes: physical depth, peak occupied sites,
    /// distinct layout sites, syndrome-readout layers and occupied qubit-cycles (each stage's live sites times its
    /// full duration, idle time included). Idle patches run their check rounds alongside active surgery stages, and
    /// the notes compare this with running those idle checks serially; the schedule is not claimed optimal.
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
    void DescribeExperimentSpacetime(
        CircuitDiagramDescription& description,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Uses execution-matched readout calibration for compiled surgery circuits.
    ///
    /// Surgery preparation, random parity outcomes and logical output axes require the same prepared
    /// register and readout boundary as normal execution; idle memory uses the default calibration.
    ///
    /// @return True for a compiled Clifford body or noisy Y boundary; false for idle memory.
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
    /// @throws std::overflow_error If the doubled patch coordinates exceed the std::uint16_t range of QubitCoordinates.
    ////////////////////////////////////////////////////////////
    RotatedSurfaceCode(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for the RotatedSurfaceCode class.
    ////////////////////////////////////////////////////////////
    ~RotatedSurfaceCode() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes rotated surface-code arguments to an odd distance.
    ///
    /// Supports @c "3", empty/default, and @c "distance=3" forms.
    ///
    /// @param encodingArgs Raw argument string.
    /// @return Canonical distance string.
    /// @throws std::invalid_argument If the distance is even, less than 3, or malformed.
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
    /// @param decoding Decoder registry; only MWPM is supported.
    /// @param simulatorIdentifier Quantum simulator backend for trial evolution.
    /// @return Accepted trial data keyed by decoder then circuit configuration; the rejected map
    ///         is empty because rotated-surface-code trials are not configuration-rejected.
    ////////////////////////////////////////////////////////////
    EncodingRunResult Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier = "StabilizerState")
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares a product of logical Pauli eigenstates by ideal projection.
    ///
    /// Rebuilds patch metadata, resets data, and requests positive random branches
    /// during syndrome projection. Y states additionally use a logical measurement
    /// and correction. This conditioned preparation is separate from noisy trial evolution.
    ///
    /// @param initializationState Logical Pauli eigenstate labels.
    /// @param noise Unused; preparation uses one ideal syndrome round.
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
    std::unordered_map<std::string, QubitOutcomes> DecodeLogicalRegisters(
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
    /// Ideal state preparation and measurement (SPAM) composite memory rows may share the same noisy body while
    /// using different logical readout bases. This override trains MWPM against
    /// those readout contexts and stores them under a body-derived cache identity.
    /// For ideal memory, it builds the primary readout context and a +X/X and a +Z/Z probe context, then joins them
    /// with CombineMemoryProbeOutcomes: the primary context supplies each outcome's detector effects, and the X and
    /// Z probes supply the Z and X logical-frame components of the same physical event and detector pattern,
    /// requiring consistent probabilities and unambiguous logical correction parity.
    /// Other circuits concatenate the outcomes of every readout context, keeping the first outcome for each
    /// fingerprint (location, fault operation, and each branch's probability, detectors and logical flips).
    ///
    /// @param noise Noise model with initialized localization.
    /// @param circuitIdentifier Circuit identifier from the owning circuit.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    /// @return Combined fault outcomes for the configured decoder contexts.
    /// @throws std::runtime_error If the ideal observable circuit of the primary ideal-memory readout context is
    ///         missing.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns generated patch geometry for a logical block.
    ///
    /// @param logicalBlockId Block index.
    /// @return Rotated patch geometry.
    /// @throws std::out_of_range If @p logicalBlockId has no patch geometry.
    ////////////////////////////////////////////////////////////
    const RotatedPatchGeometry& GetPatchGeometry(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns generated stabilizer metadata for a logical block.
    ///
    /// @param logicalBlockId Block index.
    /// @return Stabilizer specifications.
    /// @throws std::out_of_range If @p logicalBlockId has no stabilizer specifications.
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
    /// measurement byproducts. Return motion uses three CNOT layers per swap. Callers must assemble local
    /// detector parities and propagate logical byproducts; the returned stages do not postselect.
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
    /// excludes the measured ancilla.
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
    /// split off and consumed by protected in-place Y readout.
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
    ///
    /// @return True for the rotated-code detector/readout model.
    ////////////////////////////////////////////////////////////
    bool UsesSymbolicFaultCalibration() const override {
      return true;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads existing detector and logical parities as shared affine expressions.
    ///
    /// Each pair labels one output bit with the detector or correction letters it toggles.
    ///
    /// @param state Final analyzed stabilizer state, including required logical projections.
    /// @param initialization Reference preparation used by ordinary extraction.
    /// @param reference Concrete output of the reference trajectory, fixing constant signs.
    /// @return Correlated detector/logical expressions; never independent marginal probabilities.
    /// @throws std::runtime_error If a syndrome measurement occurrence of the analyzed body is missing.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<FaultOutcome, AffineBit>> ExtractSymbolicFaultParities(
        const Simulator& state,
        const PauliEigenstate& initialization,
        const FaultOutcome& reference) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Compiles nontrivial Clifford bodies and noisy Y preparation/readout before allocating ideal input states.
    ///
    /// Other idle memory keeps its per-block patch geometry and ideal preparation/readout.
    /// Surgery reserves all physical sites before simulator construction; rendering
    /// is deferred to the normal visualization pipeline.
    ///
    /// Logical preparation and readout are noisy only when the localization marks logical initialization or
    /// measurement as noisy, as a LocalizationFile can; CircuitLevel and CodeCapacity keep them ideal. Noisy Y
    /// preparation runs the protected in-place Y readout in reverse within one patch (BuildYPreparationSurgery()).
    /// Under localizations that require fault tolerance, such as CircuitLevel, idle memory has d noisy syndrome
    /// rounds; under CodeCapacity it has one ideal round, with data-only noise in its first cycle
    /// (GetRotatedRoundCount()).
    ///
    /// @param noise Configured localization used by encoding initialization.
    /// @throws std::invalid_argument If a requested logical Pauli flow does not exist, noisy initialization lacks a
    ///         reset layer or uses an axis other than X, Y or Z, or noisy readout lacks a final Pauli measurement
    ///         layer.
    ////////////////////////////////////////////////////////////
    void Setup(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Dates each detector by its measurement cycle in the decoded shot, and terminal detectors by the readout
    ///        boundary.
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
    /// Boundary events are identified by FaultEvent::synthetic.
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
    /// @brief Extracts detector defects relative to the clean baseline or compiled references.
    ///
    /// Idle-memory extraction can produce deterministic clean detector activity for a given logical
    /// initialization, so the cached clean detector set for @p referenceInitialization is removed from the
    /// raw flips. Surgery detectors are read against their compiled signed references and need no baseline.
    ///
    /// @param state Simulator after fault insertion and circuit evolution.
    /// @param referenceInitialization Logical preparation used to choose the baseline or bind surgery measurements.
    /// @return Fired detector identities relative to the clean baseline for idle memory, or to the compiled
    ///         references for surgery.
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
    QubitPauliCorrections ExtractObservableFlips(const Simulator& state, const PauliEigenstate& referenceInitialization)
        const override;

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
    /// Called only when a visualization description is requested. X/Z name the detection-event parity absorbed at
    /// a boundary, not the adjacent check's Pauli letter. Faces follow the actual reset, measurement and SWAP
    /// operations; ancilla resets and physical SWAP motion do not create logical temporal caps. External ideal
    /// boundaries are left open here; DescribeExperimentSpacetime adds their caps.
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
    /// @brief Finalized physical stages for a Clifford body or noisy Y boundary; empty for idle memory.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedSurgeryStage> surgeryStages;

    ////////////////////////////////////////////////////////////
    /// @brief One regular data patch per logical qubit at the compiler's input boundary.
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
    /// @brief Measurement signs from noisy Y preparation and the body, keyed by canonical logical X/Y/Z outputs
    /// and by the surgeryFidelityImages operators.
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
    /// Binding skips the anchor site's measurements made by the selected ideal preparation, then reads every
    /// term at one shared physical-cycle offset, so differing preparation lengths do not shift detector
    /// references. Missing required records raise errors; plus outcomes cannot be assumed.
    ///
    /// @param state Simulator containing body measurements.
    /// @param parity Compiled signed measurement expression.
    /// @param initialization Preparation key for the execution or calibration reference.
    /// @param expression Optional symbolic parity using the same resolved measurement occurrences.
    /// @return Product of the recorded signs and the expression's constant sign.
    /// @throws std::logic_error If @p parity has measurements but the schedule has no measurement anchor.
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
    /// Queries do not modify the shared factorization, so their order does not affect results.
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
    /// @brief Finds the component circuit id for a configured readout row.
    ///
    /// @param initialization Logical preparation label for the configured row.
    /// @param observable Logical observable label for the configured row.
    /// @return First matching component identifier, or an empty string if no row matches.
    ////////////////////////////////////////////////////////////
    std::string FindDecoderCircuitIdentifier(const PauliEigenstate& initialization, const PauliOperator& observable)
        const;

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
    /// @throws std::invalid_argument If a check's support and schedule sizes differ.
    /// @throws std::runtime_error If the stabilizer count differs from the number of syndrome ancillas.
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
    /// @brief Builds the canonical physical logical Pauli operator from the block's stored representatives.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param axis Pauli axis X, Y, or Z.
    /// @return Encoded logical Pauli operator.
    /// @throws std::invalid_argument If @p axis is not X, Y or Z.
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
    /// @throws std::runtime_error If the block has no syndrome ancilla, the measurement register is empty, or the
    ///         ancilla measurement is missing.
    ////////////////////////////////////////////////////////////
    std::int8_t MeasureLogicalPauliSign(Simulator& state, std::size_t logicalBlockId, const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a syndrome-measurement schedule for one block.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param rounds Number of rounds to emit; zero is promoted to one.
    /// @param registerDetectors Whether detector records should be registered.
    /// @return Syndrome circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildSyndromeMeasurementCircuit(
        std::size_t logicalBlockId,
        std::size_t rounds,
        bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Builds an idle-memory operation or its X/Z preparation/readout.
    ///
    /// Nontrivial Clifford bodies and noisy Y boundaries are handled by the surgery compiler before this path;
    /// other operations throw std::invalid_argument.
    ///
    /// @param logicalOperation Logical operation name.
    /// @param logicalQubits Logical qubits touched by the operation.
    /// @param logicalCycleIndex Logical cycle index.
    /// @param noise Noise policy.
    /// @return Encoded subcircuits for the operation.
    /// @throws std::invalid_argument If @p logicalOperation is not a measurement, reset or identity.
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
    /// @brief Matches each registered syndrome record to its measurement-register cycles in one simulator state.
    ///
    /// With @p referenceInitialization under ideal initialization, counts the prefix measurements of the active
    /// fault-extraction reference or the cached ideal initialization state; without it, treats measurements
    /// beyond the registered records as the prefix. The first call after compilation also assigns the detector
    /// identities, which do not depend on the state.
    ///
    /// @param state Simulator measurement register to inspect.
    /// @param referenceInitialization Exact ideal initialization prefix, when known.
    /// @return Cycles for each entry of @c measurementRecords, in the same order.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedRecordCycles> MatchSyndromeMeasurementCycles(
        const Simulator& state,
        const PauliEigenstate* referenceInitialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts detector flips with an optional exact initialization prefix.
    ///
    /// @param state Simulator after syndrome evolution.
    /// @param referenceInitialization Exact ideal initialization prefix, when known.
    /// @param matchedCycles Receives the record cycles matched in @p state when not null; left unchanged for
    ///        surgery schedules.
    /// @return Fired detector identities.
    /// @throws std::invalid_argument If a surgery schedule is compiled and @p referenceInitialization is null.
    /// @throws std::runtime_error If a surgery output check is not deterministic before decoding.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlipsForInitialization(
        const Simulator& state,
        const PauliEigenstate* referenceInitialization,
        std::vector<RotatedRecordCycles>* matchedCycles = nullptr) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads a recorded syndrome sign, falling back to its predicted sign if missing.
    ///
    /// @param state Simulator measurement register.
    /// @param record Measurement record to read.
    /// @param cycle Measurement-register cycle to read; absent gives the predicted sign.
    /// @return Measured sign.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadSyndromeSign(
        const Simulator& state,
        const RotatedMeasurementRecord& record,
        std::optional<std::uint64_t> cycle) const;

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
    /// @param readout Physical operator to read, such as a fidelity readout image, or null for the canonical
    ///        representative of @p axis.
    /// @param initialization Preparation key needed to bind surgery byproducts; absent for idle-memory helpers.
    /// @param expression Optional symbolic sign, retaining readout and byproduct correlations.
    /// @return Recorded sign, or a deterministic signed Pauli expectation.
    /// @throws std::invalid_argument If a surgery schedule is compiled and @p initialization is null.
    /// @throws std::runtime_error If the measurement register is empty, a surgery readout without noisy measurement is
    ///         not deterministic, or incomplete support has no deterministic fallback.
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
        std::unordered_map<std::string, QubitOutcomes>& registers,
        const std::unordered_map<std::string, QubitPauliCorrections>& decodedFlipsByDecoder,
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
    std::unordered_map<
        PauliEigenstate,
        std::unordered_map<QubitCoordinates, PauliOperator, ProjectHash<QubitCoordinates>>,
        ProjectHash<PauliEigenstate>>
        fidelityReadoutPaulis;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Noise model active during Run or TraceFaultConfiguration for lazy context decoders.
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
    /// @brief Record cycles of the most recently decoded shot, which date its detectors in a circuit trace.
    ///
    /// Only DecodeLogicalRegisters() and DecodeObservableExpectations() set it, so decoder training reads during a
    /// decode leave the decoded shot's cycles in place.
    ////////////////////////////////////////////////////////////
    std::vector<RotatedRecordCycles> decodedShotRecordCycles;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the records' detector identities and the detector list are assigned.
    ////////////////////////////////////////////////////////////
    mutable bool detectorIdentitiesAssigned = false;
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
/// Accepts empty/default, bare integers, and @c distance= followed by an integer.
///
/// @param encodingArgs Raw argument string.
/// @return Parsed distance value, before odd/minimum validation.
/// @throws std::invalid_argument If no supported distance format is present.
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
/// @throws std::runtime_error If any support qubit is missing.
////////////////////////////////////////////////////////////
std::int8_t ProductRotatedMeasurementSigns(
    const QubitOutcomes& measurementRound,
    const std::vector<QubitCoordinates>& support);

////////////////////////////////////////////////////////////
/// @brief Checks whether one measurement round contains all support qubits.
///
/// @param measurementRound Measurement values from one simulator round.
/// @param support Qubits expected in the round.
/// @return Whether every support qubit is present.
////////////////////////////////////////////////////////////
bool RotatedRoundContainsSupport(const QubitOutcomes& measurementRound, const std::vector<QubitCoordinates>& support);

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
