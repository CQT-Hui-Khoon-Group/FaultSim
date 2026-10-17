////////////////////////////////////////////////////////////
/// @file SteaneCode.hpp
/// @brief Defines the SteaneCode class for the [[7,1,3]] Steane quantum error correction code.
///
/// This file contains the definition of the SteaneCode class, which represents
/// the Steane [[7,1,3]] encoding scheme. It inherits from ErrorCorrectionCodeBase
/// and provides gate-by-gate encoding of logical circuits, syndrome extraction,
/// detector registration, native decoding, and integration with algorithmic decoders.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef STEANE_CODE_HPP
#define STEANE_CODE_HPP

#include <Simulation/Simulator/PauliFrame.hpp>
#include <Simulation/Numerics/FidelityFitting.hpp>

#include <array>
#include <cstddef>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ErrorCorrectionCodeBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Sentinel round index used for Steane initialization syndrome data.
////////////////////////////////////////////////////////////
constexpr int STEANE_INIT_SYNDROME_ROUND_INDEX = -1;

////////////////////////////////////////////////////////////
/// @brief Number of data qubits in one Steane code block.
////////////////////////////////////////////////////////////
constexpr std::size_t STEANE_DATA_QUBIT_COUNT = 7;

////////////////////////////////////////////////////////////
/// @brief Number of X or Z parity checks in one Steane syndrome round.
////////////////////////////////////////////////////////////
constexpr std::size_t STEANE_CHECK_COUNT = 3;

////////////////////////////////////////////////////////////
/// @brief Data-qubit support of each Steane weight-four parity check.
////////////////////////////////////////////////////////////
constexpr std::array<std::array<std::size_t, 4>, STEANE_CHECK_COUNT> STEANE_CHECK_DATA_INDICES = {{
    {0, 3, 5, 6},
    {1, 3, 4, 6},
    {2, 3, 4, 5},
}};

// Forward declarations
class Noise;
class Decoding;
class Simulator;

////////////////////////////////////////////////////////////
/// @brief Metadata for one Steane stabilizer measurement used as a detector.
///
/// Body rounds extract Z checks then X checks; initialization order depends on
/// the preparation axis. @c detectorIdentity keys ancillas to an encoded cycle index.
////////////////////////////////////////////////////////////
struct SteaneSyndromeMeasurementRecord {
    ////////////////////////////////////////////////////////////
    /// @brief Logical block index (logical qubit id component).
    ////////////////////////////////////////////////////////////
    std::size_t logicalBlockId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer type for this check (@c 'X' or @c 'Z').
    ////////////////////////////////////////////////////////////
    char syndromeType = 'Z';

    ////////////////////////////////////////////////////////////
    /// @brief Index of the weight-4 parity check within the block (0..2).
    ////////////////////////////////////////////////////////////
    std::size_t checkIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Syndrome round index (0 .. effective rounds - 1).
    ////////////////////////////////////////////////////////////
    int roundIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Encoded layout cycle where ancilla outcomes are recorded.
    ////////////////////////////////////////////////////////////
    std::uint64_t measurementCycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Simulator @c measurementRegister key for this syndrome @c MZ round.
    ////////////////////////////////////////////////////////////
    std::uint64_t simulatorMeasurementCycle = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Registration order among body syndrome checks (used for measurement lookup).
    ////////////////////////////////////////////////////////////
    std::uint64_t bodySyndromeMeasurementOrdinal = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Four ancilla qubits whose @c MZ parities form the detector.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> ancillaryQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Detector map passed to decoders (ancilla coordinate to cycle list).
    ////////////////////////////////////////////////////////////
    Detector detectorIdentity;

    ////////////////////////////////////////////////////////////
    /// @brief Expected parity sign (+1 / -1) when the detector is registered.
    ////////////////////////////////////////////////////////////
    std::int8_t predictedSign = 1;
};

////////////////////////////////////////////////////////////
/// @brief Seven-qubit Pauli operator for Steane stabilizer conjugation.
///
/// Qubit @f$i@f$ is active in the Pauli @c X (@c Z) component when bit @f$i@f$ is set in
/// @c x (@c z). Used to track how logical Clifford gates update expected syndrome checks.
////////////////////////////////////////////////////////////
struct SteanePauliString {
    ////////////////////////////////////////////////////////////
    /// @brief Bit mask of @c X components on data qubits 0..6 (LSB = qubit 0).
    ////////////////////////////////////////////////////////////
    std::uint8_t x = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Bit mask of @c Z components on data qubits 0..6 (LSB = qubit 0).
    ////////////////////////////////////////////////////////////
    std::uint8_t z = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Overall Pauli sign (@f$+1@f$ or @f$-1@f$) under Clifford conjugation.
    ////////////////////////////////////////////////////////////
    std::int8_t sign = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical weight-4 @c X stabilizer for one Steane parity check.
    ///
    /// @param checkIndex Check index 0..2 (@c STEANE_CHECK_DATA_INDICES).
    /// @return Pauli with @c x support on that check's four data qubits.
    ////////////////////////////////////////////////////////////
    static SteanePauliString SteaneXCheck(std::size_t checkIndex);

    ////////////////////////////////////////////////////////////
    /// @brief Canonical weight-4 @c Z stabilizer for one Steane parity check.
    ///
    /// @param checkIndex Check index 0..2 (@c STEANE_CHECK_DATA_INDICES).
    /// @return Pauli with @c z support on that check's four data qubits.
    ////////////////////////////////////////////////////////////
    static SteanePauliString SteaneZCheck(std::size_t checkIndex);

    ////////////////////////////////////////////////////////////
    /// @brief Conjugates this operator under a transversal @c H on all data qubits.
    ///
    /// Swaps @c x and @c z masks (sign unchanged).
    ////////////////////////////////////////////////////////////
    void ConjugateH();

    ////////////////////////////////////////////////////////////
    /// @brief Whether @c x/@c z masks match the canonical @c X check @p checkIndex.
    ///
    /// @param checkIndex Check index 0..2.
    /// @return @c true if equal to @c SteaneXCheck(checkIndex) (sign not compared).
    ////////////////////////////////////////////////////////////
    bool MatchesSteaneXCheck(std::size_t checkIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether @c x/@c z masks match the canonical @c Z check @p checkIndex.
    ///
    /// @param checkIndex Check index 0..2.
    /// @return @c true if equal to @c SteaneZCheck(checkIndex) (sign not compared).
    ////////////////////////////////////////////////////////////
    bool MatchesSteaneZCheck(std::size_t checkIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Conjugates this operator under @c CNOT(control, target) on data lines 0..6.
    ///
    /// Updates @c x/@c z and flips @c sign when control @c X and target @c Z both act.
    ///
    /// @param control Control data-qubit index (0..6).
    /// @param target Target data-qubit index (0..6).
    ////////////////////////////////////////////////////////////
    void ConjugateCNOT(int control, int target);
};

////////////////////////////////////////////////////////////
/// @class SteaneCode
/// @brief Implements the Steane [[7,1,3]] quantum error correction code.
///
/// The SteaneCode class encodes one logical qubit into seven data qubits plus four
/// ancillas per block. Logical operations are compiled transversally with optional
/// syndrome rounds controlled by @c errorCorrectionFrequency and @c numSyndromeRounds.
////////////////////////////////////////////////////////////
class SteaneCode : public ErrorCorrectionCodeBase {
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
    /// @brief Constructor for the SteaneCode class.
    ///
    /// The encoding arguments use @c "errorCorrectionFrequency|numSyndromeRounds"
    /// (defaults @c 1|3 when empty). Example identifier: @c SteaneCode(1|3).
    ///
    /// @param encodingArgs Text inside the SteaneCode parentheses.
    /// @param simulatorIdentifier Quantum simulator backend identifier (see Simulator).
    ////////////////////////////////////////////////////////////
    SteaneCode(const std::string& encodingArgs, const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for the SteaneCode class.
    ////////////////////////////////////////////////////////////
    ~SteaneCode() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes Steane encoding arguments.
    ///
    /// Empty or single-empty-token input becomes @c "1|3". Both integers must be
    /// at least 1.
    ///
    /// @param encodingArgs Raw argument string inside @c SteaneCode(...).
    /// @return Canonical @c "frequency|rounds" string.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the encoded circuit batches and ideal observable readout layouts.
    ///
    /// Populates @c encodedCircuit, @c encodedQubitCount, syndrome detectors, and
    /// @c encodedIdealObservableCircuits. Resets syndrome bookkeeping each call.
    ///
    /// @param noise Selects syndrome round count and absolute versus round-difference detectors.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Resets detector construction before preparing a new circuit configuration.
    ///
    /// Initialization can be repeated on a live object when loading replay setup.
    /// Previous layout offsets and syndrome records must not enter the new model.
    ///
    /// @param noise Noise scheme used by the subsequent encoding steps.
    ////////////////////////////////////////////////////////////
    void Setup(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the encoded stabilizer state for a logical initialization.
    ///
    /// Resets each data block, measures CSS checks, and applies projection corrections.
    /// Y preparation starts from an X product state and ends with transversal St.
    /// Replaces initialization syndrome records and updates the expected frame.
    /// A fixed ideal-preparation seed preserves measurements and cycle offsets on reload;
    /// noisy executions retain their independent per-trial seeds.
    ///
    /// @param initializationState Pauli eigenstate label per logical coordinate.
    /// @param noise Passed to syndrome builders; ideal preparation uses one round of each type.
    /// @param simulatorIdentifier Backend used to materialize the ideal encoded state.
    /// @return Simulator holding the encoded ideal register for this initialization.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Steane fault labels are calibrated separately for each logical readout.
    ///
    /// @return True when decoding uses terminal readout-parity fault outcomes.
    ////////////////////////////////////////////////////////////
    bool UsesReadoutParityFaultModel() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes syndrome defects into per-decoder logical measurement registers.
    ///
    /// Native corrections act before Hamming recovery, except the phenomenological Y
    /// convention, which uses Hamming recovery alone. Algorithmic predictions adjust the
    /// recovered logical parity in their calibrated readout context.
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
    /// @brief Evaluates ideal terminal recovery after evolving a copy through ideal readout.
    ///
    /// All decoders use exact terminal CSS recovery for ideal Pauli observables. Algorithmic
    /// decoding adjusts that recovered expectation with its calibrated residual parity. Empty
    /// support selects fidelity after the ideal inverse, using decoder-specific registers
    /// for algorithmic decoding and the exact recovered projector for native decoding.
    /// Production fidelity runs use DecodeLogicalRegisters.
    ///
    /// @param decoding Decoder registry supplying native recovery or matching predictions.
    /// @param state Simulator state after circuit evolution.
    /// @param initialization Logical preparation used as the expected reference.
    /// @param observable Logical observable to evaluate.
    /// @return Recovered expectation or fidelity keyed by decoder id.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override;

    ////////////////////////////////////////////////////////////
    /// @brief Native Steane correction from defects or absolute measured syndromes.
    ///
    /// Absolute-syndrome mode reads measured rounds directly and ignores @p defects;
    /// otherwise the defect list selects records for syndrome lookup.
    ///
    /// @param defects Fired detector identities from @c ExtractDetectorFlips.
    /// @param state Encoded simulator state used for frame-aware native decoding.
    /// @return Data-qubit coordinates to Pauli correction letters.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> Decode(
        const std::vector<Detector>& defects,
        const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Records the Pauli basis used for destructive logical readout on a block.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param measurementAxis @c 'X', @c 'Y', or @c 'Z'.
    ////////////////////////////////////////////////////////////
    void SetDestructiveReadoutBasisForBlock(std::size_t logicalBlockId, char measurementAxis);

    ////////////////////////////////////////////////////////////
    /// @brief Measured parity signs for the latest syndrome round on one block.
    ///
    /// Uses the highest @c roundIndex present (including initialization round @c -1 when no
    /// body rounds exist). Order is three Z-check parities then three X-check parities (@f$\pm 1@f$).
    ///
    /// @param state Simulator after syndrome extraction.
    /// @param logicalBlockId Logical block index.
    /// @return Six measured signs; entries without a matching record remain zero.
    ////////////////////////////////////////////////////////////
    std::array<std::int8_t, 6> ReadLatestBodySyndromeParitySigns(const Simulator& state, std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Measured parity signs for the CSS initialization syndrome round (@c roundIndex @c -1).
    ///
    /// Order is three Z-check parities then three X-check parities (@f$\pm 1@f$).
    ///
    /// @param state Simulator after @c EncodeState or the noisy initialization circuit.
    /// @param logicalBlockId Logical block index.
    /// @return Six measured initialization signs; missing records leave zero entries.
    ////////////////////////////////////////////////////////////
    std::array<std::int8_t, 6> ReadInitializationSyndromeParitySigns(const Simulator& state, std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns predicted initialization signs for the first logical block.
    ///
    /// Checks that the ideal state exists but does not measure it. Missing records
    /// leave zero entries; a missing state or an empty logical register throws.
    ///
    /// @param initializationState Logical preparation label used during @c Initialize.
    /// @return Six predicted signs in Z-then-X check order.
    ////////////////////////////////////////////////////////////
    std::array<std::int8_t, 6> ReadIdealInitializationSyndromeParitySigns(
        const PauliEigenstate& initializationState) const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the SteaneCode object.
    ///
    /// @return A unique pointer to a copy of this SteaneCode object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Calibrates logical readout branches after the execution path's ideal CSS recovery.
    ///
    /// For ideal, nonempty Pauli readout, resolves the six terminal stabilizer checks on each
    /// observed logical block and applies its canonical recovery before resolving logical Paulis.
    /// Detector extraction must precede this step. Terminal checks resolve conditioned
    /// branches without adding matching detectors. Other readouts use the base logical-measurement path.
    ///
    /// @param state Calibration state with an active conditioned-measurement session.
    /// @param initialization Logical preparation axes passed to the base readout resolver.
    /// @throws std::runtime_error If a terminal check does not resolve to a finite unit-magnitude expectation.
    ////////////////////////////////////////////////////////////
    void ResolveFaultOutcomeLogicalMeasurements(Simulator& state, const PauliEigenstate& initialization) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves diagnostic detector identities to their bound syndrome-measurement cycles.
    ///
    /// @param trace Recorded execution, measurements, and decoder diagnostics.
    ////////////////////////////////////////////////////////////
    void CompleteCircuitTrace(CircuitExecutionTrace& trace) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Maps an unsigned logical observable using the inverse-body frame.
    ///
    /// Resets the mutable frame to the saved body frame, applies inverse-body updates,
    /// and lifts each factor onto data coordinates. The input global sign is ignored.
    ///
    /// @param observable Logical observable using logical-qubit coordinates.
    /// @return Encoded Pauli representative on the seven-qubit Steane blocks.
    ////////////////////////////////////////////////////////////
    PauliOperator EncodeObservable(const PauliOperator& observable) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts absolute or round-difference body defects, with optional terminal comparison.
    ///
    /// Initialization records supply references and emit no defects. Fault-tolerant
    /// localization selects absolute comparisons; terminal comparison is skipped
    /// for that mode and for ideal observables.
    ///
    /// @param state Simulator whose measurement register contains ancilla outcomes.
    /// @return Detectors whose parity product disagrees with prediction.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Records logical observable flips relative to the preparation.
    ///
    /// @param state Simulator after logical readout measurements.
    /// @param referenceInitialization Expected logical eigenstate signs.
    /// @return Logical coordinates with one anticommuting Pauli tag on disagreement.
    /// Uses Hamming-recovered destructive readout or the signed physical logical Pauli.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Compiles one logical operation into encoded subcircuits.
    ///
    /// Inserts syndrome extraction when @c logicalCycleIndex is a multiple of
    /// @c errorCorrectionFrequency (and greater than zero) for ordinary gates.
    /// Resets use their own initialization syndromes; measurements add none.
    ///
    /// @param logicalOperation Clifford or measurement primitive on the logical register.
    /// @param logicalQubits Logical coordinates touched by the operation.
    /// @param logicalCycleIndex Body cycle index for error-correction cadence.
    /// @param noise Localization policy for syndrome round count.
    /// @return One or more encoded @c CircuitLayout batches for this operation.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitLayout> EncodeLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<QubitCoordinates>& logicalQubits,
        std::size_t logicalCycleIndex,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the seven data qubits for a logical block.
    ///
    /// @param logicalQubitID Logical block index.
    /// @return Coordinates @c {0..6, blockId}.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetDataQubits(std::size_t logicalQubitID) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the four ancilla qubits for a logical block.
    ///
    /// @param logicalQubitID Logical block index.
    /// @return Coordinates @c {7..10, blockId}.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetAncillaryQubits(std::size_t logicalQubitID) const;

    ////////////////////////////////////////////////////////////
    /// @brief Syndrome rounds to schedule for the current noise model.
    ///
    /// @param noise When @c RequiresFaultTolerance() is false, returns 1; otherwise @c numSyndromeRounds.
    /// @return Effective number of full Z-then-X syndrome rounds per block.
    ////////////////////////////////////////////////////////////
    std::size_t GetEffectiveSyndromeRoundCount(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds one weight-4 stabilizer measurement subcircuit.
    ///
    /// Registers a detector via @c RegisterSyndromeDetector. Order within a full
    /// round is Z checks then X checks.
    ///
    /// @param syndromeType @c "Z" or @c "X" check label.
    /// @param dataQubits Four data qubits in the parity support.
    /// @param ancillaryQubits Four ancillas for the check.
    /// @param noise Unused; RGHZ4 remains an atomic layout operation.
    /// @param logicalBlockId Logical block index.
    /// @param checkIndex Parity-check index (0..2).
    /// @param roundIndex Syndrome round index.
    /// @param registerDetector When false, layout only (detector already registered).
    /// @return Subcircuit for this single check (prep, couple, measure, reset).
    ////////////////////////////////////////////////////////////
    CircuitLayout ConstructSingleSyndromeExtractionCircuit(
        const std::string& syndromeType,
        const std::vector<QubitCoordinates>& dataQubits,
        const std::vector<QubitCoordinates>& ancillaryQubits,
        const Noise& noise,
        std::size_t logicalBlockId,
        std::size_t checkIndex,
        int roundIndex,
        bool registerDetector = true);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the full syndrome extraction schedule for one logical block.
    ///
    /// @param logicalQubitID Logical block index.
    /// @param noise Localization policy for round count and ancilla prep.
    /// @return Aggregated layout for all checks and rounds on the block.
    ////////////////////////////////////////////////////////////
    CircuitLayout ConstructSyndromeExtractionCircuit(std::size_t logicalQubitID, const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Maps a logical Clifford to its physical transversal representative.
    ///
    /// The logical Y convention makes transversal conjugation complex-conjugate
    /// the physical single-qubit Clifford. This mapping applies only to logical
    /// body/inverse compilation, never to physical preparation or readout gates.
    ///
    /// @param logicalOperation Logical single-qubit Clifford label.
    /// @return Physical Clifford label with the requested logical action.
    /// @throws std::invalid_argument If the label is not a single-qubit Clifford.
    ////////////////////////////////////////////////////////////
    static const std::string& GetTransversalSingleQubitOperation(const std::string& logicalOperation);

    ////////////////////////////////////////////////////////////
    /// @brief Transversal single-qubit Clifford on one logical block.
    ///
    /// @param logicalOperation Clifford gate name.
    /// @param logicalQubitID Logical block index.
    /// @return One-cycle layout on the seven data qubits.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeSingleQubitOperation(const std::string& logicalOperation, std::size_t logicalQubitID) const;

    ////////////////////////////////////////////////////////////
    /// @brief Transversal two-qubit Clifford across two logical blocks.
    ///
    /// @param logicalOperation Two-qubit gate name.
    /// @param logicalQubitIDPair Control and target logical block indices.
    /// @return Transversal layout, with a control Pauli correction for CY/XCY.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeTwoQubitOperation(
        const std::string& logicalOperation,
        std::pair<std::size_t, std::size_t> logicalQubitIDPair) const;

    ////////////////////////////////////////////////////////////
    /// @brief Transversal logical measurement on one block.
    ///
    /// @param measurementOperation Physical measurement primitive (@c MX, @c MY, @c MZ).
    /// @param logicalQubitID Logical block index.
    /// @param logicalCycleIndex Body cycle index (reserved).
    /// @return Measurement layout on data qubits.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeMeasurement(
        const std::string& measurementOperation,
        std::size_t logicalQubitID,
        std::size_t logicalCycleIndex);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes an ideal logical Clifford layout without adding syndrome rounds.
    ///
    /// Used for fault-free observable inversion, where logical inverse gates must still
    /// act on encoded Steane data-block coordinates.
    ///
    /// @param logicalCircuitLayout Logical Clifford layout to map onto data qubits.
    /// @return Transversal Steane data-qubit implementation of @p logicalCircuitLayout.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeIdealLogicalCircuit(const CircuitLayout& logicalCircuitLayout) const;

    ////////////////////////////////////////////////////////////
    /// @brief CSS-style logical initialization on one block (product prep + syndromes).
    ///
    /// @param resetOperation Initialization primitive (@c RX, @c RZ, etc.).
    /// @param logicalQubitID Logical block index.
    /// @param logicalCycleIndex Body cycle index (reserved).
    /// @param noise Localization policy for ancilla preparation in syndrome rounds.
    /// @return Initialization layout: product state, projection syndrome, tracking syndrome, optional gate.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeReset(
        const std::string& resetOperation,
        std::size_t logicalQubitID,
        std::size_t logicalCycleIndex,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief One syndrome-extraction round for a single stabilizer type.
    ///
    /// @param logicalQubitID Logical block index.
    /// @param noise Localization policy for ancilla preparation.
    /// @param syndromeType @c 'X' or @c 'Z' check label.
    /// @param roundIndex Syndrome round index (initialization uses @c -1).
    /// @param registerDetectors When false, layout only (detectors already registered).
    /// @return Subcircuit measuring every check of @p syndromeType once.
    ////////////////////////////////////////////////////////////
    CircuitLayout ConstructStabilizerTypeSyndromeCircuit(
        std::size_t logicalQubitID,
        const Noise& noise,
        char syndromeType,
        int roundIndex,
        bool registerDetectors = true);

    ////////////////////////////////////////////////////////////
    /// @brief Transversal operation on the seven data qubits of one logical block.
    ///
    /// @param logicalQubitID Logical block index.
    /// @param operation Physical primitive or Clifford label applied to every data qubit.
    /// @return One-cycle layout on the data register.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildTransversalDataOperationCircuit(std::size_t logicalQubitID, const std::string& operation) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies native correction from the initialization projection round.
    ///
    /// @param state Encoded register after the projection syndrome round.
    /// @param logicalBlockId Logical block index.
    /// @param stabilizerType Stabilizer type just measured (@c X or @c Z).
    ////////////////////////////////////////////////////////////
    void ApplyInitProjectionSyndromeCorrection(Simulator& state, std::size_t logicalBlockId, char stabilizerType) const;

    ////////////////////////////////////////////////////////////
    /// @brief Clears frame bits, installs axis-dependent expected signs, and resets init-record signs.
    ///
    /// Initialization record predictions become +1; the block's expected X/Z signs
    /// depend on the preparation axis and eigenvalue and are not uniformly positive.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param initializationAxis Logical preparation axis (@c X, @c Y, or @c Z).
    /// @param plusEigen True for the @c +1 eigenstate, false for @c -1.
    ////////////////////////////////////////////////////////////
    void SetInitSyndromeFrameTrivial(std::size_t logicalBlockId, char initializationAxis, bool plusEigen);

    ////////////////////////////////////////////////////////////
    /// @brief Appends a syndrome record to the detector registry.
    ///
    /// @param record Completed syndrome measurement metadata.
    ////////////////////////////////////////////////////////////
    void RegisterSyndromeDetector(SteaneSyndromeMeasurementRecord& record);

    ////////////////////////////////////////////////////////////
    /// @brief Binds syndrome records to simulator measurement-register cycles.
    ///
    /// Walks @c encodedCircuit the same way @c SimulatorBase::Evolve does so each
    /// body syndrome @c MZ lines up with the correct register entry.
    ////////////////////////////////////////////////////////////
    void AssignSimulatorMeasurementCycles();

    ////////////////////////////////////////////////////////////
    /// @brief Assigns register cycles for initialization-round syndrome records.
    ///
    /// @param state Encoded register immediately after an initialization syndrome round.
    /// @param logicalBlockId Logical block index.
    /// @param stabilizerType Stabilizer type just measured (@c X or @c Z).
    ////////////////////////////////////////////////////////////
    void AssignInitializationSyndromeSimulatorCycles(
        const Simulator& state,
        std::size_t logicalBlockId,
        char stabilizerType);

    ////////////////////////////////////////////////////////////
    /// @brief Removes initialization-round syndrome records and their detectors.
    ///
    /// Each @c EncodeState call rebuilds a fresh encoded register; stale init-round
    /// bindings from prior ideal-initialization states must not influence cycle assignment.
    ////////////////////////////////////////////////////////////
    void ClearInitializationSyndromeRecords();

    ////////////////////////////////////////////////////////////
    /// @brief Updates the Pauli frame after transversal logical Cliffords.
    ///
    /// @param logicalOperation Logical gate name (@c H, @c CNOT, ...).
    /// @param logicalBlockIds Block indices acted on by the gate.
    ////////////////////////////////////////////////////////////
    void UpdatePredictedSyndromeFrameForLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<std::size_t>& logicalBlockIds);

    ////////////////////////////////////////////////////////////
    /// @brief Updates expected stabilizer eigenvalue signs after single-block logical Cliffords.
    ///
    /// CNOT expected signs are refreshed directly from the updated Pauli frame in
    /// @c ApplyLogicalCircuitFrameUpdates.
    ///
    /// @param logicalOperation Logical gate name (@c H, @c S, or @c St).
    /// @param logicalBlockIds Block indices acted on by the gate.
    ////////////////////////////////////////////////////////////
    void UpdateExpectedSyndromeSignsForLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<std::size_t>& logicalBlockIds);

    ////////////////////////////////////////////////////////////
    /// @brief Expected stabilizer eigenvalue sign for a check at registration time.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param syndromeType @c X or @c Z check type.
    /// @param checkIndex Steane check index (0..2).
    /// @return +1 or -1.
    ////////////////////////////////////////////////////////////
    std::int8_t GetExpectedSyndromeSign(std::size_t logicalBlockId, char syndromeType, std::size_t checkIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Predicted stabilizer sign from the accumulated Pauli frame.
    ///
    /// @param logicalBlockId Logical block index.
    /// @param syndromeType @c X or @c Z check type.
    /// @param checkIndex Steane check index (0..2).
    /// @return +1 or -1 eigenvalue sign expected in the measurement register.
    ////////////////////////////////////////////////////////////
    std::int8_t PredictedSignFromFrame(std::size_t logicalBlockId, char syndromeType, std::size_t checkIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Ensures Pauli frame entries exist for a logical block (zeroed).
    ///
    /// @param logicalBlockId Logical block index.
    ////////////////////////////////////////////////////////////
    void EnsureLogicalBlockFrame(std::size_t logicalBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-frame updates for a logical circuit layout.
    ///
    /// @param logicalCircuitLayout Logical circuit (no syndrome extraction).
    ////////////////////////////////////////////////////////////
    void ApplyLogicalCircuitFrameUpdates(const CircuitLayout& logicalCircuitLayout);

    ////////////////////////////////////////////////////////////
    /// @brief Multiplies ancilla measurement signs from a bound or initialization-prefix round.
    ///
    /// @param state Simulator containing ancilla measurement outcomes.
    /// @param record Syndrome metadata for this check.
    /// @return Eigenvalue sign (+1 / -1) of the parity product.
    /// @throws std::runtime_error If no matching measurement round is available.
    ////////////////////////////////////////////////////////////
    std::int8_t MeasureSyndromeParitySign(const Simulator& state, const SteaneSyndromeMeasurementRecord& record) const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether one measurement-register round contains all ancillas for a syndrome record.
    ///
    /// @param measurementRound Measurement outcomes for one simulator cycle.
    /// @param record Syndrome metadata whose ancilla set is expected.
    /// @return True when every ancillary qubit in @p record is present in @p measurementRound.
    ////////////////////////////////////////////////////////////
    bool SyndromeRecordMatchesMeasurementRound(
        const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>& measurementRound,
        const SteaneSyndromeMeasurementRecord& record) const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a syndrome record is bound to a readable simulator measurement cycle.
    ///
    /// @param measurementRegister Simulator measurement register keyed by cycle.
    /// @param record Syndrome metadata with an assigned @c simulatorMeasurementCycle.
    /// @return True when the assigned cycle is nonzero, exists, and contains all record ancillas.
    ////////////////////////////////////////////////////////////
    bool SyndromeRecordHasReadableMeasurementCycle(
        const std::map<std::uint64_t, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>>& measurementRegister,
        const SteaneSyndromeMeasurementRecord& record) const;

    ////////////////////////////////////////////////////////////
    /// @brief Native lookup-table decoder from fired detectors.
    ///
    /// @param defects List of fired detector identities.
    /// @param state Encoded simulator state used for frame-aware native decoding.
    /// @return Data-qubit Pauli corrections inferred from syndromes.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> DecodeSyndromeDefects(
        const std::vector<Detector>& defects,
        const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes readable initialization defects and maximal-index body-round defects.
    ///
    /// @param state Simulator containing syndrome measurement records.
    /// @return Data-qubit Pauli corrections inferred from body syndromes.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> DecodeFromMeasuredBodySyndromes(
        const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Logical-cycle cadence for appending syndrome rounds to ordinary gates.
    ////////////////////////////////////////////////////////////
    std::size_t errorCorrectionFrequency = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Configured syndrome rounds when fault tolerance is required.
    ////////////////////////////////////////////////////////////
    std::size_t numSyndromeRounds = 3;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered syndrome measurements registered as detectors.
    ////////////////////////////////////////////////////////////
    std::vector<SteaneSyndromeMeasurementRecord> syndromeMeasurementRecords;

    ////////////////////////////////////////////////////////////
    /// @brief Destructive readout Pauli basis per logical block (set at encode time).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, char> destructiveReadoutBasisByBlock;

    ////////////////////////////////////////////////////////////
    /// @brief Transversal X Pauli frame per data qubit (seven bits per block).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<uint8_t, 7>> logicalBlockFrameX;

    ////////////////////////////////////////////////////////////
    /// @brief Transversal Z Pauli frame per data qubit (seven bits per block).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<uint8_t, 7>> logicalBlockFrameZ;

    ////////////////////////////////////////////////////////////
    /// @brief Expected X-stabilizer eigenvalue signs (three checks per block).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<std::int8_t, 3>> logicalBlockExpectedSignX;

    ////////////////////////////////////////////////////////////
    /// @brief Expected Z-stabilizer eigenvalue signs (three checks per block).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<std::int8_t, 3>> logicalBlockExpectedSignZ;

    ////////////////////////////////////////////////////////////
    /// @brief Pauli frame after the encoded logical body (before inverse readout).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<uint8_t, 7>> logicalBlockBodyFrameX;

    ////////////////////////////////////////////////////////////
    /// @brief Pauli frame after the encoded logical body (before inverse readout).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<uint8_t, 7>> logicalBlockBodyFrameZ;

    ////////////////////////////////////////////////////////////
    /// @brief Pauli frame expected at destructive readout after any ideal inverse.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<uint8_t, 7>> logicalBlockReadoutFrameX;

    ////////////////////////////////////////////////////////////
    /// @brief Pauli frame expected at destructive readout after any ideal inverse.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::array<uint8_t, 7>> logicalBlockReadoutFrameZ;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the search offset immediately after bound initialization measurements.
    ///
    /// @return Largest bound initialization cycle plus one, or zero if none is bound.
    ////////////////////////////////////////////////////////////
    std::uint64_t GetBodySyndromeMeasurementCycleOffset() const;

    ////////////////////////////////////////////////////////////
    /// @brief When true, body detectors compare consecutive syndrome rounds.
    ////////////////////////////////////////////////////////////
    bool useRoundToRoundSyndromeDetectors = false;

    ////////////////////////////////////////////////////////////
    /// @brief When true, syndrome detectors use absolute measured-vs-expected signs.
    ////////////////////////////////////////////////////////////
    bool phenomenologicalAbsoluteSyndromeDetectors = false;

    ////////////////////////////////////////////////////////////
    /// @brief When true, skip terminal data-vs-frame detector checks.
    ////////////////////////////////////////////////////////////
    bool skipTerminalDetectorComparison = false;

    ////////////////////////////////////////////////////////////
    /// @brief Binds body syndrome records to simulator measurement-register cycles.
    ///
    /// Body syndrome circuits can measure several logical blocks in the same simulator cycle.
    /// Binding therefore advances independently per logical block while preserving each
    /// block's registered syndrome order.
    ///
    /// @param state Simulator after the encoded logical body has been executed.
    ////////////////////////////////////////////////////////////
    void EnsureBodySyndromeMeasurementCyclesBound(const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether body syndrome records have been bound this encoding session.
    ////////////////////////////////////////////////////////////
    mutable bool bodySyndromeCycleBindingComplete = false;

    ////////////////////////////////////////////////////////////
    /// @brief Monotonic encoded-layout cycle counter for detector placement.
    ////////////////////////////////////////////////////////////
    std::uint64_t encodedLayoutStepCounter = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Next body syndrome ordinal assigned during @c EncodeCircuit.
    ////////////////////////////////////////////////////////////
    std::uint64_t nextBodySyndromeMeasurementOrdinal = 0;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Maps a transversal logical Pauli letter through the readout frame on one block.
    ///
    /// @param letter Logical Pauli axis (@c X, @c Y, or @c Z).
    /// @param frameX Per-data-qubit @c X frame bits.
    /// @param frameZ Per-data-qubit @c Z frame bits.
    /// @return Seven-qubit Pauli string before coordinate lifting.
    ////////////////////////////////////////////////////////////
    SteanePauliString AssembleTransversalPauliWithFrame(
        char letter,
        const std::array<uint8_t, 7>& frameX,
        const std::array<uint8_t, 7>& frameZ) const;

    ////////////////////////////////////////////////////////////
    /// @brief Lifts a block-local Pauli string to @c PauliOperator coordinates.
    ///
    /// @param blockPauli Pauli on seven data lines of one logical block.
    /// @param logicalBlockId Encoded block index.
    /// @return Signed Pauli on physical data-qubit coordinates.
    ////////////////////////////////////////////////////////////
    PauliOperator PauliOperatorFromSteanePauliString(const SteanePauliString& blockPauli, std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a canonical transversal logical Pauli for terminal readout.
    ///
    /// Uses the canonical transversal Steane representatives
    /// @f$X_L = X^{\otimes 7}@f$, @f$Z_L = Z^{\otimes 7}@f$, and
    /// @f$Y_L = -Y^{\otimes 7}@f$. The result is lifted onto the physical
    /// data coordinates of @p logicalQubit's block.
    ///
    /// @param logicalQubit Logical qubit coordinate whose block is read out.
    /// @param letter Logical Pauli axis (@c 'X', @c 'Y', or @c 'Z').
    /// @return Signed physical Pauli operator on that block's seven data qubits.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildReadoutLogicalPauli(const QubitCoordinates& logicalQubit, char letter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts a logical observable into its encoded terminal readout Pauli.
    ///
    /// Multiplies the encoded logical Pauli representative for each logical factor
    /// in @p observable, preserving multiplication signs but ignoring the input global sign.
    ///
    /// @param observable Logical Pauli observable keyed by logical qubit coordinates.
    /// @return Signed physical Pauli operator over Steane data-qubit coordinates.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildReadoutObservable(const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the Pauli correction selected by one terminal Steane syndrome.
    ///
    /// X-stabilizer syndrome signs select a single-qubit @c Z correction, while
    /// Z-stabilizer syndrome signs select a single-qubit @c X correction. Trivial
    /// syndrome signs contribute no correction.
    ///
    /// @param logicalBlockId Encoded block whose terminal syndrome is decoded.
    /// @param xSyndromeSigns Three measured X-stabilizer signs (+1/-1).
    /// @param zSyndromeSigns Three measured Z-stabilizer signs (+1/-1).
    /// @return Signed physical Pauli correction on the block's data qubits.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildTerminalRecoveryCorrectionPauli(
        std::size_t logicalBlockId,
        const std::array<std::int8_t, 3>& xSyndromeSigns,
        const std::array<std::int8_t, 3>& zSyndromeSigns) const;

    ////////////////////////////////////////////////////////////
    /// @brief Records body defects and exact terminal recovery marginals without sampling.
    ///
    /// Uses the same check operators and correction rule as the analytical recovery adjoint.
    /// The body state supplies measured history; the readout state supplies terminal marginals.
    ///
    /// @param decoding Configured decoders and their execution context.
    /// @param bodyState State before terminal readout.
    /// @param readoutState State after terminal readout.
    ////////////////////////////////////////////////////////////
    void RecordTerminalRecoveryDiagnostic(Decoding& decoding, const Simulator& bodyState, const Simulator& readoutState) const;

    ////////////////////////////////////////////////////////////
    /// @brief Expands terminal recovery adjoint action for one block-local Pauli.
    ///
    /// Sums over all six terminal syndrome bits and all Steane stabilizer subsets
    /// to produce the Heisenberg-picture operator measured after ideal terminal
    /// recovery. Each returned Pauli is @p localPauli times a stabilizer subset,
    /// with a coefficient determined by the syndrome-dependent correction signs.
    ///
    /// @param logicalBlockId Encoded block whose recovery adjoint is expanded.
    /// @param localPauli Physical Pauli factors supported on that block's data qubits.
    /// @return Coefficient/Pauli terms for the recovered local observable.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<double, PauliOperator>> BuildTerminalRecoveryAdjointTermsForBlock(
        std::size_t logicalBlockId,
        const PauliOperator& localPauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the full terminal-recovered expansion for a physical Pauli.
    ///
    /// Splits @p pauli into block-local data-qubit factors, expands each block with
    /// @c BuildTerminalRecoveryAdjointTermsForBlock, and takes the product expansion
    /// across all touched blocks. The input Pauli sign is folded into the initial
    /// coefficient. Factors with fewer than two coordinate components or a data index
    /// outside 0..6 are ignored; callers should supply data-only Pauli support.
    ///
    /// @param pauli Signed physical Pauli observable after logical readout mapping.
    /// @return Coefficient/Pauli expansion representing terminal recovery adjoint action.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<double, PauliOperator>> BuildRecoveredPauliExpansion(const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads a signed Pauli expectation without changing simulator state.
    ///
    /// Calls @c Simulator::PeekPauliExpectation on the unsigned Pauli support and
    /// reapplies the sign stored in @p pauli.
    ///
    /// @param state Simulator state to inspect.
    /// @param pauli Signed physical Pauli operator.
    /// @return Expectation value including the Pauli sign.
    ////////////////////////////////////////////////////////////
    double PeekSignedPauliExpectation(const Simulator& state, const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates a recovered Pauli expansion on a simulator state.
    ///
    /// Computes the weighted sum of signed Pauli expectations for @p recoveredTerms
    /// and clamps small numerical drift to the physical interval @f$[-1, 1]@f$.
    ///
    /// @param state Simulator state to inspect.
    /// @param recoveredTerms Coefficient/Pauli terms from recovered-observable expansion.
    /// @return Terminal-recovered expectation value.
    ////////////////////////////////////////////////////////////
    double EvaluateRecoveredPauliExpansionExpectation(
        const Simulator& state,
        const std::vector<std::pair<double, PauliOperator>>& recoveredTerms) const;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates a physical Pauli after ideal terminal Steane recovery.
    ///
    /// Reuses @c recoveredPauliExpansionCache when available; otherwise builds the
    /// recovered expansion and evaluates it directly.
    ///
    /// @param state Simulator state to inspect.
    /// @param pauli Signed physical Pauli observable after readout mapping.
    /// @return Terminal-recovered expectation value.
    ////////////////////////////////////////////////////////////
    double EvaluateTerminalRecoveredPauliExpectation(const Simulator& state, const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates terminal-recovered fidelity with a logical Pauli product state.
    ///
    /// Builds the encoded projector
    /// @f$\prod_q (I \pm P_q) / 2@f$ from @p initialization, where omitted logical
    /// qubits default to @c +Z. Each projector Pauli term is evaluated through
    /// @c EvaluateTerminalRecoveredPauliExpectation and the final value is clamped
    /// only when just outside @f$[0, 1]@f$ by at most the numerical tolerance.
    ///
    /// @param state Simulator state to inspect.
    /// @param initialization Logical Pauli eigenstate specification.
    /// @return Terminal-recovered logical state fidelity.
    ////////////////////////////////////////////////////////////
    double EvaluateRecoveredInitializationProjector(const Simulator& state, const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Appends transversal destructive measurement primitives for one logical block.
    ///
    /// Maps @p axis through @c SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE and appends all
    /// @p dataQubits to that primitive's qubit list in @p measurementCycle (used when building
    /// ideal observable circuits in @c EncodeCircuit).
    ///
    /// @param measurementCycle Instruction cycle being assembled for the final readout layer.
    /// @param dataQubits Seven physical data qubits for one logical block (from @c GetDataQubits).
    /// @param axis Pauli basis for destructive readout (@c 'X', @c 'Y', or @c 'Z').
    ////////////////////////////////////////////////////////////
    void AppendLogicalMeasurement(
        InstructionCycle& measurementCycle,
        const std::vector<QubitCoordinates>& dataQubits,
        char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads the latest complete transversal data-qubit measurement round.
    ///
    /// Scans the simulator measurement register from newest to oldest and returns the first
    /// cycle that contains outcomes for all seven data indices on @p logicalBlockId. Each
    /// outcome is mapped to a 0/1 bit via @f$\mathrm{sign} < 0 \Rightarrow 1@f$.
    ///
    /// @param state Simulator after destructive logical measurement has been executed.
    /// @param logicalBlockId Logical block index (encoded in qubit coordinate component 1).
    /// @return Seven measurement bits indexed by Steane data qubit 0..6.
    /// @throws std::runtime_error if the register is empty or no full data round exists.
    ////////////////////////////////////////////////////////////
    std::array<int, 7> ReadDataMeasurementBits(const Simulator& state, std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Logical Pauli eigenvalue sign from the latest destructive data measurement.
    ///
    /// Optionally applies @c HammingCorrectSteaneDataMeasurementBits, then XORs all seven bits
    /// to obtain the logical parity. When @p applyHammingCorrection is true and @p axis is
    /// @c 'Y', the sign is negated to match the Steane Y-readout convention used elsewhere.
    ///
    /// @param state Simulator after destructive logical measurement.
    /// @param logicalBlockId Logical block index.
    /// @param axis Pauli axis being read (@c 'X', @c 'Y', or @c 'Z'); only affects Y correction flip.
    /// @param applyHammingCorrection If true, correct at most one measured data bit before parity.
    /// @return Logical outcome sign (@f$+1@f$ even parity, @f$-1@f$ odd).
    ////////////////////////////////////////////////////////////
    std::int8_t ReadLogicalMeasurementOutcome(
        const Simulator& state,
        std::size_t logicalBlockId,
        char axis,
        bool applyHammingCorrection) const;

    ////////////////////////////////////////////////////////////
    /// @brief Logical Pauli sign after syndrome corrections are applied to measured bits.
    ///
    /// Toggles measured bits that anticommute with the readout axis under each Pauli letter in
    /// @p syndromeCorrections (same rules as @c ReadLogicalMeasurementOutcome), then optionally
    /// Hamming-corrects and forms the global parity sign. Used when comparing decoded outcomes
    /// to ideal references after native syndrome recovery.
    ///
    /// @param state Simulator after destructive logical measurement.
    /// @param logicalBlockId Logical block index.
    /// @param axis Pauli axis being read (@c 'X', @c 'Y', or @c 'Z').
    /// @param applyHammingCorrection If true, Hamming-correct bits after syndrome bit updates.
    /// @param syndromeCorrections Native-decoder data-qubit Pauli letters (@c 'X' / @c 'Z').
    /// @return Logical outcome sign (@f$+1@f$ even parity, @f$-1@f$ odd) in the corrected frame.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadLogicalMeasurementOutcomeWithSyndromeBitCorrections(
        const Simulator& state,
        std::size_t logicalBlockId,
        char axis,
        bool applyHammingCorrection,
        const std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>& syndromeCorrections) const;

    ////////////////////////////////////////////////////////////
    /// @brief Physical readout Paulis for configured ideal observable keys.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::pair<PauliEigenstate, PauliOperator>, PauliOperator, ProjectHash<std::pair<PauliEigenstate, PauliOperator>>> cachedReadoutObservables;

    ////////////////////////////////////////////////////////////
    /// @brief State-independent recovered Pauli expansions keyed by physical readout Pauli.
    ////////////////////////////////////////////////////////////
    std::unordered_map<PauliOperator, std::vector<std::pair<double, PauliOperator>>, ProjectHash<PauliOperator>> recoveredPauliExpansionCache;
};

////////////////////////////////////////////////////////////
/// @brief Locates the prior syndrome record used for round-to-round detectors.
///
/// For a body record (@c roundIndex @f$\geq 0@f$), prefers the same block, stabilizer type,
/// and check index with the greatest smaller @c bodySyndromeMeasurementOrdinal; otherwise
/// falls back to the previous syndrome round, then to the initialization round
/// (@c STEANE_INIT_SYNDROME_ROUND_INDEX).
///
/// @param syndromeRecords Full Steane syndrome measurement history for this encoding.
/// @param record Current body syndrome record (initialization records return @c nullptr).
/// @return Pointer into @p syndromeRecords, or @c nullptr if no predecessor exists.
////////////////////////////////////////////////////////////
const SteaneSyndromeMeasurementRecord* FindPreviousSteaneSyndromeRecord(
    const std::vector<SteaneSyndromeMeasurementRecord>& syndromeRecords,
    const SteaneSyndromeMeasurementRecord& record);

////////////////////////////////////////////////////////////
/// @brief Detector identity for the latest registered syndrome check on a block.
///
/// Selects the record with matching @p logicalBlockId, @p syndromeType, and @p checkIndex
/// whose @c roundIndex is maximal (including initialization when it is the only round).
///
/// @param syndromeRecords Full Steane syndrome measurement history for this encoding.
/// @param logicalBlockId Logical block index.
/// @param syndromeType Stabilizer type (@c 'X' or @c 'Z').
/// @param checkIndex Weight-4 parity-check index (0..2).
/// @return @c detectorIdentity of the matched record, or an empty detector if none match.
////////////////////////////////////////////////////////////
Detector FindLastSteaneSyndromeDetector(
    const std::vector<SteaneSyndromeMeasurementRecord>& syndromeRecords,
    std::size_t logicalBlockId,
    char syndromeType,
    std::size_t checkIndex);

////////////////////////////////////////////////////////////
/// @brief Three-bit Steane parity syndrome from destructive data-qubit outcomes.
///
/// Each bit is the XOR parity of @c measurementBits over one weight-4 check support
/// (@c STEANE_CHECK_DATA_INDICES).
///
/// @param measurementBits Seven data measurement outcomes as 0/1 bits (index 0..6).
/// @return Parity-check bits in Steane check order.
////////////////////////////////////////////////////////////
std::array<int, 3> SteaneParitySyndromeFromDataBits(const std::array<int, 7>& measurementBits);

////////////////////////////////////////////////////////////
/// @brief Three-bit Steane parity syndrome from seven integer-valued bits.
///
/// Each bit is the XOR parity over @c STEANE_CHECK_DATA_INDICES. Values are treated by
/// their low bit, so callers may pass 0/1-style data bits.
///
/// @param bits Seven bit values indexed by Steane data qubit 0..6.
/// @return Parity-check bits in Steane check order.
////////////////////////////////////////////////////////////
std::array<int, 3> SteaneParitySyndromeFromBits(const std::array<int, 7>& bits);

////////////////////////////////////////////////////////////
/// @brief Three-bit Steane parity syndrome from seven frame bits.
///
/// Each bit is the XOR parity over @c STEANE_CHECK_DATA_INDICES. Values are treated by
/// their low bit, so callers may pass uint8_t Pauli-frame arrays.
///
/// @param bits Seven frame bit values indexed by Steane data qubit 0..6.
/// @return Parity-check bits in Steane check order.
////////////////////////////////////////////////////////////
std::array<int, 3> SteaneParitySyndromeFromBits(const std::array<uint8_t, 7>& bits);

////////////////////////////////////////////////////////////
/// @brief Maps a three-bit Steane Hamming syndrome to its data-qubit index.
///
/// @param syndromeBits Parity-check bits in Steane check order.
/// @return Pair of found flag and data index 0..6. The index value is valid only when found is true.
////////////////////////////////////////////////////////////
std::pair<bool, std::size_t> FindSteaneDataIndexForSyndromeBits(const std::array<int, 3>& syndromeBits);

////////////////////////////////////////////////////////////
/// @brief Applies one weight-1 Hamming correction to measured data-qubit bits.
///
/// Flips the data bit identified by @c FindSteaneDataIndexForSyndromeBits when the
/// parity syndrome is non-trivial.
///
/// @param measurementBits Seven data measurement outcomes as 0/1 bits (index 0..6).
/// @return Corrected measurement bits (at most one bit toggled).
////////////////////////////////////////////////////////////
std::array<int, 7> HammingCorrectSteaneDataMeasurementBits(std::array<int, 7> measurementBits);

////////////////////////////////////////////////////////////
/// @brief Maps native-decoder syndrome signs to a single data-qubit correction index.
///
/// Treats checks with negative sign (@f$-1@f$) as fired; returns the unique data index
/// whose membership pattern matches those checks. Used for CSS syndrome maps where
/// @c +1 means no defect.
///
/// @param syndromeSigns Three stabilizer parity signs (@f$\pm 1@f$).
/// @return Pair of found flag and data index 0..6. The index value is valid only when found is true.
////////////////////////////////////////////////////////////
std::pair<bool, std::size_t> FindSteaneDataIndexForSyndromeSigns(const std::array<std::int8_t, 3>& syndromeSigns);

////////////////////////////////////////////////////////////
/// @brief Native Steane correction from per-block X- and Z-type syndrome sign maps.
///
/// Negative X-check signs yield a @c Z correction; negative Z-check signs yield an
/// @c X correction (CSS convention). Missing block entries default to @f$+1@f$ on all checks.
///
/// @param xSyndromesByBlock Logical block id to three X-check parity signs.
/// @param zSyndromesByBlock Logical block id to three Z-check parity signs.
/// @return Data-qubit coordinates to Pauli correction letters (@c 'X' / @c 'Z').
////////////////////////////////////////////////////////////
std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> ApplySteaneNativeCorrectionFromSyndromeMaps(
    const std::unordered_map<std::size_t, std::array<std::int8_t, 3>>& xSyndromesByBlock,
    const std::unordered_map<std::size_t, std::array<std::int8_t, 3>>& zSyndromesByBlock);

////////////////////////////////////////////////////////////
/// @brief Tolerance for dropping recovery coefficients and snapping expectations just outside bounds.
////////////////////////////////////////////////////////////
inline constexpr double STEANE_EXACT_EXPECTATION_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Converts a three-bit syndrome mask into Steane parity signs.
///
/// Set bits become @f$-1@f$ signs and unset bits remain @f$+1@f$.
///
/// @param mask Bit mask over the three Steane checks.
/// @return Three stabilizer parity signs in Steane check order.
////////////////////////////////////////////////////////////
std::array<std::int8_t, 3> SteaneSyndromeSignsFromMask(int mask);

////////////////////////////////////////////////////////////
/// @brief Checks whether two single-qubit Pauli letters anticommute.
///
/// @param left First Pauli letter (@c I, @c X, @c Y, or @c Z).
/// @param right Second Pauli letter (@c I, @c X, @c Y, or @c Z).
/// @return Whether the non-identity letters are different.
////////////////////////////////////////////////////////////
bool PauliLettersAnticommute(char left, char right);

////////////////////////////////////////////////////////////
/// @brief Checks whether two multi-qubit Pauli operators anticommute.
///
/// Counts overlapping single-qubit anticommutations modulo two.
///
/// @param left First Pauli operator.
/// @param right Second Pauli operator.
/// @return Whether the operators anticommute.
////////////////////////////////////////////////////////////
bool PauliOperatorsAnticommute(const PauliOperator& left, const PauliOperator& right);

////////////////////////////////////////////////////////////
/// @brief Snaps values that are within tolerance of a closed interval boundary.
///
/// @param value Value to clamp only if it is just outside the interval.
/// @param lower Lower allowed bound.
/// @param upper Upper allowed bound.
/// @return @p lower, @p upper, or the original @p value.
////////////////////////////////////////////////////////////
double ClampNear(double value, double lower, double upper);

#endif  // STEANE_CODE_HPP
