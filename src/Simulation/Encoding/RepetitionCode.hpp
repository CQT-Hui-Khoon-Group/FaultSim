////////////////////////////////////////////////////////////
/// @file RepetitionCode.hpp
/// @brief Axis-specific quantum repetition-code encoding.
///
/// Declares the repetition code with X- or Z-type adjacent checks: argument normalization, encoded gates, resets and
/// measurements, syndrome rounds, destructive readout and the native minimum-weight correction. Matching decoders and
/// noise sampling stay with Decoding and Noise.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef REPETITION_CODE_HPP
#define REPETITION_CODE_HPP

#include <Simulation/Numerics/FidelityFitting.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "ErrorCorrectionCodeBase.hpp"

////////////////////////////////////////////////////////////
/// @struct RepetitionSyndromeMeasurementRecord
/// @brief Metadata for one adjacent-pair repetition-code check measurement.
////////////////////////////////////////////////////////////
struct RepetitionSyndromeMeasurementRecord {
    ////////////////////////////////////////////////////////////
    /// @brief Logical block containing the measured check.
    ////////////////////////////////////////////////////////////
    std::size_t logicalBlockId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Adjacent-pair check index.
    ////////////////////////////////////////////////////////////
    std::size_t checkIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Ancilla coordinate used for the check.
    ////////////////////////////////////////////////////////////
    QubitCoordinates ancilla;

    ////////////////////////////////////////////////////////////
    /// @brief Simulator measurement-register cycle bound after evolution.
    ////////////////////////////////////////////////////////////
    std::uint64_t simulatorMeasurementCycle = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Number of earlier syndrome records measured on the same ancilla.
    ////////////////////////////////////////////////////////////
    std::size_t ancillaOccurrence = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Index of the latest earlier record for the same block and check, if any.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> previousRecordIndex;

    ////////////////////////////////////////////////////////////
    /// @brief Registration order among syndrome measurements.
    ////////////////////////////////////////////////////////////
    std::uint64_t measurementOrdinal = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Clean predicted stabilizer sign.
    ////////////////////////////////////////////////////////////
    std::int8_t predictedSign = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Detector identity exposed to decoder/fault-outcome machinery.
    ////////////////////////////////////////////////////////////
    Detector detectorIdentity;
};

////////////////////////////////////////////////////////////
/// @class RepetitionCode
/// @brief Repetition code with mandatory X- or Z-type adjacent checks.
///
/// Z checks protect against X faults. X checks protect against Z faults and are
/// measured natively: each ancilla is prepared in |+>, is the control of controlled-NOT (CNOT) gates onto its
/// two data qubits and is read out in X, so the data are never rotated and a Z
/// fault stays detectable. The optional configured round count is used only
/// when the active localization requires fault-tolerant repeated syndrome.
///
/// Configured as `RepetitionCode(Z|d)` or `RepetitionCode(X|d)` with distance d at least two; an optional third
/// field, as in `RepetitionCode(Z|d|r)`, sets the syndrome round count r, which defaults to d. Supports the Native
/// minimum-weight correction and minimum-weight perfect matching (MWPM).
////////////////////////////////////////////////////////////
class RepetitionCode : public ErrorCorrectionCodeBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Gets the encoding's configured-estimator fidelity model and paired uncertainty.
    ///
    /// Uses the bounded stretched model with large-fault fidelity 1/2 (GetBoundedStretchedFidelityPredictor()).
    ///
    /// @param args Canonical encoding arguments; correction metadata is supplied in request.
    /// @param request Estimator observations, correction metadata, and uncertainty settings.
    /// @return Nominal fidelity and aligned uncertainty predictions.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs an axis-specific repetition code.
    ///
    /// @param encodingArgs Canonical fields @c axis|d or @c axis|d|r.
    ////////////////////////////////////////////////////////////
    RepetitionCode(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor.
    ////////////////////////////////////////////////////////////
    ~RepetitionCode() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Validates and canonicalizes distance, check axis, and rounds.
    ///
    /// @param encodingArgs Raw parameter text.
    /// @return Canonical @c axis|d form, with nondefault rounds appended.
    /// @throws std::invalid_argument If @p encodingArgs contains a comma, does not have two or three '|' fields, has a
    ///         check type other than X or Z, or has a distance below two.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes the configured logical circuit.
    ///
    /// @param noise Active localization/noise policy.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares ideal encoded logical Pauli eigenstates.
    ///
    /// @param initializationState Logical Pauli eigenstates.
    /// @param noise Active noise object.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @return Prepared encoded state.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes destructive data measurements for each configured decoder.
    ///
    /// @param decoding Decoder registry.
    /// @param state State after destructive readout.
    /// @param observable Requested logical observable.
    /// @param initialization Preparation reference; sets the readout axes of an ideal fidelity readout.
    /// @return Corrected logical registers keyed by decoder.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, QubitOutcomes> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes ideal logical observable expectations.
    ///
    /// @param decoding Decoder registry.
    /// @param state Encoded body state.
    /// @param initialization Expected logical preparation.
    /// @param observable Requested logical Pauli observable.
    /// @return Corrected expectation by decoder.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override;

    ////////////////////////////////////////////////////////////
    /// @brief Reconstructs minimum-weight native physical corrections from the terminal syndrome in @p state.
    ///
    /// @param state Simulator containing terminal syndrome measurements.
    /// @return Physical correction coordinates and Pauli letters.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections Decode(const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a polymorphic copy.
    ///
    /// @return Copied encoding instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Calibrates matching against each requested logical readout.
    ///
    /// @return True; calibration retains the requested readout parity.
    ////////////////////////////////////////////////////////////
    bool UsesReadoutParityFaultModel() const override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Applies terminal recovery before resolving ideal calibration observables.
    ///
    /// @param state Calibration state, updated by syndrome recovery and measurement.
    /// @param initialization Logical preparation used to resolve fidelity readout.
    /// @throws std::runtime_error If a terminal calibration check is not deterministic after resolution.
    ////////////////////////////////////////////////////////////
    void ResolveFaultOutcomeLogicalMeasurements(Simulator& state, const PauliEigenstate& initialization) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Maps a logical observable to selected physical representatives.
    ///
    /// @param observable Logical Pauli observable.
    /// @return Encoded physical Pauli.
    ////////////////////////////////////////////////////////////
    PauliOperator EncodeObservable(const PauliOperator& observable) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts changes in the registered syndrome history.
    ///
    /// @param state Evolved encoded state.
    /// @return Fired detector identities.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Extracts logical-reference flips for decoder training.
    ///
    /// @param state State containing logical readout.
    /// @param referenceInitialization Expected logical preparation.
    /// @return Logical Pauli correction labels.
    /// @throws std::runtime_error If a logical readout without destructive data measurements is not deterministic.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections ExtractObservableFlips(const Simulator& state, const PauliEigenstate& referenceInitialization)
        const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Encodes the ideal inverse used by fidelity readout and correction transport.
    ///
    /// @return Physical circuit mapping encoded blocks back to logical input wires.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildIdealInverseCircuit() const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads perfect terminal syndrome and transports its correction into the readout frame.
    ///
    /// @param state State containing sampled terminal syndrome measurements.
    /// @return Physical correction conjugated through the ideal inverse circuit.
    /// @throws std::runtime_error If an ancilla of a logical block has no syndrome measurement.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildReadoutCorrection(const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Expands the terminal-recovered observable in physical Pauli terms.
    ///
    /// @param observable Requested logical Pauli observable.
    /// @return Coefficient/operator pairs for its syndrome-averaged recovered expectation.
    /// @throws std::length_error If the number of terminal syndromes, 2^(distance - 1), does not fit in std::size_t.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<double, PauliOperator>> BuildRecoveredObservable(const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Cached exact recovery expansions for configured ideal observables.
    ////////////////////////////////////////////////////////////
    std::map<PauliOperator, std::vector<std::pair<double, PauliOperator>>> recoveredObservableTerms;

    ////////////////////////////////////////////////////////////
    /// @brief Returns data-qubit coordinates for one logical block.
    ///
    /// @param logicalBlockId Index of the logical block.
    /// @return Ordered physical data-qubit coordinates.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetDataQubits(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns adjacent-check ancilla coordinates for one logical block.
    ///
    /// @param logicalBlockId Index of the logical block.
    /// @return Ancilla coordinates in adjacent-check order.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetAncillaryQubits(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns configured rounds for fault-tolerant localization, else one.
    ///
    /// @param noise Noise model whose localization selects the schedule.
    /// @return Number of syndrome rounds per scheduled block.
    ////////////////////////////////////////////////////////////
    std::size_t GetEffectiveSyndromeRoundCount(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the protected physical correction axis.
    ///
    /// @return Pauli axis anticommuting with the repeated checks.
    ////////////////////////////////////////////////////////////
    char GetPrimaryCorrectionAxis() const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the selected-to-Z-check local basis change.
    ///
    /// @param logicalBlockId Index of the logical block.
    /// @return Physical basis-change circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildToCanonicalBasis(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the Z-check-to-selected local basis change.
    ///
    /// @param logicalBlockId Index of the logical block.
    /// @return Inverse physical basis-change circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildFromCanonicalBasis(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a selected physical logical Pauli representative.
    ///
    /// @param logicalBlockId Index of the logical block.
    /// @param axis Requested logical Pauli axis.
    /// @return Physical representative in the code's basis.
    /// @throws std::invalid_argument If @p axis is not X, Y or Z.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildLogicalPauliOperator(std::size_t logicalBlockId, char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds physical preparation of a logical Pauli eigenstate.
    ///
    /// @param logicalBlockId Index of the logical block.
    /// @param axis Logical preparation axis.
    /// @param plusEigen Whether to prepare the positive eigenstate.
    /// @return Physical state-preparation circuit.
    /// @throws std::invalid_argument If @p axis is not X, Y or Z.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildLogicalStatePreparation(std::size_t logicalBlockId, char axis, bool plusEigen) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds one adjacent-check syndrome round for a block.
    ///
    /// @param logicalBlockId Index of the logical block.
    /// @param registerDetectors Whether to retain detector and measurement records.
    /// @return Physical circuit for the requested syndrome round.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildSyndromeRound(std::size_t logicalBlockId, bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Builds @p roundCount syndrome rounds, interleaved across all logical blocks.
    ///
    /// @param roundCount Number of syndrome rounds.
    /// @param registerDetectors Whether to retain detector and measurement records.
    /// @return Combined physical syndrome circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildAllBlockSyndromeRounds(std::size_t roundCount, bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one logical operation and scheduled syndrome rounds.
    ///
    /// @param logicalOperation Logical gate identifier.
    /// @param operationQubits Logical operand coordinates in gate order.
    /// @param logicalCycleIndex Input cycle used to schedule syndrome rounds.
    /// @param noise Noise model selecting syndrome scheduling.
    /// @return Encoded operation and syndrome circuit stages.
    /// @throws std::invalid_argument If @p logicalOperation is empty or unsupported, or a two-qubit operation has
    ///         an odd number of operands.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitLayout> EncodeLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<QubitCoordinates>& operationQubits,
        std::size_t logicalCycleIndex,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one supported single-logical-qubit operation.
    ///
    /// @param logicalOperation Logical gate identifier.
    /// @param logicalBlockId Index of the logical block.
    /// @return Physical implementation of the gate.
    /// @throws std::invalid_argument If @p logicalOperation is not I, X, Y, Z, S or St.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeSingleQubitOperation(const std::string& logicalOperation, std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one supported two-logical-qubit operation.
    ///
    /// @param logicalOperation Logical gate identifier.
    /// @param logicalBlockIds Logical operands in gate order.
    /// @return Physical implementation of the gate.
    /// @throws std::invalid_argument If @p logicalOperation is not SWAP, CNOT, CX or CZ.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeTwoQubitOperation(
        const std::string& logicalOperation,
        std::pair<std::size_t, std::size_t> logicalBlockIds) const;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one noisy logical reset.
    ///
    /// @param resetOperation Reset operation specifying the preparation axis and sign.
    /// @param logicalBlockId Index of the logical block.
    /// @return Physical reset and preparation circuit.
    /// @throws std::invalid_argument If @p resetOperation is not a supported single-qubit reset.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeReset(const std::string& resetOperation, std::size_t logicalBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one destructive logical measurement and records its readout basis.
    ///
    /// @param measurementOperation Measurement operation specifying the Pauli axis.
    /// @param logicalBlockId Index of the logical block.
    /// @return Physical destructive measurement circuit.
    /// @throws std::invalid_argument If @p measurementOperation is not a supported single-qubit measurement.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeMeasurement(const std::string& measurementOperation, std::size_t logicalBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Builds an ideal destructive readout circuit.
    ///
    /// @param initialization Logical preparation used for fidelity readout axes.
    /// @param observable Requested Pauli readout, or empty support for fidelity.
    /// @return For fidelity, one unregistered syndrome round, the ideal inverse body and destructive data
    ///         measurements; empty for a Pauli observable, which DecodeObservableExpectations evaluates directly.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildLogicalReadoutCircuit(const PauliEigenstate& initialization, const PauliOperator& observable);

    ////////////////////////////////////////////////////////////
    /// @brief Binds syndrome records to simulator measurement cycles.
    ///
    /// Each record takes the cycle of its ancilla's measurement whose position among that ancilla's
    /// measurements equals @c ancillaOccurrence.
    ///
    /// @param state State containing the measured syndrome history.
    /// @throws std::runtime_error If an ancilla has fewer measurements than a record's occurrence requires.
    ////////////////////////////////////////////////////////////
    void EnsureSyndromeMeasurementCyclesBound(const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads one sampled syndrome sign.
    ///
    /// @param state State containing syndrome measurements.
    /// @param record Scheduled check and its measurement location.
    /// @return Sampled check eigenvalue, +1 or -1.
    /// @throws std::runtime_error If the bound measurement cycle is missing or does not contain the record's ancilla.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadSyndromeSign(const Simulator& state, const RepetitionSyndromeMeasurementRecord& record) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads a logical sign from destructive measurements.
    ///
    /// @param state State containing destructive readout measurements.
    /// @param logicalBlockId Index of the logical block.
    /// @param axis Logical Pauli axis to reconstruct.
    /// @return Logical readout eigenvalue, +1 or -1.
    /// @throws std::runtime_error If a data qubit of the logical representative has no measurement.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadLogicalSign(const Simulator& state, std::size_t logicalBlockId, char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Chooses the deterministic minimum-weight data correction.
    ///
    /// @param terminalSyndrome Adjacent-check eigenvalues in check order.
    /// @return Corrected data-site indices; equal-weight ties use lexicographic order.
    /// @throws std::invalid_argument If @p terminalSyndrome does not have distance - 1 entries.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> FindMinimumWeightBitCorrection(const std::vector<std::int8_t>& terminalSyndrome) const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves the current observable or fidelity context's logical readout axis.
    ///
    /// @param logicalQubit Logical block whose measurement is being interpreted.
    /// @param observable Explicit Pauli readout, or an empty support for fidelity.
    /// @param initialization Current preparation, with omitted qubits defaulting to +Z.
    /// @return Pauli axis used by the current logical readout.
    ////////////////////////////////////////////////////////////
    char ResolveReadoutAxis(
        const QubitCoordinates& logicalQubit,
        const PauliOperator& observable,
        const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies physical or logical Pauli corrections to logical registers.
    ///
    /// @param registers Per-decoder logical signs updated in place.
    /// @param decodedFlipsByDecoder Physical or logical Pauli corrections from each decoder.
    /// @param observable Explicit Pauli readout, or an empty support for fidelity.
    /// @param initialization Preparation identifying the current fidelity-readout basis.
    ////////////////////////////////////////////////////////////
    void ApplyLogicalCorrections(
        std::unordered_map<std::string, QubitOutcomes>& registers,
        const std::unordered_map<std::string, QubitPauliCorrections>& decodedFlipsByDecoder,
        const PauliOperator& observable,
        const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Number of data qubits per logical block.
    ////////////////////////////////////////////////////////////
    std::size_t distance = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Adjacent stabilizer check type, @c X or @c Z.
    ////////////////////////////////////////////////////////////
    char stabilizerCheckType = 'Z';

    ////////////////////////////////////////////////////////////
    /// @brief Requested repeated rounds under fault-tolerant localization.
    ////////////////////////////////////////////////////////////
    std::size_t configuredRounds = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Registered syndrome measurement metadata.
    ////////////////////////////////////////////////////////////
    mutable std::vector<RepetitionSyndromeMeasurementRecord> syndromeMeasurementRecords;

    ////////////////////////////////////////////////////////////
    /// @brief Destructive logical readout basis by block.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, char> destructiveReadoutBasisByBlock;

    ////////////////////////////////////////////////////////////
    /// @brief Expected destructive logical readout sign by block.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::int8_t> destructiveReadoutExpectedSignByBlock;

    ////////////////////////////////////////////////////////////
    /// @brief Next syndrome measurement registration ordinal.
    ////////////////////////////////////////////////////////////
    std::uint64_t nextSyndromeMeasurementOrdinal = 0;
};

#endif  // REPETITION_CODE_HPP
