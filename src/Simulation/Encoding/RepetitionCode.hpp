////////////////////////////////////////////////////////////
/// @file RepetitionCode.hpp
/// @brief Axis-specific quantum repetition-code encoding.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef REPETITIONCODE_HPP
#define REPETITIONCODE_HPP

#include "ErrorCorrectionCodeBase.hpp"
#include <Simulation/Numerics/FidelityFitting.hpp>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct RepetitionSyndromeMeasurementRecord
/// @brief Metadata for one adjacent-pair repetition-code check measurement.
////////////////////////////////////////////////////////////
struct RepetitionSyndromeMeasurementRecord {
  /// @brief Logical block containing the measured check.
  std::size_t logicalBlockId = 0;
  /// @brief Syndrome round index within the encoded logical cycle.
  std::size_t roundIndex = 0;
  /// @brief Adjacent-pair check index.
  std::size_t checkIndex = 0;
  /// @brief Left data-qubit coordinate of the check.
  QubitCoordinates leftDataQubit;
  /// @brief Right data-qubit coordinate of the check.
  QubitCoordinates rightDataQubit;
  /// @brief Ancilla coordinate used for the check.
  QubitCoordinates ancilla;
  /// @brief Encoded-layout measurement cycle recorded during construction.
  std::uint64_t encodedMeasurementCycleIndex = 0;
  /// @brief Simulator measurement-register cycle bound after evolution.
  std::uint64_t simulatorMeasurementCycle = 0;
  /// @brief Registration order among syndrome measurements.
  std::uint64_t measurementOrdinal = 0;
  /// @brief Clean predicted stabilizer sign.
  std::int8_t predictedSign = 1;
  /// @brief Detector identity exposed to decoder/fault-outcome machinery.
  Detector detectorIdentity;
};

////////////////////////////////////////////////////////////
/// @class RepetitionCode
/// @brief Repetition code with mandatory X- or Z-type adjacent checks.
///
/// Z checks protect against X faults. X checks are the local-H conjugate and
/// protect against Z faults. The optional configured round count is used only
/// when the active localization requires fault-tolerant repeated syndrome.
////////////////////////////////////////////////////////////
class RepetitionCode : public ErrorCorrectionCodeBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Fits conditional fidelity using the shared error-correction logistic policy.
    ///
    /// Retains the correction/scaling bounds, endpoint selection, and joint uncertainty
    /// procedure used by the other error-correcting encodings.
    ///
    /// @param args Canonical encoding arguments; correction metadata is supplied in request.
    /// @param request Estimator observations, correction metadata, and uncertainty settings.
    /// @return Nominal fidelity and aligned uncertainty predictions.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request);

    /// @brief Constructs an axis-specific repetition code.
    /// @param encodingArgs Canonical fields @c axis|d or @c axis|d|r.
    /// @param simulatorIdentifier Simulator backend identifier.
    RepetitionCode(
        const std::string& encodingArgs,
        const std::string& simulatorIdentifier = "StabilizerState");

    /// @brief Virtual destructor.
    ~RepetitionCode() = default;

    /// @brief Validates and canonicalizes distance, check axis, and rounds.
    /// @param encodingArgs Raw parameter text.
    /// @return Canonical @c axis|d form, with nondefault rounds appended.
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    /// @brief Encodes the configured logical circuit.
    /// @param noise Active localization/noise policy.
    void EncodeCircuit(Noise& noise) override;

    /// @brief Prepares ideal encoded logical Pauli eigenstates.
    /// @param initializationState Logical Pauli eigenstates.
    /// @param noise Active noise object.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @return Prepared encoded state.
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    /// @brief Decodes destructive data measurements for each configured decoder.
    /// @param decoding Decoder registry.
    /// @param state State after destructive readout.
    /// @param observable Requested logical observable.
    /// @param initialization Preparation reference; configured readout metadata determines the axes.
    /// @return Corrected logical registers keyed by decoder.
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) override;

    /// @brief Decodes ideal logical observable expectations.
    /// @param decoding Decoder registry.
    /// @param state Encoded body state.
    /// @param initialization Expected logical preparation.
    /// @param observable Requested logical Pauli observable.
    /// @return Corrected expectation by decoder.
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override;

    /// @brief Reconstructs minimum-weight native physical corrections.
    /// @param defects Fired detector identities; terminal syndrome is read from @p state.
    /// @param state Simulator containing terminal syndrome measurements.
    /// @return Physical correction coordinates and Pauli letters.
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> Decode(
        const std::vector<Detector>& defects,
        const Simulator& state) const;

    /// @brief Creates a polymorphic copy.
    /// @return Copied encoding instance.
    std::unique_ptr<EncodingBase> Clone() const override;

  protected:
    /// @brief Maps a logical observable to selected physical representatives.
    /// @param observable Logical Pauli observable.
    /// @return Encoded physical Pauli.
    PauliOperator EncodeObservable(const PauliOperator& observable) const override;

    /// @brief Extracts changes in the registered syndrome history.
    /// @param state Evolved encoded state.
    /// @return Fired detector identities.
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override;

    /// @brief Extracts logical-reference flips for decoder training.
    /// @param state State containing logical readout.
    /// @param referenceInitialization Expected logical preparation.
    /// @return Logical Pauli correction labels.
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override;

  private:
    /// @brief Returns data-qubit coordinates for one logical block.
    std::vector<QubitCoordinates> GetDataQubits(std::size_t logicalBlockId) const;
    /// @brief Returns adjacent-check ancilla coordinates for one logical block.
    std::vector<QubitCoordinates> GetAncillaryQubits(std::size_t logicalBlockId) const;
    /// @brief Returns configured rounds for fault-tolerant localization, else one.
    std::size_t GetEffectiveSyndromeRoundCount(const Noise& noise) const;
    /// @brief Returns the protected physical correction axis.
    char GetPrimaryCorrectionAxis() const;
    /// @brief Builds the selected-to-Z-check local basis change.
    CircuitLayout BuildToCanonicalBasis(std::size_t logicalBlockId) const;
    /// @brief Builds the Z-check-to-selected local basis change.
    CircuitLayout BuildFromCanonicalBasis(std::size_t logicalBlockId) const;
    /// @brief Builds a selected physical logical Pauli representative.
    PauliOperator BuildLogicalPauliOperator(
        std::size_t logicalBlockId,
        char axis) const;
    /// @brief Builds physical preparation of a logical Pauli eigenstate.
    CircuitLayout BuildLogicalStatePreparation(
        std::size_t logicalBlockId,
        char axis,
        bool plusEigen) const;
    /// @brief Builds one adjacent-check syndrome round for a block.
    CircuitLayout BuildSyndromeRound(
        std::size_t logicalBlockId,
        std::size_t roundIndex,
        bool registerDetectors);
    /// @brief Builds all configured rounds for every logical block.
    CircuitLayout BuildAllBlockSyndromeRounds(
        std::size_t roundCount,
        bool registerDetectors);
    /// @brief Encodes one logical operation and scheduled syndrome rounds.
    std::vector<CircuitLayout> EncodeLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<QubitCoordinates>& operationQubits,
        std::size_t logicalCycleIndex,
        const Noise& noise);
    /// @brief Encodes one supported single-logical-qubit operation.
    CircuitLayout EncodeSingleQubitOperation(
        const std::string& logicalOperation,
        std::size_t logicalBlockId) const;
    /// @brief Encodes one supported two-logical-qubit operation.
    CircuitLayout EncodeTwoQubitOperation(
        const std::string& logicalOperation,
        std::pair<std::size_t, std::size_t> logicalBlockIds) const;
    /// @brief Encodes one noisy logical reset.
    CircuitLayout EncodeReset(
        const std::string& resetOperation,
        std::size_t logicalBlockId);
    /// @brief Encodes one noisy destructive logical measurement.
    CircuitLayout EncodeMeasurement(
        const std::string& measurementOperation,
        std::size_t logicalBlockId);
    /// @brief Builds an ideal destructive readout circuit.
    CircuitLayout BuildLogicalReadoutCircuit(
        const PauliEigenstate& initialization,
        const PauliOperator& observable);
    /// @brief Binds syndrome records to simulator measurement cycles.
    void EnsureSyndromeMeasurementCyclesBound(const Simulator& state) const;
    /// @brief Reads one sampled syndrome sign.
    std::int8_t ReadSyndromeSign(
        const Simulator& state,
        const RepetitionSyndromeMeasurementRecord& record) const;
    /// @brief Reads a logical sign from destructive measurements.
    std::int8_t ReadLogicalSign(
        const Simulator& state,
        std::size_t logicalBlockId,
        char axis) const;
    /// @brief Chooses the deterministic minimum-weight data correction.
    std::vector<std::size_t> FindMinimumWeightBitCorrection(
        const std::vector<std::int8_t>& terminalSyndrome) const;
    /// @brief Applies physical or logical Pauli corrections to logical registers.
    void ApplyLogicalCorrections(
        std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>>& registers,
        const std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>>& decodedFlipsByDecoder,
        const PauliOperator& observable) const;

    /// @brief Number of data qubits per logical block.
    std::size_t distance = 0;
    /// @brief Adjacent stabilizer check type, @c X or @c Z.
    char stabilizerCheckType = 'Z';
    /// @brief Requested repeated rounds under fault-tolerant localization.
    std::size_t configuredRounds = 0;
    /// @brief Registered syndrome measurement metadata.
    mutable std::vector<RepetitionSyndromeMeasurementRecord> syndromeMeasurementRecords;
    /// @brief Destructive logical readout basis by block.
    std::unordered_map<std::size_t, char> destructiveReadoutBasisByBlock;
    /// @brief Expected destructive logical readout sign by block.
    std::unordered_map<std::size_t, std::int8_t> destructiveReadoutExpectedSignByBlock;
    /// @brief Whether syndrome records are bound to simulator cycles.
    mutable bool syndromeCycleBindingComplete = false;
    /// @brief Next syndrome measurement registration ordinal.
    std::uint64_t nextSyndromeMeasurementOrdinal = 0;
};

#endif
