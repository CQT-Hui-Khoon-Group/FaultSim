////////////////////////////////////////////////////////////
/// @file FourTwoTwoCode.hpp
/// @brief Replicated-logical implementation of the [[4,2,2]] error-detecting code.
///
/// The exposed logical block uses both internal logical qubits of the four-data-qubit
/// code in the same state. Only the XXXX and ZZZZ stabilizers are measured; internal
/// replica disagreement is evaluated by logical readout and is not a third check.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FOURTWOTWOCODE_HPP
#define FOURTWOTWOCODE_HPP

#include "ErrorCorrectionCodeBase.hpp"
#include <Simulation/Numerics/FidelityFitting.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct FourTwoTwoSyndromeMeasurementRecord
/// @brief Metadata for one measured XXXX or ZZZZ stabilizer.
////////////////////////////////////////////////////////////
struct FourTwoTwoSyndromeMeasurementRecord {
  /// @brief Exposed logical block containing the check.
  std::size_t logicalBlockId = 0;
  /// @brief Repeated noisy-syndrome round index.
  std::size_t roundIndex = 0;
  /// @brief Stabilizer axis, either @c X or @c Z.
  char checkAxis = 'Z';
  /// @brief Ancilla measured for this stabilizer.
  QubitCoordinates ancilla;
  /// @brief Encoded-layout measurement cycle recorded during construction.
  std::uint64_t encodedMeasurementCycleIndex = 0;
  /// @brief Simulator measurement-register cycle bound after evolution.
  std::uint64_t simulatorMeasurementCycle = 0;
  /// @brief Registration order among noisy syndrome measurements.
  std::uint64_t measurementOrdinal = 0;
  /// @brief Detector identity exposed to decoder/fault-outcome machinery.
  Detector detectorIdentity;
};

////////////////////////////////////////////////////////////
/// @class FourTwoTwoCode
/// @brief One-exposed-logical-qubit view of the [[4,2,2]] code.
///
/// Each block has four data qubits and two check ancillas. The two internal logical
/// qubits are prepared identically and receive the same supported logical operations.
/// Protocol rejection is based only on the XXXX and ZZZZ checks.
////////////////////////////////////////////////////////////
class FourTwoTwoCode : public ErrorCorrectionCodeBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Interpolates measured proposal acceptance with a shape-preserving cubic (PCHIP).
    ///
    /// Anchors zero-fault acceptance at one, ignores zero-attempt observations, and
    /// preserves local rises, falls, and plateaus without overshoot between knots.
    /// Beyond the last observed fault count, holds its acceptance fraction constant;
    /// this boundary convention is not an inferred physical asymptote. Sparse knots
    /// do not establish unsampled tail behavior. No predictor uncertainty is propagated.
    ///
    /// @param args Encoding arguments; must be empty for this parameter-free code.
    /// @param circuitConfig Concrete constituent circuit identifier.
    /// @param successesByFaultCount Accepted proposal counts keyed by sampled fault count.
    /// @param trialsByFaultCount Corresponding total proposal counts, including rejections.
    /// @return Bounded acceptance probability as a function of fault count.
    /// @throws std::invalid_argument If counts are inconsistent, duplicated, non-finite,
    ///         or contain no positive-fault observation with positive attempts.
    ////////////////////////////////////////////////////////////
    static std::function<double(std::size_t)> GetAcceptancePredictor(
        const std::string& args,
        const std::string& circuitConfig,
        const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
        const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount);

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

    /// @brief Constructs the parameter-free code.
    /// @param encodingArgs Text inside optional parentheses; must be empty.
    /// @param simulatorIdentifier Simulator backend identifier.
    FourTwoTwoCode(
        const std::string& encodingArgs,
        const std::string& simulatorIdentifier = "StabilizerState");

    /// @brief Virtual destructor.
    ~FourTwoTwoCode() = default;

    /// @brief Validates that no encoding arguments were supplied.
    /// @param encodingArgs Raw parameter text.
    /// @return Empty canonical parameter text.
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    /// @brief Reports protocol-level rejection support.
    /// @return Always @c true.
    static bool CheckRejectionSupport();

    /// @brief Encodes the active logical circuit and readout circuits.
    /// @param noise Active localization/noise policy.
    void EncodeCircuit(Noise& noise) override;

    /// @brief Prepares both internal logical qubits in the requested state.
    /// @param initializationState Logical Pauli eigenstates.
    /// @param noise Active noise object.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @return Ideal encoded simulator state.
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    /// @brief Decodes destructive readout with replica disagreement as failure.
    /// @param decoding Decoder registry; only Native is supported.
    /// @param state State after destructive measurement.
    /// @param observable Requested logical observable.
    /// @param initialization Preparation reference; configured readout metadata determines the axes.
    /// @return Native logical measurement register.
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) override;

    /// @brief Evaluates the exact projector onto both replicated logical eigenspaces.
    /// @param decoding Decoder registry; only Native is supported.
    /// @param state Encoded state before ideal observable readout.
    /// @param initialization Logical initialization reference.
    /// @param observable Requested logical observable.
    /// @return Effective expectation consumed by the common trial mapping.
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override;

    /// @brief Creates a polymorphic copy.
    /// @return Copied encoding instance.
    std::unique_ptr<EncodingBase> Clone() const override;

  protected:
    /// @brief Maps an exposed logical observable to both internal representatives.
    /// @param observable Exposed logical Pauli.
    /// @return Physical Pauli acting on both replicas.
    PauliOperator EncodeObservable(const PauliOperator& observable) const override;

    /// @brief Returns noisy syndrome checks whose sampled sign is negative.
    /// @param state Evolved encoded state.
    /// @return Fired detector identities.
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override;

    /// @brief Reports logical-reference flips for fault-outcome generation.
    /// @param state Evolved state.
    /// @param referenceInitialization Expected logical preparation.
    /// @return Logical coordinates marked as flipped.
    std::unordered_map<QubitCoordinates, std::vector<char>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Conditions noisy and ideal closing syndrome checks on positive XXXX/ZZZZ signs.
    /// @param state Prepared state updated to the passing trajectory when possible.
    /// @param initialization Logical preparation reference.
    /// @param faultConfiguration Fault configuration applied to the noisy body.
    /// @param noise Configured noise and placement policy.
    /// @param endingCycleIndex Exclusive end of the body before observable readout.
    /// @return Product of the conditional probabilities of all passing syndrome checks.
    ////////////////////////////////////////////////////////////
    double EvolveAttemptAndConditionOnAcceptance(
        Simulator& state,
        const PauliEigenstate& initialization,
        const SampledFaultConfiguration& faultConfiguration,
        Noise& noise,
        std::size_t endingCycleIndex) const override;

  private:
    /// @brief Returns the four data coordinates for a block.
    std::vector<QubitCoordinates> GetDataQubits(std::size_t logicalBlockId) const;
    /// @brief Returns the XXXX-check ancilla coordinate.
    QubitCoordinates GetXAncilla(std::size_t logicalBlockId) const;
    /// @brief Returns the ZZZZ-check ancilla coordinate.
    QubitCoordinates GetZAncilla(std::size_t logicalBlockId) const;
    /// @brief Builds one internal logical Pauli representative.
    PauliOperator BuildInternalLogicalPauli(
        std::size_t logicalBlockId,
        std::size_t internalLogicalIndex,
        char axis) const;
    /// @brief Builds the product of the same Pauli on both internal logical qubits.
    PauliOperator BuildReplicatedLogicalPauli(std::size_t logicalBlockId, char axis) const;
    /// @brief Builds physical preparation of a replicated logical Pauli eigenstate.
    CircuitLayout BuildReplicatedStatePreparation(
        std::size_t logicalBlockId,
        char axis,
        bool plusEigen) const;
    /// @brief Builds one simultaneous XXXX/ZZZZ syndrome round for a block.
    CircuitLayout BuildSyndromeRound(
        std::size_t logicalBlockId,
        std::size_t roundIndex,
        bool registerDetectors);
    /// @brief Builds syndrome rounds for every exposed logical block.
    CircuitLayout BuildAllBlockSyndromeRounds(
        std::size_t roundCount,
        bool registerDetectors);
    /// @brief Returns two noisy rounds for fault-tolerant localization, else zero.
    std::size_t GetNoisySyndromeRoundCount(const Noise& noise) const;
    /// @brief Encodes one logical operation and any required noisy checks.
    std::vector<CircuitLayout> EncodeLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<QubitCoordinates>& operationQubits,
        std::size_t logicalCycleIndex,
        const Noise& noise);
    /// @brief Encodes one supported single-logical-qubit Clifford operation.
    CircuitLayout EncodeSingleQubitOperation(
        const std::string& logicalOperation,
        std::size_t logicalBlockId) const;
    /// @brief Encodes one supported two-logical-qubit Clifford operation.
    CircuitLayout EncodeTwoQubitOperation(
        const std::string& logicalOperation,
        std::pair<std::size_t, std::size_t> logicalBlockIds) const;
    /// @brief Encodes a noisy logical reset operation.
    CircuitLayout EncodeReset(
        const std::string& resetOperation,
        std::size_t logicalBlockId);
    /// @brief Encodes a noisy destructive logical measurement.
    CircuitLayout EncodeMeasurement(
        const std::string& measurementOperation,
        std::size_t logicalBlockId);
    /// @brief Builds a destructive readout layout for a configuration.
    CircuitLayout BuildLogicalReadoutCircuit(
        const PauliEigenstate& initialization,
        const PauliOperator& observable);
    /// @brief Binds registered syndrome records to simulator measurement cycles.
    void EnsureSyndromeMeasurementCyclesBound(const Simulator& state) const;
    /// @brief Reads the sampled sign of one syndrome record.
    std::int8_t ReadSyndromeSign(
        const Simulator& state,
        const FourTwoTwoSyndromeMeasurementRecord& record) const;
    /// @brief Reads one internal logical Pauli sign from destructive data measurements.
    std::int8_t ReadInternalLogicalSign(
        const Simulator& state,
        std::size_t logicalBlockId,
        std::size_t internalLogicalIndex,
        char axis) const;
    /// @brief Reads a replicated sign and maps disagreement to the opposite target sign.
    std::int8_t ReadReplicatedLogicalSign(
        const Simulator& state,
        std::size_t logicalBlockId,
        char axis,
        std::int8_t expectedSign) const;
    /// @brief Evaluates the joint two-replica projector for a logical observable.
    double EvaluateReplicatedObservableProjector(
        const Simulator& state,
        const PauliOperator& observable) const;
    /// @brief Evaluates the full replicated initialization projector.
    double EvaluateReplicatedInitializationProjector(
        const Simulator& state,
        const PauliEigenstate& initialization) const;

    /// @brief Registered noisy syndrome measurements.
    mutable std::vector<FourTwoTwoSyndromeMeasurementRecord> syndromeMeasurementRecords;
    /// @brief Ideal terminal XXXX/ZZZZ circuit used by the acceptance hook.
    CircuitLayout idealClosingSyndromeCircuit;
    /// @brief Destructive readout basis by exposed logical block.
    std::unordered_map<std::size_t, char> destructiveReadoutBasisByBlock;
    /// @brief Expected destructive readout sign by exposed logical block.
    std::unordered_map<std::size_t, std::int8_t> destructiveReadoutExpectedSignByBlock;
    /// @brief Whether syndrome records are currently bound to simulator cycles.
    mutable bool syndromeCycleBindingComplete = false;
    /// @brief Next syndrome measurement registration ordinal.
    std::uint64_t nextSyndromeMeasurementOrdinal = 0;
};

#endif
