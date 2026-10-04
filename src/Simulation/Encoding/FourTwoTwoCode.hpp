////////////////////////////////////////////////////////////
/// @file FourTwoTwoCode.hpp
/// @brief Data-plus-gauge implementation of the [[4,2,2]] error-detecting code.
///
/// Each input wire occupies four data qubits and two reusable check ancillas. The
/// first internal logical qubit carries data; the second is an unobserved gauge.
/// Protected Clifford gadgets and flagged stabilizer checks share the ancillas.
/// A configurable number of periodic noisy checks complements the ideal closing round.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FOUR_TWO_TWO_CODE_HPP
#define FOUR_TWO_TWO_CODE_HPP

#include "ErrorCorrectionCodeBase.hpp"
#include <Simulation/Numerics/FidelityFitting.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct FourTwoTwoSyndromeMeasurementRecord
/// @brief Metadata for a stabilizer, flag, preparation, or rotation-gadget check.
////////////////////////////////////////////////////////////
struct FourTwoTwoSyndromeMeasurementRecord {

  ////////////////////////////////////////////////////////////
  /// @brief Exposed logical block containing the check.
  ////////////////////////////////////////////////////////////
  std::size_t logicalBlockId = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Repeated noisy-syndrome round index.
  ////////////////////////////////////////////////////////////
  std::size_t roundIndex = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Stabilizer axis, either @c X or @c Z.
  ////////////////////////////////////////////////////////////
  char checkAxis = 'Z';

  ////////////////////////////////////////////////////////////
  /// @brief Check purpose; all recorded checks require the positive outcome.
  ////////////////////////////////////////////////////////////
  std::string checkRole = "syndrome";

  ////////////////////////////////////////////////////////////
  /// @brief Ancilla measured for this stabilizer.
  ////////////////////////////////////////////////////////////
  QubitCoordinates ancilla;

  ////////////////////////////////////////////////////////////
  /// @brief Encoded-layout measurement cycle recorded during construction.
  ////////////////////////////////////////////////////////////
  std::uint64_t encodedMeasurementCycleIndex = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Simulator measurement-register cycle bound after evolution.
  ////////////////////////////////////////////////////////////
  std::uint64_t simulatorMeasurementCycle = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Registration order among noisy syndrome measurements.
  ////////////////////////////////////////////////////////////
  std::uint64_t measurementOrdinal = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Detector identity exposed to decoder/fault-outcome machinery.
  ////////////////////////////////////////////////////////////
  Detector detectorIdentity;
};

////////////////////////////////////////////////////////////
/// @class FourTwoTwoCode
/// @brief One-exposed-logical-qubit view of the [[4,2,2]] code.
///
/// Each block has four data qubits and two check ancillas. Logical operations act
/// on the data subsystem, with arbitrary gauge evolution excluded from fidelity.
/// Mandatory gadget checks are retained even when periodic syndrome rounds are off.
/// FourTwoTwoCode(r) requests r periodic syndrome rounds, defaulting to two.
/// Fault-tolerant localizations insert them after eligible single-/two-qubit
/// operations on touched blocks; each complete attempt has one ideal closing round.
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
    /// @param args Positive periodic syndrome-round count; empty selects two.
    /// @param circuitConfig Concrete constituent circuit identifier.
    /// @param successesByFaultCount Accepted proposal counts keyed by sampled fault count.
    /// @param trialsByFaultCount Corresponding total proposal counts, including rejections.
    /// @return Bounded acceptance probability as a function of fault count.
    /// @throws std::invalid_argument If encoding/circuit arguments are invalid, counts are
    ///         inconsistent, duplicated, non-finite, or contain no positive-fault
    ///         observation with positive attempts.
    ////////////////////////////////////////////////////////////
    static std::function<double(std::size_t)> GetAcceptancePredictor(
        const std::string& args,
        const std::string& circuitConfig,
        const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
        const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount);

    ////////////////////////////////////////////////////////////
    /// @brief Fits a protected robust conditional-fidelity decay for accepted executions.
    ///
    /// The audited restart gadget protects one circuit fault conditional on acceptance;
    /// this is not a change to the advertised distance two. Uses common density/scaling
    /// constraints, a supported-zero or assumed-0.5 asymptote, and paired bounded
    /// likelihood/penalty uncertainty. No channel-specific constants or reference data.
    ///
    /// @param args Canonical syndrome-round count; unused by the shared fidelity fitting policy.
    /// @param request Estimator observations, unconditional fault density, scaling and uncertainty settings.
    /// @return Nominal fidelity and aligned uncertainty predictions.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs the code with a configurable periodic syndrome-round count.
    ///
    /// Periodic checks are inserted only for localizations requiring fault tolerance.
    /// The canonical identifier always includes the count, including the default two.
    /// Mandatory gadget/preparation checks and the one ideal closing round are independent.
    ///
    /// @param encodingArgs Positive integer repetition count; empty selects two.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @throws std::invalid_argument If the repetition count is not a positive integer.
    ////////////////////////////////////////////////////////////
    FourTwoTwoCode(
        const std::string& encodingArgs,
        const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor.
    ////////////////////////////////////////////////////////////
    ~FourTwoTwoCode() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Validates and canonicalizes the periodic syndrome-round count.
    ///
    /// Removes whitespace before parsing a single positive integer. Empty input
    /// selects the default two; extra fields and fractional counts are invalid.
    ///
    /// @param encodingArgs Raw parameter text inside optional encoding parentheses.
    /// @return Positive integer text without leading zeros; empty input becomes @c 2.
    /// @throws std::invalid_argument If the argument is zero, malformed, or exceeds std::size_t.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Reports protocol-level rejection support.
    /// @return Always @c true.
    ////////////////////////////////////////////////////////////
    static bool CheckRejectionSupport();

    ////////////////////////////////////////////////////////////
    /// @brief Encodes the active logical circuit and readout circuits.
    ///
    /// @param noise Active localization/noise policy.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the data eigenstate with a disposable known gauge state.
    ///
    /// @param initializationState Logical Pauli eigenstates.
    /// @param noise Active noise object.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @return Ideal encoded simulator state.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes destructive data readout without measuring gauge fidelity.
    ///
    /// @param decoding Decoder registry; only Native is supported.
    /// @param state State after destructive measurement.
    /// @param observable Requested logical observable.
    /// @param initialization Preparation reference; configured readout metadata determines the axes.
    /// @return Native logical measurement register.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) override;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the data projector tensored with identity on the gauge.
    ///
    /// @param decoding Decoder registry; only Native is supported.
    /// @param state Encoded state before ideal observable readout.
    /// @param initialization Logical initialization reference.
    /// @param observable Requested logical observable.
    /// @return Effective expectation consumed by the common trial mapping.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a polymorphic copy.
    /// @return Copied encoding instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

  protected:

    ////////////////////////////////////////////////////////////
    /// @brief Maps an exposed logical observable to the data representative.
    ///
    /// @param observable Exposed logical Pauli.
    /// @return Physical Pauli acting trivially on the gauge subsystem.
    ////////////////////////////////////////////////////////////
    PauliOperator EncodeObservable(const PauliOperator& observable) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns noisy syndrome checks whose sampled sign is negative.
    ///
    /// @param state Evolved encoded state.
    /// @return Fired detector identities.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports logical-reference flips for fault-outcome generation.
    ///
    /// @param state Evolved state.
    /// @param referenceInitialization Expected logical preparation.
    /// @return Logical coordinates marked as flipped.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Conditions noisy and ideal closing syndrome checks on positive XXXX/ZZZZ signs.
    ///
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

    ////////////////////////////////////////////////////////////
    /// @brief Periodic noisy syndrome repetitions requested by the encoding identifier.
    ///
    /// Applies per eligible operation and touched block, not once per complete circuit.
    /// Defaults to two; localizations not requiring fault tolerance omit these rounds.
    /// The mandatory gadget/preparation checks and ideal closing round are not counted here.
    ////////////////////////////////////////////////////////////
    std::size_t configuredSyndromeRounds;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the four data coordinates for a block.
    ///
    /// @param logicalBlockId Block in input-wire order.
    /// @return Four physical data coordinates.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetDataQubits(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the XXXX-check ancilla coordinate.
    ///
    /// @param logicalBlockId Block in input-wire order.
    /// @return First reusable ancilla coordinate.
    ////////////////////////////////////////////////////////////
    QubitCoordinates GetXAncilla(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the ZZZZ-check ancilla coordinate.
    ///
    /// @param logicalBlockId Block in input-wire order.
    /// @return Second reusable ancilla coordinate.
    ////////////////////////////////////////////////////////////
    QubitCoordinates GetZAncilla(std::size_t logicalBlockId) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds one internal logical Pauli representative.
    ///
    /// @param logicalBlockId Block in input-wire order.
    /// @param internalLogicalIndex Zero for data, one for gauge.
    /// @param axis Pauli axis X, Y, or Z.
    /// @return Signed physical representative.
    ////////////////////////////////////////////////////////////
    PauliOperator BuildInternalLogicalPauli(
        std::size_t logicalBlockId,
        std::size_t internalLogicalIndex,
        char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds verified data preparation; gauge is initialized but never scored.
    ///
    /// @param logicalBlockId Block to initialize.
    /// @param axis Requested data Pauli eigenbasis.
    /// @param plusEigen Whether the target eigenvalue is positive.
    /// @param registerDetectors Whether to register checks in the noisy body.
    /// @return Reset, verification, and basis-change circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildDataStatePreparation(
        std::size_t logicalBlockId,
        char axis,
        bool plusEigen,
        bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Appends a positive-Z check and optionally registers its occurrence.
    ///
    /// Every use of a shared ancilla is recorded, including non-syndrome checks,
    /// so detector binding cannot confuse gadget and syndrome measurements.
    ///
    /// @param circuit Layout receiving the measurement.
    /// @param block Logical block owning the check.
    /// @param ancilla Physical measured qubit.
    /// @param axis Detector family associated with the check.
    /// @param role Diagnostic purpose of the check.
    /// @param round Syndrome repetition index, or zero for other checks.
    /// @param registerDetectors Whether to retain noisy-body detector metadata.
    ////////////////////////////////////////////////////////////
    void AppendCheckMeasurement(
        CircuitLayout& circuit, std::size_t block, const QubitCoordinates& ancilla,
        char axis, const std::string& role, std::size_t round, bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Expands a fixed Pauli-pair rotation into existing Clifford primitives.
    ///
    /// ZZ and YY use +pi/2; XX uses -pi/2, matching the published gadget.
    /// No new simulator operation, runtime parsing, or atomic-noise assumption is used.
    ///
    /// @param circuit Layout receiving the expansion.
    /// @param axis Pauli axis X, Y, or Z.
    /// @param first First physical operand.
    /// @param second Second physical operand.
    ////////////////////////////////////////////////////////////
    void AppendPhysicalRotation(
        CircuitLayout& circuit, char axis, const QubitCoordinates& first, const QubitCoordinates& second) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a protected logical Z(+pi/2) or X(-pi/2) rotation.
    ///
    /// Prepares the shared ancillas in a Bell state, uses Gerhard--Brun Figures
    /// 4(a)/5(a) and Table I, then measures the product-state ancillas separately.
    /// The complete lifecycle ends before either ancilla is reused for a syndrome.
    ///
    /// @param block Data block on which to act.
    /// @param axis Logical rotation axis X or Z.
    /// @param registerDetectors Whether to register noisy gadget measurements.
    /// @return Primitive circuit including required checks and Pauli corrections.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildProtectedRotation(std::size_t block, char axis, bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Builds sequential flagged XXXX and ZZZZ checks with two shared ancillas.
    ///
    /// @param logicalBlockId Block to check.
    /// @param roundIndex Repetition index for detector metadata.
    /// @param registerDetectors Whether to register noisy-body checks.
    /// @return Checks with explicit reset and flag measurements.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildSyndromeRound(
        std::size_t logicalBlockId,
        std::size_t roundIndex,
        bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Builds syndrome rounds for every exposed logical block.
    ///
    /// @param roundCount Number of repeated check pairs.
    /// @param registerDetectors Whether to register noisy-body checks.
    /// @return Interleaved independent-block check circuits.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildAllBlockSyndromeRounds(
        std::size_t roundCount,
        bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured noisy rounds for fault-tolerant localization, else zero.
    ///
    /// This is a per-site repetition count. Mandatory gadget/preparation checks
    /// and the additional ideal closing round do not use this count.
    ///
    /// @param noise Active localization policy.
    /// @return Configured periodic repetitions, or zero when fault tolerance is not required.
    ////////////////////////////////////////////////////////////
    std::size_t GetNoisySyndromeRoundCount(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one logical operation and any required noisy checks.
    ///
    /// Eligible single-/two-qubit operations append the configured syndrome rounds
    /// on touched blocks. Measurement, reset, and cycle-zero initialization paths
    /// do not append these periodic rounds; their mandatory checks remain intact.
    ///
    /// @param logicalOperation Input operation identifier.
    /// @param operationQubits Logical operands in execution order.
    /// @param logicalCycleIndex Input cycle; zero denotes noisy initialization.
    /// @param noise Active localization policy.
    /// @return Parallel layouts for independent logical operations.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitLayout> EncodeLogicalOperation(
        const std::string& logicalOperation,
        const std::vector<QubitCoordinates>& operationQubits,
        std::size_t logicalCycleIndex,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one supported single-logical-qubit Clifford operation.
    ///
    /// @param logicalOperation Input Clifford identifier.
    /// @param logicalBlockId Data block to operate on.
    /// @param registerDetectors Whether to register noisy gadget measurements.
    /// @return Physical Clifford layout with mandatory gadget checks.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeSingleQubitOperation(
        const std::string& logicalOperation,
        std::size_t logicalBlockId,
        bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes one supported two-logical-qubit Clifford operation.
    ///
    /// @param logicalOperation Input two-qubit identifier.
    /// @param logicalBlockIds Ordered control/target block IDs.
    /// @param registerDetectors Whether to register noisy gadget measurements.
    /// @return Physical layout; transversal CNOT may also evolve the gauge pair.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeTwoQubitOperation(
        const std::string& logicalOperation,
        std::pair<std::size_t, std::size_t> logicalBlockIds,
        bool registerDetectors);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a noisy logical reset operation.
    ///
    /// @param resetOperation Input reset identifier.
    /// @param logicalBlockId Data block to reset.
    /// @return Verified data preparation circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeReset(
        const std::string& resetOperation,
        std::size_t logicalBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a noisy destructive logical measurement.
    ///
    /// @param measurementOperation Input Pauli measurement identifier.
    /// @param logicalBlockId Data block to measure.
    /// @return Measurements of the data representative only.
    ////////////////////////////////////////////////////////////
    CircuitLayout EncodeMeasurement(
        const std::string& measurementOperation,
        std::size_t logicalBlockId);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a destructive readout layout for a configuration.
    ///
    /// @param initialization Ideal input eigenstates.
    /// @param observable Requested Pauli, or empty for inverse-circuit fidelity.
    /// @return Ideal inverse computation and data readout, when required.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildLogicalReadoutCircuit(
        const PauliEigenstate& initialization,
        const PauliOperator& observable);

    ////////////////////////////////////////////////////////////
    /// @brief Binds registered syndrome records to simulator measurement cycles.
    ///
    /// @param state Evolved state containing noisy-body measurements.
    ////////////////////////////////////////////////////////////
    void EnsureSyndromeMeasurementCyclesBound(const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads the sampled sign of one syndrome record.
    ///
    /// @param state Evolved state containing measurement outcomes.
    /// @param record Bound check occurrence.
    /// @return Positive or negative eigenvalue, ignoring random-outcome magnitude.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadSyndromeSign(
        const Simulator& state,
        const FourTwoTwoSyndromeMeasurementRecord& record) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads one internal logical Pauli sign from destructive data measurements.
    ///
    /// @param state State after data measurement.
    /// @param logicalBlockId Block whose representative was measured.
    /// @param internalLogicalIndex Internal representative index, zero for scored data.
    /// @param axis Pauli axis of the representative.
    /// @return Product of constituent outcomes including the representative sign.
    ////////////////////////////////////////////////////////////
    std::int8_t ReadInternalLogicalSign(
        const Simulator& state,
        std::size_t logicalBlockId,
        std::size_t internalLogicalIndex,
        char axis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the requested data observable projector, ignoring the gauge.
    ///
    /// @param state State before destructive readout.
    /// @param observable Requested signed logical Pauli.
    /// @return Probability of the requested eigenspace.
    ////////////////////////////////////////////////////////////
    double EvaluateDataObservableProjector(
        const Simulator& state,
        const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the joint data initialization projector, retaining correlations.
    ///
    /// @param state State after ideal inverse computation.
    /// @param initialization Target input eigenstates.
    /// @return Joint data fidelity, not a product of marginal fidelities.
    ////////////////////////////////////////////////////////////
    double EvaluateDataInitializationProjector(
        const Simulator& state,
        const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Registered noisy syndrome measurements.
    ////////////////////////////////////////////////////////////
    mutable std::vector<FourTwoTwoSyndromeMeasurementRecord> syndromeMeasurementRecords;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal terminal XXXX/ZZZZ circuit used by the acceptance hook.
    ////////////////////////////////////////////////////////////
    CircuitLayout idealClosingSyndromeCircuit;

    ////////////////////////////////////////////////////////////
    /// @brief Destructive readout basis by exposed logical block.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, char> destructiveReadoutBasisByBlock;

    ////////////////////////////////////////////////////////////
    /// @brief Whether syndrome records are currently bound to simulator cycles.
    ////////////////////////////////////////////////////////////
    mutable bool syndromeCycleBindingComplete = false;

    ////////////////////////////////////////////////////////////
    /// @brief Next syndrome measurement registration ordinal.
    ////////////////////////////////////////////////////////////
    std::uint64_t nextSyndromeMeasurementOrdinal = 0;
};

#endif
