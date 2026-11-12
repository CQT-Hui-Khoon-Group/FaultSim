////////////////////////////////////////////////////////////
/// @file CliNR.hpp
/// @brief Implementation of the CliNR (Clifford Noise Reduction) encoding scheme.
///
/// This header declares FaultSim's CliNR variant, inspired by the protocol in
/// "Low-cost noise reduction for Clifford circuits" by Delfosse and Tham (2025, arXiv:2407.06583).
/// It provides noise reduction for Clifford circuits using gate teleportation and
/// random stabilizer measurements, with project-specific parameter-selection rules.
///
/// Parent identifier forms are `CliNR(overhead)` and `CliNR(overhead|a:b)`. Simulation resolves
/// them into concrete `CliNR(t|i)` identifiers, where @c t is the subcircuit count and @c i is the
/// stabilizer-set index. Random stabilizers are generated from the concrete circuit, subcircuit count,
/// stabilizer-set index, and subcircuit index alone, so every parent that resolves to the same values
/// shares them on every machine.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CLINR_HPP
#define CLINR_HPP

#include <Simulation/Numerics/FidelityFitting.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "EncodingBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Default number of random stabilizer-set indices (1 to N inclusive) when
///        a parent request specifies only its overhead, for example @c CliNR(2).
////////////////////////////////////////////////////////////
inline constexpr std::size_t NUM_RAND_STABILIZER_SETS = 5;

////////////////////////////////////////////////////////////
/// @brief Numerically derived scale in the CliNR subcircuit-count estimate.
////////////////////////////////////////////////////////////
inline constexpr double CLI_NR_NUMERICALLY_DERIVED_SUBCIRCUIT_SCALE = 12.0;

// Forward Declaration
class Noise;
class Decoding;
class StabilizerState;

////////////////////////////////////////////////////////////
/// @class CliNR
/// @brief Implements the CliNR (Clifford Noise Reduction) encoding scheme.
///
/// CliNR reduces noise in Clifford circuits by splitting them into sub-circuits,
/// implementing gates via teleportation, and using random stabilizer measurements
/// for fault detection. It uses 3n + 1 qubits: three n-qubit blocks and one
/// verification ancilla reused across the random stabilizer checks.
///
/// CliNR reports its results under the Native decoder identifier and keeps every rejected fault configuration for
/// acceptance statistics. In stabilizer runs, each accepted fault configuration contributes its exact average over
/// internal measurement histories: a symbolic Pauli frame (AffineBit) tracks measurement collapse, resets and the
/// prescribed teleportation corrections, and the acceptance and readout constraints give the conditional survival
/// probability; signed Pauli queries keep their signs. Importance weights and trial counts follow the sampled
/// attempts and their actual acceptance decisions. A saved seed reproduces one reference history, so a replayed
/// diagram shows that history, while replay recomputes the same averaged contribution
/// (SetOutcomeAnalysisEnabled()).
////////////////////////////////////////////////////////////
class CliNR : public EncodingBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Gets the encoding's configured-estimator fidelity model and paired uncertainty.
    ///
    /// Uses the bounded stretched model with large-fault fidelity 0 (GetBoundedStretchedFidelityPredictor()).
    ///
    /// @param args Normalized encoding arguments.
    /// @param request Constituent estimator observations and structural fit metadata.
    /// @return Owned predictor and cross-k paired uncertainty draws.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @brief Fits a bounded stretched-exponential acceptance curve from proposal counts
    ///        (FitStretchedAcceptanceFromCounts()).
    ///
    /// Uses c + (1-c) exp(-(k/scale)^shape), with a fitted floor in [1e-12,1]
    /// and shape in [0.1,5], for every channel and subcircuit count. The zero-fault
    /// value is one. When every positive-fault proposal was accepted it returns one; when none
    /// was, it returns zero for k > 0. Neither case is fitted. Sparse observations need not
    /// identify all three parameters; deterministic multistart likelihood minimization supplies
    /// a point predictor, not evidence that its extrapolated floor is known. No uncertainty is
    /// propagated.
    ///
    /// @param encodingArgs Resolved subcircuit count and stabilizer-set index.
    /// @param circuitConfig Concrete constituent circuit identifier.
    /// @param successesByFaultCount Accepted counts, keyed by fault count.
    /// @param trialsByFaultCount Attempt counts with the same unique keys.
    /// @return Non-increasing acceptance predictor bounded by zero and one.
    /// @throws std::invalid_argument If encoding/circuit arguments are invalid, counts are inconsistent,
    ///         duplicated, non-finite, or no positive-k observation with positive attempts exists.
    ////////////////////////////////////////////////////////////
    static std::function<double(std::size_t)> GetAcceptancePredictor(
        const std::string& encodingArgs,
        const std::string& circuitConfig,
        const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
        const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount);

    ////////////////////////////////////////////////////////////
    /// @brief Enables exact conditional contributions for stabilizer execution (default true).
    ///
    /// Disable before a run for sampled-reference comparisons; direct backends are unaffected.
    /// This execution policy is not serialized: regenerate data when changing it.
    ///
    /// @param enabled Whether to enable symbolic outcome analysis.
    ////////////////////////////////////////////////////////////
    void SetOutcomeAnalysisEnabled(bool enabled);

    ////////////////////////////////////////////////////////////
    /// @brief Saves resolved check operators as `checks_<index>.bin` in the replay directory.
    ///
    /// @param directory Destination replay directory.
    ////////////////////////////////////////////////////////////
    void SaveReplayChecks(const std::filesystem::path& directory) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Loads saved checks; Setup validates their count after resolving the circuit dimensions.
    ///
    /// @param directory Source replay directory.
    /// @throws std::runtime_error If a subcircuit's checks file is missing, cannot be opened, or is malformed.
    ////////////////////////////////////////////////////////////
    void LoadReplayChecks(const std::filesystem::path& directory) override;

    ////////////////////////////////////////////////////////////
    /// @brief Describes the nominal accepted path, including symbolic Pauli updates and ideal swaps.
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
    ////////////////////////////////////////////////////////////
    CircuitExecutionTrace TraceFaultConfiguration(
        const std::string& circuitConfig,
        const SampledFaultConfiguration& faults,
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs one resolved CliNR protocol instance.
    ///
    /// @param encodingArgs Concrete @c t|i arguments from a resolved @c CliNR(t|i) identifier.
    ////////////////////////////////////////////////////////////
    CliNR(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Initializes CliNR for exactly one logical circuit layout.
    ///
    /// CliNR constructs one ordered subcircuit sequence and therefore cannot silently select one
    /// entry from a composite layout map.
    ///
    /// @param circuitLayouts Logical circuit layout; exactly one entry is required.
    /// @param initalStateObservableConfigs Initialization and observable rows.
    /// @param noise Noise model used to construct the encoded circuit.
    /// @param noisyLogicalInitialization Whether logical initialization is noisy.
    /// @param noisyLogicalObservables Whether logical observables are noisy.
    /// @param simulatorIdentifier Simulator backend used for encoded ideal states.
    /// @param declaredLogicalQubitCount Optional positive flat-register width, forwarded to
    ///        EncodingBase::Initialize and used for protocol parameters even when body wires are untouched.
    /// @throws std::invalid_argument If there is not exactly one layout, or base initialization
    ///         rejects the configuration maps, declared width, or flat register coordinates.
    ////////////////////////////////////////////////////////////
    void Initialize(
        const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
        const CircuitConfigurationMap& initalStateObservableConfigs,
        Noise& noise,
        bool noisyLogicalInitialization,
        bool noisyLogicalObservables,
        const std::string& simulatorIdentifier = "StabilizerState",
        std::optional<std::uint64_t> declaredLogicalQubitCount = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Destructor for the CliNR class.
    ////////////////////////////////////////////////////////////
    ~CliNR() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Sets up the circuit-derived CliNR parameters before encoding.
    ///
    /// Determines the random-stabilizer count and encoded-qubit count. The subcircuit count is
    /// already fixed by the concrete @c CliNR(t|i) identifier supplied to the constructor.
    ///
    /// @param noise The noise object that determines some structures of the encoding.
    /// @throws std::runtime_error If saved replay checks for a subcircuit do not hold the random-stabilizer count.
    ////////////////////////////////////////////////////////////
    void Setup(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Runs the CliNR encoding with the given noise and decoding.
    ///
    /// Every shared fault proposal is tested on every initialization. Passes continue until each
    /// initialization has accepted at least once or MaxAttemptsPerTrial proposals were made; all
    /// extra acceptances and rejections are retained. Stabilizer simulation samples explicit faults;
    /// direct backends evolve channels with unit trial weight. Each accepted record stores its
    /// importance weight, expectation and conditional check-outcome probability. Proposal/context
    /// seeds preserve paired membership. Corrections and block swaps are applied ideally.
    ///
    /// @param noise The noise object that determines some structures of the encoding.
    /// @param decoding Unused; results use the native decoder identifier.
    /// @param simulatorIdentifier Backend used for the trial simulation.
    /// @return Accepted native trial data and every rejected fault configuration encountered.
    ////////////////////////////////////////////////////////////
    EncodingRunResult Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier = "StabilizerState")
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a single circuit for the CliNR encoding scheme.
    ///
    /// Splits the logical body into the configured subcircuits and builds, for each, the Bell
    /// preparation, block-2 Clifford, stabilizer check and teleportation circuits, plus the
    /// block 0/2 swap and ideal observable circuits.
    ///
    /// @param noise The noise object that determines some structures of the encoded circuit.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes a single state for the CliNR encoding scheme.
    ///
    /// @param initializationState The initialization state to encode.
    /// @param noise The noise object that determines some structures of the encoded circuit.
    /// @param simulatorIdentifier Backend used to allocate the encoded state.
    /// @return State on the selected backend with block 0 prepared and other blocks initially in +Z.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CliNR object.
    ///
    /// @return A unique pointer to a copy of the CliNR object.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<EncodingBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Whether this encoding type rejects sampled fault configurations.
    ///
    /// @return True because CliNR rejects trials through stabilizer checks.
    ////////////////////////////////////////////////////////////
    static bool CheckRejectionSupport();

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the encoding argument list for a CliNR configuration (text inside parentheses).
    ///
    /// Used by `Encoding::ConstructEncodingIdentifier` the same way circuit types normalize through
    /// `Memory::NormalizeArgumentFormat` and `Random::NormalizeArgumentFormat`.
    ///
    /// @param encodingArgs The encoding arguments substring (no surrounding parentheses).
    /// @return Normalized argument string in canonical form.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a parent CliNR request into concrete subcircuit/set identifiers.
    ///
    /// @param encodingArgs The encoding argument list as parsed from the top-level `CliNR` scheme.
    /// @param numLogicalQubits Number of logical circuit qubits.
    /// @param gateCount Number of nonidentity logical circuit gates.
    /// @param noiseRange Minimum and maximum physical-metric values and configured resolution;
    ///        only the endpoints determine the required inclusive range of @c t values.
    /// @return Concrete @c CliNR(t|i) identifiers for every required @c t and requested set index.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentEncodingSchemes(
        const std::string& encodingArgs,
        std::size_t numLogicalQubits,
        std::size_t gateCount,
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Calculates the concrete CliNR subcircuit count for one physical-metric value.
    ///
    /// Implements @f$t=\max(1,\lceil pns/(12\kappa)\rceil)@f$ using the numerically derived
    /// scale constant.
    ///
    /// @param gateOverhead Parent CliNR overhead label @f$\kappa@f$.
    /// @param numLogicalQubits Logical qubit count @f$n@f$.
    /// @param gateCount Nonidentity logical gate count @f$s@f$.
    /// @param physicalMetricValue Physical-metric value @f$p@f$.
    /// @return Positive concrete subcircuit count.
    /// @throws std::invalid_argument If @p gateOverhead is not positive, @p numLogicalQubits is zero, or
    ///         @p physicalMetricValue is negative.
    /// @throws std::overflow_error If the estimated subcircuit count exceeds the range of std::size_t.
    ////////////////////////////////////////////////////////////
    static std::size_t CalculateNumSubcircuits(
        double gateOverhead,
        std::size_t numLogicalQubits,
        std::size_t gateCount,
        double physicalMetricValue);

    ////////////////////////////////////////////////////////////
    /// @brief Reconstructs one parent CliNR curve from concrete `(t|i)` component matrices.
    ///
    /// Stabilizer sets are averaged separately for each subcircuit count. Each physical-metric row
    /// then selects the subcircuit count required by the parent overhead and concrete circuit.
    /// Requires all requested set indices at every integer t between the required endpoint counts,
    /// no additional t values, and identical physical grids after within-t averaging.
    ///
    /// @param encodingArgs Parent CliNR arguments containing overhead and stabilizer-set range.
    /// @param circuitConfig Concrete circuit whose component data is being aggregated.
    /// @param componentEncodingResults One matrix per child encoding string.
    /// @param uncertaintyColumns Tuple of {variance column, lower confidence-interval (CI) column, upper-CI column};
    ///        use -1 for absent columns. UniformAverageKeyedDataVectors propagates within-component
    ///        uncertainty and estimated between-set dispersion.
    /// @param confidenceLevel Confidence level used to decompose CI-only inputs and reconstruct CIs.
    /// @return Parent matrix whose row at each physical-metric value comes from the averaged
    ///         component matrix for the corresponding calculated subcircuit count.
    /// @throws std::invalid_argument If there are no components; a component is not a CliNR identifier of a
    ///         requested stabilizer set, or is duplicated; a subcircuit count lacks a requested set; the averaged
    ///         matrices are empty, differ in shape or physical-metric values, or repeat a physical-metric row; or the
    ///         subcircuit counts present do not span exactly the required range.
    ////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& encodingArgs,
        const std::string& circuitConfig,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentEncodingResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    ////////////////////////////////////////////////////////////
    /// @brief Loads a random stabilizer Pauli list from a binary cache file.
    ///
    /// Counts are bounded by the remaining payload before allocation. The file contains
    /// its generating circuit's signed stabilizer basis before the selected checks when
    /// used as a cache. That prefix is compared and removed when @p generators is supplied.
    /// Replay snapshots contain only checks and retain the same record representation.
    ///
    /// @param path File to read; if it cannot be opened, returns an empty vector.
    /// @param generators Expected circuit-basis prefix; empty reads all records for replay snapshots.
    /// @return Records after removing the supplied basis prefix, or all records
    ///         when no basis is supplied; empty if opening the file fails.
    /// @throws std::runtime_error If the payload is malformed or the circuit identity differs.
    ////////////////////////////////////////////////////////////
    static std::vector<PauliOperator> ReadStabilizersFromFile(
        const std::filesystem::path& path,
        const std::vector<PauliOperator>& generators = {});

    ////////////////////////////////////////////////////////////
    /// @brief Writes a random stabilizer Pauli list to a binary file.
    ///
    /// On-disk: `uint32_t` total record count, then optional generators followed by selected checks. Each
    /// `PauliOperator` has a `uint8_t` sign (`0` = +1, `1` = -1 eigenvalue), `uint32_t` term count, and per term:
    /// a `uint32_t` coordinate dimension, that many `uint16_t` coordinates, and one `char` Pauli label. Integers
    /// use native byte order. Replaces @p path atomically (WriteFileAtomically()), creating its folder, so a reader
    /// sees either the previous file or the complete new one.
    ///
    /// @param path Destination path.
    /// @param data Selected checks, written after @p generators.
    /// @param generators Signed basis defining the circuit for cache identity; omitted for replay snapshots.
    /// @throws std::runtime_error If the temporary file cannot be created, written or closed.
    /// @throws std::filesystem::filesystem_error If the folder cannot be created or the rename fails.
    /// @throws std::overflow_error If a serialized count exceeds its integer representation.
    ////////////////////////////////////////////////////////////
    static void WriteStabilizersToFile(
        const std::filesystem::path& path,
        const std::vector<PauliOperator>& data,
        const std::vector<PauliOperator>& generators = {});

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a bell state preparation circuit for the given qubits.
    ///
    /// @param logicalQubits The logical qubit coordinates to create bell states for.
    /// @return A circuit layout containing the bell state preparation operations.
    ////////////////////////////////////////////////////////////
    static CircuitLayout ConstructBellStatePreparationCircuit(const std::vector<QubitCoordinates>& logicalQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a stabilizer check circuit for the given stabilizer list.
    ///
    /// Does not mutate encoding state; order of @p stabilizers matches measurement slots.
    /// Uses RX, one native controlled-Pauli per stored term in coordinate order, H, then MZ.
    /// Run() checks global signs classically; these gates omit global signs.
    ///
    /// @param stabilizers Post-entangled random stabilizers to measure.
    /// @return Controlled-Pauli check layout on ancilla @c {0}.
    ////////////////////////////////////////////////////////////
    static CircuitLayout ConstructStabilizerCheckCircuit(const std::vector<PauliOperator>& stabilizers);

    ////////////////////////////////////////////////////////////
    /// @brief Post-entangled stabilizer generators after bell prep and block-2 Clifford.
    ///
    /// Evolves bell preparation on @p numEncodedQubits qubits, then conjugates generators
    /// through @p cliffordOnBlock2 (same as @c EncodeCircuit).
    ///
    /// @param logicalQubits Logical qubit coordinates in pipeline order.
    /// @param cliffordOnBlock2 Clifford body with block index 2 appended.
    /// @param numEncodedQubits Total encoded qubit count (@f$3n+1@f$).
    /// @return Conjugated stabilizer generators for random stabilizer sampling.
    /// @throws std::runtime_error If a Bell-preparation generator does not act on two qubits, or a propagated
    ///         generator acts on more than @c logicalQubits.size() + 1 qubits.
    ////////////////////////////////////////////////////////////
    static std::vector<PauliOperator> ComputePostEntangledStabilizerGenerators(
        const std::vector<QubitCoordinates>& logicalQubits,
        const CircuitLayout& cliffordOnBlock2,
        std::uint64_t numEncodedQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Random stabilizers selected for the stabilizer check at @p subcircuitIndex.
    ///
    /// Populated during @c EncodeCircuit.
    ///
    /// @param subcircuitIndex CliNR body subcircuit index.
    /// @return Measured stabilizer list (order matches the check circuit).
    /// @throws std::runtime_error If no stabilizers are stored for @p subcircuitIndex.
    ////////////////////////////////////////////////////////////
    const std::vector<PauliOperator>& GetPostEntangledRandomStabilizers(std::size_t subcircuitIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a stabilizer check circuit for the given subcircuit.
    ///
    /// Loads random stabilizers via @c GetRandomStabilizers and stores them in
    /// @c postEntangledRandomStabilizers.
    ///
    /// @param subcircuitIndex The subcircuit index within the circuit.
    /// @return A circuit layout containing the stabilizer check operations.
    ////////////////////////////////////////////////////////////
    CircuitLayout ConstructStabilizerCheckCircuit(std::size_t subcircuitIndex);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Includes the fixed swap layout in encoding-owned preparation.
    ///
    /// @return Swap circuit in auxiliary slot zero.
    ////////////////////////////////////////////////////////////
    std::vector<const CircuitLayout*> GetPreparationAuxiliaryCircuits() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Parses inner CliNR args: positive gate-overhead, and a non-empty list of
    ///        stabilizer set indices. Bare overhead expands to 1..NUM_RAND_STABILIZER_SETS
    ///        (default sweep). Explicit `|a:b` uses positive integers with a <= b; there
    ///        is no upper cap tied to NUM_RAND_STABILIZER_SETS.
    ///        A single index without a colon is rejected by this parent parser.
    ///
    /// @param encodingArgs Text inside the `CliNR(...)` identifier.
    /// @return Gate-overhead value and selected stabilizer-set indices.
    /// @throws std::invalid_argument If @p encodingArgs is empty, the stabilizer-set field is not an @c a:b range of
    ///         positive integers, or @c a exceeds @c b.
    ////////////////////////////////////////////////////////////
    static std::pair<double, std::vector<std::size_t>> ParseAttributes(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Parses a concrete `CliNR(t|i)` identifier.
    ///
    /// Both values must be positive integers. The subcircuit count accepts integral floating-point
    /// text such as `2.0`; the set index is parsed with ParsePositiveSize().
    ///
    /// @param encodingArgs Text inside the concrete `CliNR(...)` identifier.
    /// @return Concrete subcircuit count and stabilizer-set index.
    /// @throws std::invalid_argument If either field is empty, the set index is a range, or the subcircuit count is
    ///         not an integer within the range of std::size_t.
    ////////////////////////////////////////////////////////////
    static std::pair<std::size_t, std::size_t> ParseResolvedAttributes(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Maps block-0 physical measurement outcomes to logical qubit keys.
    ///
    /// @param logicalQubits Logical qubit coordinates in pipeline order.
    /// @param measurementRegister Measurement outcomes keyed by encoded block-0 coordinate.
    /// @return Available logical outcomes; missing block-0 measurements are omitted.
    ////////////////////////////////////////////////////////////
    static QubitOutcomes DecodeLogicalRegister(
        const std::vector<QubitCoordinates>& logicalQubits,
        const QubitOutcomes& measurementRegister);

    ////////////////////////////////////////////////////////////
    /// @brief Maps a logical Pauli observable to block-0 encoded coordinates.
    ///
    /// The returned operator omits the input global sign; Run() applies that sign separately.
    ///
    /// @param observable Logical Pauli on the CliNR register.
    /// @return Joint encoded Pauli for @c PeekPauliExpectation.
    ////////////////////////////////////////////////////////////
    PauliOperator EncodeObservable(const PauliOperator& observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Random stabilizers sampled from randomized independent Bell-pair bases.
    ///
    /// For each Bell pair, in coordinate order, DrawIndex() picks one of the independent bases
    /// @f$\{XX,ZZ\}@f$, @f$\{-YY,ZZ\}@f$, or @f$\{XX,-YY\}@f$ after propagation
    /// through the block-2 Clifford. PickRandomStabilizers() then samples the requested stabilizers without
    /// replacement. All draws come from a std::mt19937_64 engine seeded with DeriveSeed() of the identity text
    /// `CliNR(t|i)|j|c`, where j is @p subcircuitIndex and c is GetStabilizerCircuitIdentifier(), so the same
    /// identity gives the same checks on every machine and in every process, and a deleted cache file is rebuilt
    /// unchanged. Used when neither saved replay checks nor a valid cache file is available.
    ///
    /// @param subcircuitIndex CliNR body subcircuit index.
    /// @return Random stabilizer list for the requested subcircuit.
    /// @throws std::runtime_error If the subcircuit has no stored generators, stabilizers are requested from an empty
    ///         generator list, or the generators do not form complete, unique X/Z Bell pairs.
    ////////////////////////////////////////////////////////////
    std::vector<PauliOperator> GenerateRandomStabilizers(std::size_t subcircuitIndex);

    ////////////////////////////////////////////////////////////
    /// @brief Calculates circuit-derived CliNR protocol parameters.
    ///
    /// Excludes separate noisy logical preparation/readout boundary cycles before counting
    /// nonidentity body gates s. With n logical qubits, uses max(1, ceil(ln(s/n))) checks
    /// when s > 0, and one check for an empty body. The encoded register has 3n+1 qubits.
    /// Uses the logicalQubitCount established by initialization, including untouched wires.
    /// The concrete subcircuit count is supplied by the resolved encoding identifier.
    ///
    /// @param circuitLayout The logical circuit layout to analyze.
    /// @return A pair containing (numRandomStabilizers, numEncodedQubits).
    /// @throws std::runtime_error If the initialized logical qubit count is zero.
    ////////////////////////////////////////////////////////////
    std::pair<std::size_t, std::uint64_t> CalculateCliNRParameters(const CircuitLayout& circuitLayout);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs an encoded observable circuit for a given observable.
    ///
    /// Fidelity (`observable` empty): inverse body on block 0 plus terminal measurements.
    /// Ideal Pauli (non-empty): empty layout; @c Run peeks on the post-encoding state.
    ///
    /// @param initialization Per-logical-qubit preparation axes and eigenvalue signs.
    /// @param observable Signed logical Pauli operator; an empty Pauli map requests fidelity.
    /// @return Encoded observable-circuit alternatives. For a nonempty ideal Pauli, the outer
    ///         vector is empty because @c Run evaluates the observable directly.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<CircuitLayout>> ConstructEncodedObservableCircuit(
        const PauliEigenstate& initialization,
        const PauliOperator& observable);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a teleportation circuit for the given qubits.
    ///
    /// Per logical qubit: CNOT from block 0 to block 1, H on block 0, then MZ on both.
    ///
    /// @param logicalQubits The logical qubit coordinates to create teleportation for.
    /// @return A circuit layout containing the teleportation operations.
    ////////////////////////////////////////////////////////////
    CircuitLayout ConstructTeleportationCircuit(const std::vector<QubitCoordinates>& logicalQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Precomputes propagated Z- and X-type teleport correction Paulis per logical qubit.
    ///
    /// For each logical qubit, applies forward Clifford conjugation @f$CPC^\dagger@f$ to
    /// bare block-2 @f$Z@f$ and @f$X@f$ using @p cliffordCircuitLayout. All operators
    /// are conjugated together so the circuit tableau is constructed once per subcircuit.
    ///
    /// @param logicalQubits Logical qubit coordinates in pipeline order.
    /// @param cliffordCircuitLayout Block-2 Clifford body layout for this subcircuit.
    /// @return Per-qubit pair: `.first` propagated Z correction, `.second` propagated X correction.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<PauliOperator, PauliOperator>> ComputePropagatedTeleportCorrectionPaulis(
        const std::vector<QubitCoordinates>& logicalQubits,
        const CircuitLayout& cliffordCircuitLayout) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves and caches the random stabilizers for one concrete CliNR subcircuit.
    ///
    /// Lookup proceeds through the in-memory map, then saved replay checks, then the binary cache, and finally
    /// @c GenerateRandomStabilizers. The cache path is:
    /// @code
    /// Resources/Encodings/CliNR/<circuit>/NumSubcircuits_<t>/
    ///   RandomStabilizerSet_<i>/Subcircuit_<subcircuitIndex>.bin
    /// @endcode
    /// This layout lets parent overhead configurations reuse an identical resolved @c CliNR(t|i)
    /// stabilizer set. ClearData for this encoding deletes the file first.
    /// Read failures, a mismatched check count, or a different signed circuit basis cause
    /// regeneration, with a note only in verbose mode. Reusing a filename for a different Clifford body cannot
    /// reuse its old checks.
    ///
    /// @param subcircuitIndex The subcircuit index within the logical pipeline.
    /// @return One `PauliOperator` per random stabilizer slot (order matches the check circuit)
    ////////////////////////////////////////////////////////////
    std::vector<PauliOperator> GetRandomStabilizers(std::size_t subcircuitIndex);

    ////////////////////////////////////////////////////////////
    /// @brief Names the logical circuit the random stabilizer sets belong to.
    ///
    /// Returns the smallest component circuit identifier among the configuration rows, so the result does not
    /// depend on the iteration order of the configuration map. Initialize() accepts one logical circuit layout.
    ///
    /// @return Circuit identifier used in the stabilizer cache path and in the generation identity.
    /// @throws std::runtime_error If no configuration row is stored.
    ////////////////////////////////////////////////////////////
    std::string GetStabilizerCircuitIdentifier() const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a correction circuit based on teleportation measurement outcomes.
    ///
    /// Adds one cycle per logical qubit with a negative teleportation outcome on block 0 or 1,
    /// containing the corresponding propagated Z and/or X terms. Global Pauli phases are ignored.
    ///
    /// @param subcircuitIndex CliNR body subcircuit index for propagated correction Paulis.
    /// @param teleportRoundRegister The measurement register from teleportation.
    /// @return A circuit layout containing propagated correction operations (empty if none).
    ////////////////////////////////////////////////////////////
    CircuitLayout ConstructCorrectionCircuit(std::size_t subcircuitIndex, const QubitOutcomes& teleportRoundRegister);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs an encoded swap circuit for the given qubits.
    ///
    /// Swaps each logical qubit's block-0 and block-2 copies in one cycle.
    ///
    /// @param logicalQubits The logical qubit coordinates to create swap operations for
    /// @return A circuit layout containing the encoded swap operations
    ////////////////////////////////////////////////////////////
    CircuitLayout ConstructEncodedSwapCircuit(const std::vector<QubitCoordinates>& logicalQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Number of CliNR body splits used when encoding the logical circuit.
    ///
    /// Set directly from the concrete `CliNR(t|i)` identifier. A value of `1` means the logical
    /// body is not split into multiple CliNR rounds.
    ////////////////////////////////////////////////////////////
    std::size_t numSubcircuits = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Random stabilizer count for the logical pipeline.
    ////////////////////////////////////////////////////////////
    std::size_t numRandomStabilizers = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Swap circuit between block 0 and block 2 after each teleport round.
    ////////////////////////////////////////////////////////////
    CircuitLayout encodedSwapCircuit;

    ////////////////////////////////////////////////////////////
    /// @brief Post-entangled stabilizer generators keyed by subcircuit index.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::vector<PauliOperator>> postEntangledStabilizerGenerators;

    ////////////////////////////////////////////////////////////
    /// @brief Random stabilizers measured in the stabilizer check, keyed by subcircuit index.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::vector<PauliOperator>> postEntangledRandomStabilizers;

    ////////////////////////////////////////////////////////////
    /// @brief Saved replay checks overriding the regenerable resource cache.
    ////////////////////////////////////////////////////////////
    std::optional<std::unordered_map<std::size_t, std::vector<PauliOperator>>> replayStabilizers;

    ////////////////////////////////////////////////////////////
    /// @brief Propagated Pauli corrections for each subcircuit, keyed by subcircuit index.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::size_t, std::vector<std::pair<PauliOperator, PauliOperator>>>
        propagatedTeleportCorrectionPaulis;

    ////////////////////////////////////////////////////////////
    /// @brief 1-based stabilizer set index (from encoding identifier) for file-backed random stabilizers.
    ////////////////////////////////////////////////////////////
    std::size_t stabilizerSetIndex = 1;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Shared production/diagnostic execution; recording is compiled out for production.
    ///
    /// @tparam recordExecution Whether to record the execution into @p trace (diagnostic replays).
    /// @param noise Configured noise model and localized channel schedule.
    /// @param decoding Configured decoders and their execution context.
    /// @param simulatorIdentifier Simulation backend identifier.
    /// @param trace Optional execution trace populated by the recording specialization.
    /// @return Accepted and rejected trial contributions indexed by decoder and circuit.
    /// @throws std::runtime_error If the encoding is not initialized, a stabilizer check yields a different number of
    ///         measurements than configured checks, or a teleportation round yields no measurements.
    /// @throws std::logic_error If an accepted reference violates the symbolic check constraints.
    ////////////////////////////////////////////////////////////
    template <bool recordExecution>
    EncodingRunResult RunImpl(
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        CircuitExecutionTrace* trace);

    ////////////////////////////////////////////////////////////
    /// @brief Whether supported stabilizer attempts marginalize internal measurement histories.
    ////////////////////////////////////////////////////////////
    bool analyzeMeasurementOutcomes = true;

    ////////////////////////////////////////////////////////////
    /// @brief Conditional success of an already executed block-zero readout.
    ///
    /// Empty Pauli support selects the full initialization-state survival test.
    ///
    /// @param state Simulator state used for the operation.
    /// @param initialization Logical input eigenstate specification.
    /// @param observable Logical Pauli observable to read out.
    /// @return Logical fidelity or observable expectation conditioned on accepted checks.
    ////////////////////////////////////////////////////////////
    double ConditionalReadout(
        const StabilizerState& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) const;
};

#endif  // CLINR_HPP
