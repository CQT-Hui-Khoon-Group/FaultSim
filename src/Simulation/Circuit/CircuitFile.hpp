////////////////////////////////////////////////////////////
/// @file CircuitFile.hpp
/// @brief File-backed quantum circuit loader for Stim and OpenQASM inputs.
///
/// Loads supported instructions of the text format of Stim, a stabilizer-circuit simulator, and of OpenQASM (Open
/// Quantum Assembly Language) into the common circuit layout. Parsing helpers resolve qubit labels, initialization and
/// readout metadata, and reject unsupported instructions or conflicting targets within a cycle.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_FILE_HPP
#define CIRCUIT_FILE_HPP

#include <cstddef>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "CircuitBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Stim/QASM logical reset primitive names used to infer initialization labels.
////////////////////////////////////////////////////////////
inline const std::unordered_set<std::string> CIRCUIT_FILE_LOGICAL_PREP_PRIMITIVE_NAMES = {
    "RZ",
    "RX",
    "RY",
    "R_Z",
    "R_X",
    "R_Y",
};

////////////////////////////////////////////////////////////
/// @brief Stim/QASM measurement primitive names used to infer observable labels.
////////////////////////////////////////////////////////////
inline const std::unordered_set<std::string> CIRCUIT_FILE_LOGICAL_MEASUREMENT_PRIMITIVE_NAMES = {
    "MZ",
    "MX",
    "MY",
};

////////////////////////////////////////////////////////////
/// @brief Directory path for file-backed circuit inputs.
///
/// @return Path to the CircuitFile input directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetCircuitFileDir();

////////////////////////////////////////////////////////////
/// @brief Filesystem path to the repository root inferred from this translation unit's source location.
///
/// Used to resolve user-supplied circuit paths relative to the project when loading files.
///
/// @return Project-root path inferred from __FILE__; absolute when the compiler records an absolute source path.
////////////////////////////////////////////////////////////
std::filesystem::path GetProjectRootPath();

////////////////////////////////////////////////////////////
/// @brief Removes leading and trailing American Standard Code for Information Interchange (ASCII) whitespace from a
///        string.
///
/// @param input Input string that may contain spaces, tabs, or newlines at the ends.
/// @return Trimmed copy, or an empty string if `input` contains only whitespace.
////////////////////////////////////////////////////////////
std::string Trim(const std::string& input);

////////////////////////////////////////////////////////////
/// @brief Returns a copy of `value` with all characters converted to uppercase.
///
/// @param value String to transform (copied).
/// @return Uppercase copy of `value`.
////////////////////////////////////////////////////////////
std::string ToUpperCopy(std::string value);

////////////////////////////////////////////////////////////
/// @brief If `value` is wrapped in a matching pair of single or double quotes, removes them.
///
/// @param value Possibly quoted string (e.g. `"path"` or `'path'`).
/// @return Inner content without the outer quotes, or `value` unchanged.
////////////////////////////////////////////////////////////
std::string StripMatchingQuotes(const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Splits a comma-separated list into trimmed substrings.
///
/// Empty interior segments are retained. Empty input and a trailing delimiter do
/// not add a final empty field.
///
/// @param value Comma-separated text (no nested comma escaping).
/// @return Vector of trimmed fields.
////////////////////////////////////////////////////////////
std::vector<std::string> SplitCommaSeparated(const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Converts Stim numeric target tokens into encoded qubit coordinates.
///
/// Rejects `rec[...]`, `sweep[...]`, and negated variants because FaultSim does not support
/// classical control in parsed circuits.
///
/// @param tokens Whitespace-split operand tokens after the gate name on one Stim line.
/// @param rawInstruction Full original instruction text (for error messages).
/// @return One `QubitCoordinates` per numeric token.
/// @throws std::invalid_argument If a token is a measurement-record or sweep target, or not a qubit index.
////////////////////////////////////////////////////////////
std::vector<QubitCoordinates> ParseStimTargets(
    const std::vector<std::string>& tokens,
    const std::string& rawInstruction);

////////////////////////////////////////////////////////////
/// @brief Checks whether a Stim gate name is a non-Clifford gate the importer rejects as such.
///
/// The names are T, T_DAG, CCX, CCZ and TOFFOLI. Clifford gates without an import mapping get the
/// generic unsupported-gate error instead.
///
/// @param gateName Uppercase Stim gate identifier.
/// @return True for the listed non-Clifford names.
////////////////////////////////////////////////////////////
bool IsKnownNonCliffordStimGate(const std::string& gateName);

////////////////////////////////////////////////////////////
/// @brief Maps a Stim gate name to the internal FaultSim operation string.
///
/// Validates arity (including paired targets for two-qubit gates) and rejects unsupported or
/// non-Clifford gates.
///
/// @param gateName Uppercase Stim gate identifier.
/// @param numTargets Number of target indices listed on the instruction line.
/// @return Internal gate label (e.g. `"CNOT"`, `"MZ"`).
/// @throws std::invalid_argument If the gate is non-Clifford or unsupported, has no targets, or is a two-qubit
///         gate with an odd target count.
////////////////////////////////////////////////////////////
std::string MapStimGate(const std::string& gateName, std::size_t numTargets);

////////////////////////////////////////////////////////////
/// @brief Parses a `.stim` file into a `CircuitLayout` using `TICK` as cycle boundaries.
///
/// @param filePath Path to an existing Stim circuit file.
/// @return Parsed layout.
/// @throws std::runtime_error If the file cannot be opened.
/// @throws std::invalid_argument If an instruction has an unsupported gate or target, or the file contains no
///         supported operations.
////////////////////////////////////////////////////////////
CircuitLayout ParseStimCircuit(const std::filesystem::path& filePath);

////////////////////////////////////////////////////////////
/// @brief Map from QASM register name to declared register size.
////////////////////////////////////////////////////////////
using RegisterSizes = std::unordered_map<std::string, std::size_t>;

////////////////////////////////////////////////////////////
/// @brief Map from QASM register name to its flat-index offset.
////////////////////////////////////////////////////////////
using RegisterOffsets = std::unordered_map<std::string, std::size_t>;

////////////////////////////////////////////////////////////
/// @brief Checks the QASM importer's explicit unsupported-gate list.
///
/// Parameterized gates are classified by name without testing special Clifford-valued angles.
///
/// @param gateName Uppercase OpenQASM gate identifier.
/// @return True if the name appears in the rejection list.
////////////////////////////////////////////////////////////
bool IsKnownNonCliffordQasmGate(const std::string& gateName);

////////////////////////////////////////////////////////////
/// @brief Resolves a single QASM qubit operand to one or more flat qubit indices.
///
/// Supports indexed registers (`q[0]`) and whole-register operands that expand to every qubit
/// in that register.
///
/// @param operand Operand token from a gate or measurement statement.
/// @param qubitRegisters Map of register name to qubit count.
/// @param qubitRegisterOffsets Base flat index for each qubit register name.
/// @return Encoded coordinates for each resolved qubit.
/// @throws std::invalid_argument If the register is unknown, the index is out of range, or the operand is neither
///         an indexed nor a whole-register operand.
////////////////////////////////////////////////////////////
std::vector<QubitCoordinates> ResolveQasmOperand(
    const std::string& operand,
    const RegisterSizes& qubitRegisters,
    const RegisterOffsets& qubitRegisterOffsets);

////////////////////////////////////////////////////////////
/// @brief Combines resolved operands into a flat target list according to gate arity.
///
/// Unary gates concatenate all resolved qubits. Binary gates support register broadcasting when
/// operand groups match in size, or pairwise singleton operands.
///
/// @param rawOperands Comma-split operands from the QASM statement (after the gate name).
/// @param qubitRegisters Map of register name to qubit count.
/// @param qubitRegisterOffsets Base flat index for each qubit register name.
/// @param gateArity Number of operands per gate application (`1` or `2`).
/// @param statement Full original statement (for error messages).
/// @return Ordered target qubits for one layout cycle entry.
/// @throws std::invalid_argument If @p gateArity is two and the operands are neither two equal-size groups nor an
///         even number of single qubits, or @p gateArity is neither one nor two.
////////////////////////////////////////////////////////////
std::vector<QubitCoordinates> ResolveQasmOperationTargets(
    const std::vector<std::string>& rawOperands,
    const RegisterSizes& qubitRegisters,
    const RegisterOffsets& qubitRegisterOffsets,
    std::size_t gateArity,
    const std::string& statement);

////////////////////////////////////////////////////////////
/// @brief Parses an OpenQASM 2/3 subset into a `CircuitLayout`.
///
/// Supports declared registers, Clifford gates from the internal map, measurement, and reset.
/// Each gate, measurement, or reset statement forms one cycle; barriers are ignored.
/// Classical control and parameterized rotations are rejected.
///
/// @param filePath Path to an existing `.qasm` file.
/// @return Parsed layout.
/// @throws std::runtime_error If the file cannot be opened.
/// @throws std::invalid_argument If a statement is unterminated, classically controlled, parameterized, non-Clifford
///         or unsupported, or the file contains no supported operations.
////////////////////////////////////////////////////////////
CircuitLayout ParseQasmCircuit(const std::filesystem::path& filePath);

////////////////////////////////////////////////////////////
/// @class CircuitFile
/// @brief Loads a logical circuit layout from a supported circuit file.
///
/// Parses Stim or OpenQASM inputs into FaultSim circuit layouts and integrates
/// them with the standard circuit, encoding, noise, and decoder pipeline.
////////////////////////////////////////////////////////////
class CircuitFile : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Builds a file-backed circuit: loads the layout from disk and wires encoding/noise/decoding.
    ///
    /// Expects `circuitIdentifier` to be a `CircuitFile(...)` parameterized string; the inner argument is
    /// treated as a filesystem path and resolved via `ResolveCircuitFilePath`, then parsed with
    /// `LoadCircuitFile`. Initialization and observable rows for `Setup` are derived from the **file** layout
    /// using `InitializationAndObservableLabelsFromLogicalLayout`: absent preparation means implicit `+Z`,
    /// and absent terminal measurement means fidelity. Consecutive unary prep cycles must cover the register;
    /// terminal readout may cover only part of it. Different qubits may use different Pauli bases;
    /// conflicting assignments on the same qubit throw.
    ///
    /// Before `Setup`, the layout may be adjusted: register-wide leading resets are removed when logical
    /// initialization is not noisy; when the observable is empty (no file readout / fidelity mode) but the
    /// synthetic terminal measurement at cycle `layout.size()+1` would be noisy, the logical core is extended
    /// with `ConstructInverseCircuit(core)` and a register-wide readout in the initialization basis.
    ///
    /// @param circuitIdentifier Full `CircuitFile(<path>)` configuration string (see `ParseParameterizedIdentifier`).
    /// @param noiseScheme Noise model name forwarded to `CircuitBase`.
    /// @param noiseRange `(min physical metric, max physical metric, resolution)` tuple forwarded to `CircuitBase`.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme Encoding scheme name forwarded to `CircuitBase`.
    /// @param decoderNames Decoder list forwarded to `CircuitBase`.
    /// @param simulatorIdentifier Quantum simulator backend passed to `Setup`.
    /// @param quickSimulation Quick-simulation flag forwarded to `CircuitBase`.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative Pauli transfer matrix (PTM) allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    /// @throws std::invalid_argument If the identifier or circuit file is missing, malformed or unsupported, the
    ///         layout labels cannot be inferred, or `Setup` rejects the layout.
    ////////////////////////////////////////////////////////////
    CircuitFile(
        const std::string& circuitIdentifier,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const std::string& simulatorIdentifier,
        const bool quickSimulation,
        NoisePlacement noisePlacement = NoisePlacement::AFTER,
        double decompositionApproximationTolerance = 0.0);

    ////////////////////////////////////////////////////////////
    /// @brief Returns a canonical string form of the resolved circuit file path.
    ///
    /// Applies `ResolveCircuitFilePath` to `circuitArgs`, then `lexically_normal().generic_string()` so that
    /// redundant lexical segments are removed; symlinks and relative/absolute aliases are not unified.
    /// Used when building `CircuitFile(...)` component
    /// identifiers (e.g. `GetComponentCircuitConfigurations`).
    ///
    /// @param circuitArgs Raw path token from the `CircuitFile(...)` argument (same convention as
    ///        `ResolveCircuitFilePath`).
    /// @return Normalized path as a portable string (forward slashes, no redundant `.` / `..` segments where possible).
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& circuitArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a user-supplied relative or absolute circuit file path to an existing path.
    ///
    /// Trims ASCII whitespace and strips a single pair of matching outer quotes from `circuitArgs`, then
    /// tests, in order: the path as given (a relative path resolves against the current working directory),
    /// under `GetCircuitsPath()`, under `GetCircuitFileDir()`, under the project root, and project-root-qualified
    /// variants of the circuit directories. Returns the first candidate that exists on the filesystem; if none
    /// exist, returns the trimmed path as given (so missing-file errors surface in `LoadCircuitFile`).
    ///
    /// @param circuitArgs Raw path token from the `CircuitFile(...)` argument (file path only).
    /// @return Resolved `std::filesystem::path` to an existing file, or the trimmed path if no candidate exists.
    /// @throws std::invalid_argument If the trimmed path is empty.
    ////////////////////////////////////////////////////////////
    static std::filesystem::path ResolveCircuitFilePath(const std::string& circuitArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Loads and parses a Stim or OpenQASM circuit file into a `CircuitLayout`.
    ///
    /// Requires that `filePath` refer to an existing file with extension `.stim` / `.STIM` or `.qasm` / `.QASM`
    /// (comparison is case-insensitive on the extension). Dispatches to `ParseStimCircuit` or `ParseQasmCircuit`
    /// and validates disjoint targets within each parsed cycle.
    ///
    /// @param filePath Absolute or resolved path to the circuit file.
    /// @return Parsed layout for the full file contents.
    /// @throws std::invalid_argument If the file is missing, its extension is unsupported,
    ///         or a parsed cycle has conflicting or malformed targets.
    ////////////////////////////////////////////////////////////
    static CircuitLayout LoadCircuitFile(const std::filesystem::path& filePath);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a content-sensitive filesystem identity for a parsed circuit file.
    ///
    /// Hashes deterministic serialized operations and coordinates; timestamps are excluded.
    /// Editing a circuit at the same filename therefore selects different data and cache
    /// paths; comment-only edits leave the parsed-layout identity unchanged. Before
    /// returning, validates/publishes the full identity under the configured data,
    /// collated-result, and circuit-cache roots; a hash match alone never establishes reuse,
    /// and a directory without a matching identity is deleted and published again.
    ///
    /// @param circuitIdentifier Normalized human-readable CircuitFile identifier.
    /// @param layout Parsed input, before localization-dependent preparation changes.
    /// @return Sanitized identifier with its deterministic content fingerprint appended.
    /// @throws std::runtime_error If a concurrently published identity differs from this layout.
    /// @throws std::filesystem::filesystem_error If identity deletion or publication fails.
    ////////////////////////////////////////////////////////////
    static std::string GetFilesystemIdentifier(const std::string& circuitIdentifier, const CircuitLayout& layout);

    ////////////////////////////////////////////////////////////
    /// @brief Checks or publishes the exact parsed circuit identity beside persisted artifacts.
    ///
    /// The fingerprint in a directory name is only a lookup key. An existing directory is reused
    /// only when it contains matching canonical operations, targets, and cycle boundaries; when
    /// its identity is missing, unreadable, or different, the directory and every artifact in it
    /// are deleted and the directory is published again. New directories are published with
    /// their identity atomically; concurrent callers either establish the same identity or
    /// report a mismatch.
    ///
    /// @param directory Circuit-specific data, result, or cache directory.
    /// @param canonicalLayout Deterministic JavaScript Object Notation (JSON) serialization of the parsed input layout.
    /// @throws std::runtime_error If no staging directory can be reserved, the identity cannot be written, or a
    ///         concurrently published identity differs from @p canonicalLayout.
    /// @throws std::filesystem::filesystem_error If deletion, staging, or publication fails.
    ////////////////////////////////////////////////////////////
    static void ValidatePersistedIdentity(const std::filesystem::path& directory, const std::string& canonicalLayout);

    ////////////////////////////////////////////////////////////
    /// @brief Infers `(initialization, observable)` Pauli eigenstate labels from a parsed logical layout.
    ///
    /// Initialization is inferred from consecutive leading unary `RZ`/`RX`/`RY`/`R_*` cycles. Each touched logical
    /// qubit is assigned a `(axis, plusEigenvalue)` entry in `PauliEigenstate`; omitted coordinates remain implicit
    /// `+Z`. Conflicting assignments to the same qubit throw. When the union of assigned qubits equals the full logical
    /// register, prep inference stops; partial prep without full coverage before the first non-prep cycle throws.
    ///
    /// The observable is inferred from consecutive trailing unary `MZ`/`MX`/`MY` cycles read from the end of the
    /// layout. Each measured qubit becomes a `PauliOperator.second` entry; coordinates omitted from that map are
    /// implicit identity on those qubits (partial terminal measurements are allowed). Conflicting Pauli letters on the
    /// same qubit throw. When no such terminal suffix exists, the observable is `PauliOperator{}` (fidelity).
    ///
    /// @param layout Logical `CircuitLayout` produced by `LoadCircuitFile` / `ParseStimCircuit` /
    ///               `ParseQasmCircuit`.
    /// @return `(PauliEigenstate initialization, PauliOperator observable)`.
    /// @throws std::invalid_argument If the layout is empty, leading preparation is inconsistent, or terminal
    ///                                inference finds conflicting letters on the same qubit.
    ////////////////////////////////////////////////////////////
    static std::pair<PauliEigenstate, PauliOperator> InitializationAndObservableLabelsFromLogicalLayout(
        const CircuitLayout& layout);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the single normalized `CircuitFile(...)` identifier.
    ///
    /// @param circuitArgs Argument string inside `CircuitFile(...)`, i.e. the path passed to
    ///        `ParseParameterizedIdentifier`.
    /// @return One-element vector containing the normalized parameterized identifier.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentCircuitConfigurations(const std::string& circuitArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Loads a circuit file and returns logical-register and body-gate counts.
    ///
    /// Recognized leading state-preparation cycles and trailing measurement cycles are excluded
    /// from the logical body gate count. Every remaining nonidentity operation is counted.
    ///
    /// @param circuitArgs CircuitFile path argument.
    /// @return Pair whose first value is logical qubit count and second value is nonidentity body-gate count.
    /// @throws std::invalid_argument If the circuit has no logical qubits.
    ////////////////////////////////////////////////////////////
    static std::pair<std::size_t, std::size_t> GetLogicalQubitAndGateCount(const std::string& circuitArgs);

    ////////////////////////////////////////////////////////////
    /// @brief True if any logical prep or Pauli measurement site in the prepared layout is noisy under localization.
    ///
    /// The layout is prepared as in the `CircuitFile` constructor: ideal prep is stripped, and an inverse plus
    /// terminal readout is added for a noisy implicit readout.
    ///
    /// @param circuitArgs Argument string inside `CircuitFile(...)`.
    /// @param noise Noise model for localization queries.
    /// @return True if any logical initialization or observable site is noisy.
    ////////////////////////////////////////////////////////////
    static bool HasSPAMErrors(const std::string& circuitArgs, Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Merge hint for CircuitFile composites; always returns false.
    ///
    /// @param circuitArgs Argument string inside `CircuitFile(...)`.
    /// @param noise Unused; present for a uniform application programming interface (API) with other circuit types.
    /// @return Always `false` so multi-component `CircuitFile` handling keeps per-component resolution when the
    ///        state preparation and measurement (SPAM) checks pass.
    ////////////////////////////////////////////////////////////
    static bool ComponentsShareCircuitBody(const std::string& circuitArgs, Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Passes through the simulation result table for the lone `CircuitFile` component.
    ///
    /// @param circuitArgs Unused; present for API consistency with other circuit types.
    /// @param componentResults Per-component result vectors keyed by parameterized circuit identifier.
    /// @param uncertaintyColumns Unused pass-through aggregation metadata.
    /// @param confidenceLevel Unused pass-through confidence level.
    /// @return Copy of the sole component's `std::vector<std::vector<double>>`.
    /// @throws std::invalid_argument If `componentResults` does not contain exactly one key.
    ////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& circuitArgs,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    ////////////////////////////////////////////////////////////
    /// @brief Deep-copies this `CircuitFile` instance via `std::make_unique<CircuitFile>(*this)`.
    ///
    /// @return New `CircuitBase` owning a copy of the current object (dynamic type `CircuitFile`).
    ////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief True when `cycle` is exactly one unary operation whose name appears in `allowedOperations`.
    ///
    /// @param cycle Instruction cycle to inspect.
    /// @param allowedOperations Unary operation names that are accepted.
    /// @param outOperationName Receives the matching operation name when the cycle qualifies.
    /// @return True if the cycle contains exactly one allowed unary operation.
    ////////////////////////////////////////////////////////////
    static bool TryExtractSingleCycleUnaryOperation(
        const InstructionCycle& cycle,
        const std::unordered_set<std::string>& allowedOperations,
        std::string& outOperationName);

    ////////////////////////////////////////////////////////////
    /// @brief Leading unary Pauli reset inference: returns `(PauliEigenstate, prep cycle count)`.
    ///
    /// The eigenstate map lists the inferred register state, with all-`+Z` represented by an empty map
    /// even when explicit prep cycles were consumed. The cycle count is the number of
    /// leading layout cycles consumed as prep when inference completes with full-register coverage.
    ///
    /// @param layout Logical layout to inspect from the leading cycles.
    /// @param orderedLogicalQubits Full logical register used to decide when prep coverage is complete.
    /// @return Inferred Pauli eigenstate and number of leading prep cycles consumed.
    /// @throws std::invalid_argument If a leading reset targets a coordinate outside @p orderedLogicalQubits, two
    ///         resets prepare one qubit differently, or the leading resets do not cover the register before the first
    ///         other cycle.
    ////////////////////////////////////////////////////////////
    static std::pair<PauliEigenstate, std::size_t> PauliEigenstateAndLeadingPrepCycleCount(
        const CircuitLayout& layout,
        const std::set<QubitCoordinates>& orderedLogicalQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Scans `layout` for logical prep and Pauli measurement primitives and queries localization noise.
    ///
    /// @param layout Prepared logical layout to scan.
    /// @param noise Noise model whose localization decides whether each logical site is noisy.
    /// @return `{noisyLogicalInitialization, noisyLogicalObservables}` where each is true if any matching site
    ///         is noisy at its cycle index.
    ////////////////////////////////////////////////////////////
    static std::pair<bool, bool> LogicalSpamNoiseFlagsFromLayout(const CircuitLayout& layout, Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Applies `CircuitFile` layout rules: strips ideal leading prep, appends the inverse and readout if needed.
    ///
    /// Uses `InitializationAndObservableLabelsFromLogicalLayout` on the loaded layout for labels, then
    /// produces the `CircuitLayout` and SPAM flags passed to `Setup`.
    ///
    /// @param loadedLayout Parsed layout before CircuitFile setup transformations.
    /// @param noise Noise model used to decide whether logical initialization/readout is noisy.
    /// @return Prepared layout plus noisy-initialization and noisy-observable flags.
    /// @throws std::invalid_argument If the layout is empty after removing ideal initialization or has no logical core
    ///         before the implicit noisy readout is added.
    ////////////////////////////////////////////////////////////
    static std::tuple<CircuitLayout, bool, bool> PrepareCircuitFileLayoutForSetup(
        CircuitLayout loadedLayout,
        Noise& noise);
};

#endif  // CIRCUIT_FILE_HPP
