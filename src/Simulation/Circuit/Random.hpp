////////////////////////////////////////////////////////////
/// @file Random.hpp
/// @brief Random Clifford quantum circuit generation and management for quantum simulation.
///
/// This file contains the definition of the Random class, which implements random Clifford
/// quantum circuit generation for FaultSim simulations. The class supports multiple circuit
/// generation strategies including uniform sampling, brickwork patterns, and unitary compilation,
/// with features for circuit caching, nearest-neighbor gate restrictions, and parameterized
/// circuit construction based on qubit count, depth, and persistent circuit indices.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef RANDOM_HPP
#define RANDOM_HPP

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "CircuitBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Directory path for random circuit cache files.
///
/// @return Path to the Random circuit cache directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetRandomCircuitDir();

////////////////////////////////////////////////////////////
/// @class Random
/// @brief Represents a random Clifford circuit for simulation.
///
/// Generates cached random Clifford circuits using a selected generator. Layered generators
/// accept a circuit depth, the uniform generator optionally restricts controlled-NOT (CNOT) placement, and the
/// unitary generator expands sampled canonical layers directly into H/S/CX gates. The declared
/// register width is preserved through encoding, including wires absent from the stored layout.
/// When logical readout is noisy, the inverse circuit and a Z-basis readout are appended to the body, and a noisy
/// logical initialization prepends a +Z reset; otherwise the body is stored unchanged.
////////////////////////////////////////////////////////////
class Random : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a random-clifford-circuit instance from a compact spec.
    ///
    /// The constructor parses the arguments of @p circuitIdentifier, loads the requested
    /// cached circuits, and generates and saves any missing bodies. Three generator tags are recognised:
    ///
    ///   - Uniform: "Uniform|N|D|nn|ids" produces a length-D circuit on
    ///     N qubits, uniformly sampling Clifford gates each cycle; nn is 0 or 1, and
    ///     nn==1 limits CNOT partners to nearest neighbours.
    ///
    ///   - Brickwork: "Brickwork|N|D|ids" alternates layers of single-qubit
    ///     Clifford gates with brick-pattern CNOTs for D cycles.
    ///
    ///   - Unitary: "Unitary|N|ids" samples an N-qubit Clifford and expands it natively
    ///     into H/S/CX gates using optimization level 1 on a cache miss.
    ///
    ///   ids is one integer or an inclusive range start:end. For example, "Uniform|5|32|1|17" is circuit 17:
    ///   32 cycles on 5 qubits with nearest-neighbor CNOTs; "Brickwork|5|32|17:20" is the four 32-cycle,
    ///   5-qubit brickwork circuits with ids 17 to 20.
    ///
    /// The normalized identifier, circuit identifier (ID) included, determines each circuit: GetRandomCircuit() seeds
    /// its generator with DeriveSeed() of the component identifier, so the same identifier gives the same circuit on
    /// every machine and different IDs give different circuits. Generated bodies are cached under
    /// GetRandomCircuitDir() and reused unless explicit cache invalidation is requested.
    /// All components in one constructed instance must declare the same width. Logical state preparation and
    /// measurement (SPAM) queries and encoding initialization cover every declared wire, including untouched wires.
    ///
    /// @param circuitIdentifier The identifier of the circuit being constructed.
    /// @param noiseScheme The noise to be applied in the simulation.
    /// @param noiseRange A tuple containing the min, max, and resolution of the configured physical noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme The encoding scheme for the logical qubits.
    /// @param decoderNames The list of decoders to be used in the simulation.
    /// @param simulatorIdentifier Quantum simulator backend identifier (see Simulator).
    /// @param quickSimulation Whether to use noise, decoding, and encoding properties to
    ///        speed up the simulation without loss of accuracy.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative Pauli transfer matrix (PTM) allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    /// @throws std::invalid_argument If the generator tag or field count is invalid, the qubit count or a
    ///         layered-generator depth is zero, a numeric field is malformed, the components declare different
    ///         register widths, or several components have noisy logical SPAM.
    ////////////////////////////////////////////////////////////
    Random(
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
    /// @brief Normalizes the argument format of a Random circuit configuration string.
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @return The normalized circuit configuration string.
    /// @throws std::invalid_argument If the generator tag is unknown, its field count is wrong, or the qubit-count
    ///         or circuit-ID field is malformed.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& randomConfig);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the component circuit configurations for a Random composite configuration.
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @return A vector of Random circuit configurations.
    /// @throws std::invalid_argument If the generator tag is unknown, its field count is wrong, or the qubit-count
    ///         or circuit-ID field is malformed.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentCircuitConfigurations(const std::string& randomConfig);

    ////////////////////////////////////////////////////////////
    /// @brief Loads one concrete random circuit and returns its qubit and gate counts.
    ///
    /// Uses the same generated or cached circuit body as simulation, and counts every nonidentity
    /// operation using `CountCircuitGates`.
    ///
    /// @param randomConfig Concrete Random arguments.
    /// @return Pair whose first value is logical qubit count and second value is nonidentity gate count.
    ////////////////////////////////////////////////////////////
    static std::pair<std::size_t, std::size_t> GetLogicalQubitAndGateCount(const std::string& randomConfig);

    ////////////////////////////////////////////////////////////
    /// @brief True if logical cycle 0 (register prep / Pauli resets) or the final cycle (Pauli readout) is noisy.
    ///
    /// Loads one concrete body and queries every registered Pauli reset and readout
    /// operation at cycle 0 and body depth + 1, respectively, using operation level
    /// `Logical`. This check evaluates hypothetical sites without inspecting appended
    /// RZ/MZ operations. Every declared wire is checked, including untouched wires.
    ///
    /// @param randomArgs Concrete argument string inside `Random(...)`.
    /// @param noise Noise model for localization queries.
    /// @return True if any logical preparation or readout site is noisy.
    ////////////////////////////////////////////////////////////
    static bool HasSPAMErrors(const std::string& randomArgs, Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Merge hint for Random composites; always returns false.
    ///
    /// @param randomConfig Argument string inside `Random(...)`.
    /// @param noise Unused; present for a uniform application programming interface (API) with other circuit types.
    /// @return Always `false` so multi-component Random configs are split when SPAM checks pass.
    ////////////////////////////////////////////////////////////
    static bool ComponentsShareCircuitBody(const std::string& randomConfig, Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Extracts a sweep-factor attribute value from a Random circuit configuration string.
    ///
    /// Given a Random circuit argument string (e.g., "Uniform|5|32|1|17") and an attribute name
    /// ("QubitCount" or "Depth"), this function parses the argument string, extracts the
    /// requested attribute value, and reconstructs a configuration string with that attribute removed.
    /// QubitCount also removes CircuitID from the grouping key. A Unitary configuration has no
    /// depth field, so Depth returns the loaded circuit depth and leaves the arguments intact.
    /// Loading may generate a missing cached circuit.
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @param attributeName The name of the attribute to extract: "QubitCount" or "Depth".
    /// @return A pair containing the argument string without the attribute and the attribute value.
    /// @throws std::invalid_argument If @p attributeName is neither "QubitCount" nor "Depth".
    ////////////////////////////////////////////////////////////
    static std::pair<std::string, std::uint64_t> ExtractAttribute(
        const std::string& randomConfig,
        const std::string& attributeName);

    ////////////////////////////////////////////////////////////
    /// @brief Aggregates Random component result matrices into one result series.
    ///
    /// All supplied components receive equal weight after restriction to their exactly shared x-values; a single
    /// component is returned as-is. Inputs may be raw collated data or fitted data.
    ///
    /// @param randomConfig Unused; retained for the common circuit aggregation interface.
    /// @param componentResults A map from circuit config strings to matrices
    ///                         (columns begin with x and mean; uncertainty columns are explicit).
    /// @param uncertaintyColumns Tuple of {variance column, lower confidence-interval (CI) column, upper-CI column};
    ///        use -1 for absent columns. Includes propagated estimator uncertainty and
    ///        finite-ensemble uncertainty as implemented by UniformAverageKeyedDataVectors.
    /// @param confidenceLevel Confidence level used to decompose CI-only inputs and reconstruct CIs.
    /// @return A single aggregated result matrix.
    ////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& randomConfig,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    ////////////////////////////////////////////////////////////
    /// @brief Generates a random n-qubit Clifford circuit decomposed into H, S, and CX,
    ///        scheduled into disjoint clock cycles.
    ///
    /// Samples Bravyi-Maslov canonical layers and expands them directly into H/S/CX gates.
    ///
    /// @param numQubits Register width, including untouched qubits.
    /// @param optimizationLevel 0 preserves the sequence; 1 cancels dependency-adjacent HH
    ///        and identical oriented CX/CX pairs.
    /// @param seed Seed of the std::mt19937_64 engine; the same seed gives the same circuit.
    /// @return Dependency-respecting H/S/CX cycles; identity may return an empty layout.
    /// @throws std::invalid_argument If the width is unsupported or @p optimizationLevel is not 0 or 1.
    /// @throws std::length_error If the packed matrix storage size is not representable.
    /// @see GenerateCliffordUnitaryCircuit
    ////////////////////////////////////////////////////////////
    static CircuitLayout GenerateRandomCliffordUnitaryCircuit(
        std::uint64_t numQubits,
        unsigned int optimizationLevel,
        std::uint64_t seed);

    ////////////////////////////////////////////////////////////
    /// @brief Generates a fixed-depth circuit by sampling local Clifford gates and CX pairs.
    ///
    /// Sampling is nonuniform over the full n-qubit Clifford group.
    /// Each cycle visits qubits in shuffled order. Each unoccupied qubit chooses
    /// a single-qubit gate or attempts a CX with equal probability; if no partner
    /// is available, it receives a single-qubit gate instead.
    ///   - Single-qubit gates are uniform over `SQ_CLIFFORD_OPERATIONS`.
    ///   - CX partners are uniform over available qubits, restricted to the two
    ///     periodic ring neighbours when `enforceNearestNeighbor` is true.
    ///   - Control / target assignment is 50-50.
    ///   - No qubit participates in more than one gate in the same cycle.
    ///
    /// All choices use the portable draws DrawIndex() on std::mt19937_64 and the sorted gate list from
    /// SortedSingleQubitCliffordGates(), so a seed gives the same circuit with every standard library.
    ///
    /// @param numQubits              number of qubits
    /// @param circuitDepth           number of instruction cycles to generate
    /// @param enforceNearestNeighbor Whether to restrict CX partners to adjacent indices modulo numQubits.
    /// @param seed Engine seed; configured circuits pass DeriveSeed() of their identifier.
    /// @return CircuitLayout with cycles 0 ... circuitDepth-1.
    /// @throws std::invalid_argument If @p numQubits or @p circuitDepth is zero.
    ////////////////////////////////////////////////////////////
    static CircuitLayout GenerateRandomUniformCliffordCircuit(
        std::uint64_t numQubits,
        std::uint64_t circuitDepth,
        bool enforceNearestNeighbor,
        std::uint64_t seed);

    ////////////////////////////////////////////////////////////
    /// @brief Brick-work Clifford circuit: (single-qubit layer -> CX layer) repeated.
    ///
    /// Pattern:
    ///   - Even CX layers act on pairs (0,1), (2,3), ...
    ///   - Odd CX layers act on pairs (1,2), (3,4), ... with target indices modulo n.
    ///     This includes the (n-1,0) pair for even n. Even CX layers omit an unpaired
    ///     final qubit when n is odd.
    /// Between every CX layer a layer of random single-qubit Clifford gates is
    /// applied (one gate per qubit, chosen uniformly with DrawIndex() from
    /// SortedSingleQubitCliffordGates(), so a seed gives the same circuit with every standard library).
    ///
    /// @param numQubits number of qubits
    /// @param circuitDepth number of circuit cycles
    /// @param seed Engine seed; configured circuits pass DeriveSeed() of their identifier.
    /// @return CircuitLayout with numQubits qubits and circuitDepth cycles.
    /// @throws std::invalid_argument If @p numQubits or @p circuitDepth is zero.
    ////////////////////////////////////////////////////////////
    static CircuitLayout GenerateBrickworkCliffordCircuit(
        std::uint64_t numQubits,
        std::uint64_t circuitDepth,
        std::uint64_t seed);

    ////////////////////////////////////////////////////////////
    /// @brief Parses a random circuit configuration string into a vector of (attribute, value) pairs.
    ///
    /// Supports Uniform, Brickwork, and Unitary tags. Maps each parameter to a user-friendly name.
    ///
    /// @param randomConfig Generator tag and parameters separated by '|' (e.g. "Uniform|5|32|1|17").
    /// @return Vector of (attribute name, value as string) pairs.
    /// @throws std::invalid_argument If the config string is malformed.
    ////////////////////////////////////////////////////////////
    static std::vector<std::pair<std::string, std::string>> ParseAttributes(const std::string& randomConfig);

    ////////////////////////////////////////////////////////////
    /// @brief Generates (or loads) a random Clifford circuit layout from an attribute vector.
    ///
    /// Supports Uniform, Brickwork, and Unitary types. Attributes are read in ParseAttributes
    /// order without name lookup. Their parsed values form the canonical identifier
    /// `Random(<type>|...|<CircuitID>)`, with the nearest-neighbor flag written as 1 or 0, and the binary
    /// cache filename. A missing body is generated from a std::mt19937_64 engine seeded with DeriveSeed() of the
    /// canonical identifier (Unitary at optimization level 1), so the identifier, CircuitID included, determines
    /// the circuit. The body is then written atomically; concurrent writers of one identifier write identical
    /// bytes. Existing bodies are loaded unless explicit cache invalidation is requested, and a cache file that
    /// fails to load is deleted and regenerated silently. The declared width comes from QubitCount independently
    /// of the cached layout's support. Thus an empty identity body is valid.
    ///
    /// @param attributes Non-empty vector from ParseAttributes for one concrete configuration,
    ///        with ranges expanded to scalar values.
    /// @return Tuple of (CircuitLayout, declared numQubits, depth). Unitary depth is the
    ///         layout's cycle count; layered generators return their requested depth.
    /// @throws std::invalid_argument If the generator is unsupported, the field count is incorrect, a qubit, depth or
    ///         CircuitID field is malformed, or a Uniform nearest-neighbor flag is not 0 or 1. Generator parameter
    ///         checks run on cache misses.
    /// @throws std::runtime_error If a generated body cannot be written.
    ////////////////////////////////////////////////////////////
    static std::tuple<CircuitLayout, std::uint64_t, std::uint64_t> GetRandomCircuit(
        const std::vector<std::pair<std::string, std::string>>& attributes);

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CircuitBase object.
    ///
    /// It returns a unique pointer to a new instance of the Random class.
    ///
    /// @return A unique pointer to a copy of the Random object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Lists the single-qubit Clifford gate labels in sorted order.
    ///
    /// SQ_CLIFFORD_OPERATIONS is an unordered set whose iteration order depends on the standard library, so the
    /// generators index this sorted copy instead.
    ///
    /// @return Sorted labels of SQ_CLIFFORD_OPERATIONS.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> SortedSingleQubitCliffordGates();

    ////////////////////////////////////////////////////////////
    /// @brief Expands an integer field that may be a single value or a range.
    ///
    /// Supports:
    /// - "N"
    /// - "start:end"
    /// - "start:end:step" (only when @p allowStep is true)
    ///
    /// @param field Raw field text to parse.
    /// @param fieldName Friendly field name for error messages.
    /// @param allowStep Whether "start:end:step" is allowed.
    /// @return Expanded list of non-negative integer values.
    /// @throws std::invalid_argument If a value is malformed, a range has other than two or three parts, a step is
    ///         given while @p allowStep is false, or the step is zero or the start exceeds the end.
    ////////////////////////////////////////////////////////////
    static std::vector<std::uint64_t> ExpandIntegerField(
        const std::string& field,
        const std::string& fieldName,
        bool allowStep);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes an integer field to canonical string form.
    ///
    /// This validates the field and rewrites it into normalized format:
    /// - single value -> "N"
    /// - range -> "start:end"
    /// - stepped range -> "start:end:step" (when step is supported)
    ///
    /// @param field Raw field text to normalize.
    /// @param fieldName Friendly field name for error messages.
    /// @param allowStep Whether "start:end:step" is allowed.
    /// @return Normalized field string.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeIntegerField(const std::string& field, const std::string& fieldName, bool allowStep);
};

#endif  // RANDOM_HPP
