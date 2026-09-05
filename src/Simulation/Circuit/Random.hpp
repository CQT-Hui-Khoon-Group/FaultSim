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
/// Author: Mark Myers II with the aid of Cursor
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

////////////////////////////////////////////
/// @brief Directory path for random circuit cache files.
///
/// @return Path to the Random circuit cache directory.
////////////////////////////////////////////
inline std::filesystem::path GetRandomCircuitDir() {
  return GetCircuitsPath() / "Random";
}

////////////////////////////////////////////////////////////
/// @class Random
/// @brief Represents a random Clifford circuit for simulation.
///
/// Generates cached random Clifford circuits using a selected generator. Layered generators
/// accept a circuit depth, the uniform generator optionally restricts CNOT placement, and the
/// unitary generator expands sampled canonical layers directly into H/S/CX gates. The declared
/// register width is preserved through encoding, including wires absent from the stored layout.
/// Simulation benchmarks the prepared state using the inverse circuit and Z-basis readout.
////////////////////////////////////////////////////////////
class Random : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////////
    /// @brief Construct a random-clifford-circuit instance from a compact spec.
    ///
    /// The constructor parses the arguments of @p circuitIdentifier, loads the requested
    /// cached circuits, and generates and saves any missing bodies. Three generator tags are recognised:
    ///
    ///   - Uniform: "Uniform|N|D|nn|ids" produces a length-D circuit on
    ///     N qubits, uniformly sampling Clifford gates each cycle; if
    ///     nn==1, CNOT partners are limited to nearest neighbours.
    ///
    ///   - Brickwork: "Brickwork|N|D|ids" alternates layers of single-qubit
    ///     Clifford gates with brick-pattern CNOTs for D cycles.
    ///
    ///   - Unitary: "Unitary|N|ids" samples an N-qubit Clifford and expands it natively
    ///     into H/S/CX gates using optimization level 1 on a cache miss.
    ///
    ///   ids can either be a single integer or a range of integers given as start:end (inclusive).
    ///   For example, "Uniform|5|32|1|17" produces circuit 17 with 32 cycles on 5 qubits, uniformly sampling Clifford gates each cycle with nearest-neighbor CNOT placement;
    ///   and "Brickwork|5|32|17:20" produces/loads 4 circuits with ids 17, 18, 19, and 20; each of which is a length-32 circuit on 5 qubits,
    ///   with brick-pattern CNOTs for 32 cycles.
    ///
    /// Circuit IDs select persistent cache entries under GetRandomCircuitDir(); they are
    /// not RNG seeds. Existing layouts are reused unless explicit cache invalidation is requested.
    /// All components in one constructed instance must declare the same width. Logical SPAM
    /// queries and encoding initialization cover every declared wire, including untouched wires.
    ///
    /// @param circuitIdentifier The identifier of the circuit being constructed.
    /// @param noiseScheme The noise to be applied in the simulation.
    /// @param noiseRange A tuple containing the min, max, and resolution of the configured physical noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme The encoding scheme for the logical qubits.
    /// @param decoderNames The list of decoders to be used in the simulation.
    /// @param simulatorIdentifier Quantum simulator backend (@c StabilizerState, @c StateVector, @c DensityMatrix).
    /// @param quickSimulation Whether to use noise, decoding, and encoding properties to
    ///        speed up the simulation without loss of accuracy.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative PTM allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    ///
    /// @throws std::invalid_argument If the generator tag or field count is invalid, the qubit
    ///        count or a layered-generator depth is zero, or a numeric field is malformed.
    ///        Also thrown for mixed register widths or multiple components with noisy logical SPAM.
    ////////////////////////////////////////////////////////////////
    Random(
        const std::string& circuitIdentifier,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const std::string& simulatorIdentifier,
        const bool quickSimulation,
        NoisePlacement noisePlacement = NoisePlacement::after,
        double decompositionApproximationTolerance = 0.0);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format of a Random circuit configuration string.
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @return The normalized circuit configuration string.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(
        const std::string& randomConfig);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Returns the component circuit configurations for a Random composite configuration.
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @return A vector of Random circuit configurations.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentCircuitConfigurations(
        const std::string& randomConfig);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Loads one concrete random circuit and returns its qubit and gate counts.
    ///
    /// Uses the same generated or cached circuit body as simulation, and counts every nonidentity
    /// operation using `CountCircuitGates`.
    ///
    /// @param randomConfig Concrete Random arguments.
    /// @return Pair whose first value is logical qubit count and second value is nonidentity gate count.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::pair<std::size_t, std::size_t> GetLogicalQubitAndGateCount(
        const std::string& randomConfig);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief True if logical cycle 0 (register prep / Pauli resets) or the final cycle (Pauli readout) is noisy.
    ///
    /// Loads one concrete body and queries every registered Pauli reset and readout
    /// operation at cycle 0 and body depth + 1, respectively, using operation level
    /// `Logical`. This is a hypothetical-site check, not an inspection of appended
    /// RZ/MZ operations. Every declared wire is checked, including untouched wires.
    ///
    /// @param randomArgs Concrete argument string inside `Random(...)`.
    /// @param noise Noise model for localization queries.
    /// @return True if any logical preparation or readout site is noisy.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static bool HasSPAMErrors(
        const std::string& randomArgs,
        Noise& noise);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Merge hint for Random composites: current implementation always returns false.
    ///
    /// @param randomConfig Argument string inside `Random(...)`.
    /// @param noise Unused by the current implementation; kept for a uniform API with other circuit types.
    /// @return Always `false` so multi-component Random configs are split when SPAM checks pass.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static bool ComponentsShareCircuitBody(
        const std::string& randomConfig,
        Noise& noise);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Extracts a sweep-factor attribute value from a Random circuit configuration string.
    ///
    /// Given a Random circuit argument string (e.g., "Uniform|5|32|1|17") and an attribute name
    /// (e.g., "QubitCount" or "Depth"), this function parses the argument string, extracts the
    /// requested attribute value, and reconstructs a configuration string with that attribute removed.
    /// QubitCount also removes CircuitID from the grouping key. If the attribute
    /// is absent, the loaded circuit depth is returned and the arguments remain intact.
    /// Loading may generate a missing cached circuit.
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @param attributeName The name of the attribute to extract.
    /// @return A pair containing the argument string without the attribute and the attribute value.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::pair<std::string, std::uint64_t> ExtractAttribute(
        const std::string& randomConfig,
        const std::string& attributeName);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Aggregates Random component result matrices into one result series.
    ///
    /// This function combines component result matrices corresponding to different
    /// Random circuit configurations, producing a single series. Inputs may be raw collated data
    /// or fitted data; this function does not itself perform interpolation or fitting.
    /// All supplied components receive equal weight; there is no aggregation-mode argument.
    /// If only one component is present, it is returned as-is.
    ///
    /// Assumes all component result matrices are aligned and have identical shape.
    ///
    /// @param randomConfig Unused; retained for the common circuit aggregation interface.
    /// @param componentResults A map from circuit config strings to matrices
    ///                         (columns begin with x and mean; uncertainty columns are explicit).
    /// @param uncertaintyColumns Tuple of {variance column, lower-CI column, upper-CI column};
    ///        use -1 for absent columns. Includes propagated estimator uncertainty and
    ///        finite-ensemble uncertainty as implemented by UniformAverageKeyedDataVectors.
    /// @param confidenceLevel Confidence level used to decompose CI-only inputs and reconstruct CIs.
    /// @return A single aggregated result matrix.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& randomConfig,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    ////////////////////////////////////////////////////////////////////////////////
    /// @brief Generate a random n-qubit Clifford circuit decomposed into H, S, and CX,
    ///        scheduled into disjoint clock cycles.
    ///
    /// Samples retained Bravyi-Maslov layers and constructs H/S/CX directly in C++.
    /// No Python runtime or tableau-to-circuit resynthesis is involved.
    ///
    /// @param numQubits Register width, including untouched qubits.
    /// @param optimizationLevel 0 preserves the sequence; 1 cancels dependency-adjacent HH
    ///        and identical oriented CX/CX pairs. These are native levels, not a full transpiler.
    /// @param seed Optional reproducible native seed; omission uses fresh randomness.
    /// @return Dependency-respecting H/S/CX cycles; identity may return an empty layout.
    /// @throws std::invalid_argument For unsupported widths or optimization levels.
    /// @throws std::length_error For unrepresentable packed matrix storage sizes.
    /// @see GenerateCliffordUnitaryCircuit
    ////////////////////////////////////////////////////////////////////////////////
    static CircuitLayout GenerateRandomCliffordUnitaryCircuit(
        std::uint64_t numQubits,
        unsigned int optimizationLevel = 1,
        std::optional<std::uint64_t> seed = std::nullopt);

    ////////////////////////////////////////////////////////////////////////////////
    /// @brief Generate a fixed-depth circuit by sampling local Clifford gates and CX pairs.
    ///
    /// This is not uniform sampling from the full n-qubit Clifford group.
    /// Each cycle visits qubits in shuffled order. Each unoccupied qubit chooses
    /// a single-qubit gate or attempts a CX with equal probability; if no partner
    /// is available, it receives a single-qubit gate instead.
    ///   - Single-qubit gates are uniform over `SQ_CLIFFORD_OPERATIONS`.
    ///   - CX partners are uniform over available qubits, restricted to the two
    ///     periodic ring neighbours when `enforceNearestNeighbor` is true.
    ///   - Control / target assignment is 50-50.
    ///   - No qubit participates in more than one gate in the same cycle.
    ///
    /// @param numQubits              number of qubits
    /// @param circuitDepth           number of instruction cycles to generate
    /// @param enforceNearestNeighbor Restrict CX partners to adjacent indices modulo numQubits.
    ///
    /// @return CircuitLayout with cycles 0 ... circuitDepth-1.
    ////////////////////////////////////////////////////////////////////////////////
    static CircuitLayout GenerateRandomUniformCliffordCircuit(
        std::uint64_t numQubits,
        std::uint64_t circuitDepth,
        bool enforceNearestNeighbor);

    ////////////////////////////////////////////////////////////////////////////////
    /// @brief Brick-work Clifford circuit: (SQ layer -> CX layer) repeated.
    ///
    /// Pattern:
    ///   - Even CX layers act on pairs (0,1), (2,3), ...
    ///   - Odd CX layers act on pairs (1,2), (3,4), ... with target indices modulo n.
    ///     This includes the (n-1,0) pair for even n. Even CX layers omit an unpaired
    ///     final qubit when n is odd.
    /// Between every CX layer a layer of random single-qubit Clifford gates is
    /// applied (one gate per qubit, chosen uniformly).
    ///
    /// @param numQubits number of qubits
    /// @param circuitDepth number of circuit cycles
    ///
    /// @return CircuitLayout with numQubits qubits and circuitDepth cycles.
    ////////////////////////////////////////////////////////////////////////////////
    static CircuitLayout GenerateBrickworkCliffordCircuit(
        std::uint64_t numQubits,
        std::uint64_t circuitDepth);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Parses a random circuit configuration string into a vector of (attribute, value) pairs.
    ///
    /// Supports Uniform, Brickwork, and Unitary tags. Maps each parameter to a user-friendly name.
    ///
    /// @param randomConfig Generator tag and parameters separated by '|' (e.g. "Uniform|5|32|1|17").
    /// @return Vector of (attribute name, value as string) pairs.
    /// @throws std::invalid_argument if the config string is malformed.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::pair<std::string, std::string>> ParseAttributes(
        const std::string& randomConfig);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Generates (or loads) a random Clifford circuit layout from an attribute vector.
    ///
    /// Supports Uniform, Brickwork, and Unitary types. Attributes are read in ParseAttributes
    /// order, not looked up by name, and their values form the binary cache filename.
    /// Existing bodies are loaded unless explicit cache invalidation is requested. A missing
    /// Unitary body is generated at native optimization level 1 with fresh randomness.
    /// CircuitID selects the cache entry and is not a seed; the declared width comes from
    /// QubitCount, not from the cached layout's support. Thus an empty identity body is valid.
    ///
    /// @param attributes Non-empty vector from ParseAttributes for one concrete configuration,
    ///        with scalar values rather than unexpanded ranges.
    /// @return Tuple of (CircuitLayout, declared numQubits, depth). Unitary depth is the
    ///         layout's cycle count; layered generators return their requested depth.
    /// @throws std::invalid_argument For an unsupported generator, incorrect field count,
    ///         or malformed qubit/depth fields. Generator parameter checks run on cache misses.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::tuple<CircuitLayout, std::uint64_t, std::uint64_t> GetRandomCircuit(
        const std::vector<std::pair<std::string, std::string>>& attributes);

    /////////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CircuitBase object.
    ///
    /// It returns a unique pointer to a new instance of the Random class.
    ///
    /// @return A unique pointer to a copy of the Random object.
    /////////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override;

  private:
    //////////////////////////////////////////////////////////////////////////////////////////////////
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
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::uint64_t> ExpandIntegerField(
        const std::string& field,
        const std::string& fieldName,
        bool allowStep);

    //////////////////////////////////////////////////////////////////////////////////////////////////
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
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string NormalizeIntegerField(
        const std::string& field,
        const std::string& fieldName,
        bool allowStep);
};

#endif  // RANDOM_HPP
