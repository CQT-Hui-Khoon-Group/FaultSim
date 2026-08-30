////////////////////////////////////////////////////////////
/// @file Random.hpp
/// @brief Random Clifford quantum circuit generation and management for quantum simulation.
///
/// This file contains the definition of the Random class, which implements random Clifford
/// quantum circuit generation for FaultSim simulations. The class supports multiple circuit
/// generation strategies including uniform sampling, brickwork patterns, and unitary compilation,
/// with features for circuit caching, nearest-neighbor gate restrictions, and parameterized
/// circuit construction based on qubit count, depth, and generation seeds.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef RANDOM_HPP
#define RANDOM_HPP

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <pybind11/embed.h>
#include <pybind11/stl.h>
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
/// unitary generator compiles a sampled Clifford into the configured Clifford gate basis. The
/// resulting layout registers all qubits for Z-basis measurement.
////////////////////////////////////////////////////////////
class Random : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////////
    /// @brief Construct a random-clifford-circuit instance from a compact spec.
    ///
    /// The constructor parses @p randomConfig, chooses (or regenerates) the
    /// requested circuit, caches it on disk. Three generator tags are recognised:
    ///
    ///   - Uniform: "Uniform|N|D|nn|ids" produces a length-D circuit on
    ///     N qubits, uniformly sampling Clifford gates each cycle; if
    ///     nn==1, CNOT partners are limited to nearest neighbours.
    ///
    ///   - Brickwork: "Brickwork|N|D|ids" alternates layers of single-qubit
    ///     Clifford gates with brick-pattern CNOTs for D cycles.
    ///
    ///   - Unitary: "Unitary|N|ids" draws an N-qubit Clifford unitary circuit that has been
    ///     compiled into H, S, and CNOT gates.
    ///
    ///   ids can either be a single integer or a range of integers given as start:end (inclusive).
    ///   For example, "Uniform|5|32|1|17" produces circuit 17 with 32 cycles on 5 qubits, uniformly sampling Clifford gates each cycle with nearest-neighbor CNOT placement;
    ///   and "Brickwork|5|32|17:20" produces/loads 4 circuits with ids 17, 18, 19, and 20; each of which is a length-32 circuit on 5 qubits,
    ///   with brick-pattern CNOTs for 32 cycles.
    ///
    /// For every call, the constructor first looks for a binary cache file under
    /// Resources/Circuits/Random; if absent it generates the circuit,
    /// serialises it, and reuses that file in subsequent runs.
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
    /// Builds the logical layout implied for SPAM checks (RZ prefix, random body, MZ suffix per component).
    /// For each expanded component layout, queries `noise.localization().IsNoisyOperation(..., "Logical")`
    /// on every logical location in the first and last cycles.
    ///
    /// @param randomArgs Argument string inside `Random(...)`.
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
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @param attributeName The name of the attribute to extract.
    /// @return A pair containing the circuit identifier without the attribute and the attribute value.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::pair<std::string, std::uint64_t> ExtractAttribute(
        const std::string& randomConfig,
        const std::string& attributeName);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Aggregates Random component result matrices into one result series.
    ///
    /// This function combines component result matrices corresponding to different
    /// Random circuit configurations, producing a single series. Inputs may be raw collated data
    /// or fitted data; this function does not itself perform interpolation or fitting. The aggregation behavior is:
    ///   - "AVG": Uniformly averages across all components.
    /// If only one component is present, it is returned as-is.
    ///
    /// Assumes all component result matrices are aligned and have identical shape.
    ///
    /// @param randomConfig The Random circuit configuration string.
    /// @param componentResults A map from circuit config strings to matrices
    ///                         (each matrix contains [x, y, y+, y-, ...]).
    /// @param uncertaintyColumns Tuple of {variance column, lower-CI column, upper-CI column};
    ///        use -1 for absent columns. Variance is propagated with squared uniform weights.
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
    /// Via pybind11 the function seeds Qiskit, draws a random n-qubit Clifford,
    /// transpiles it into the fixed basis {h,s,cx}, converts the result to a DAG
    /// whose layers mirror the circuit drawing, and packs each layer's gates into
    /// a CircuitLayout, mapping gate names to their qubit indices.
    ///
    /// @param numQubits The number of qubits in the Clifford circuit.
    /// @return A CircuitLayout, represented as a vector of instruction cycles,
    ///         where each cycle is a map from gate name ("H", "S", "CNOT") to the
    ///         list of qubit coordinates it acts upon.
    /// @note Internally uses pybind11 to bootstrap the Python interpreter and
    ///       call Qiskit routines; ensure Qiskit is installed in the Python
    ///       environment visible to the application.
    ////////////////////////////////////////////////////////////////////////////////
    static CircuitLayout GenerateRandomCliffordUnitaryCircuit(
        std::uint64_t numQubits);

    ////////////////////////////////////////////////////////////////////////////////
    /// @brief Generate a uniformly-random Clifford circuit of fixed depth.
    ///
    /// Each cycle chooses, per qubit, **either** a single-qubit Clifford gate
    /// (uniform over `SQ_CLIFFORD_OPERATIONS`) **or** a CX involving that qubit
    /// (probability 1/2 each).
    ///   - When a CX is chosen a partner qubit is selected uniformly at random;
    ///     either from *all* qubits or just nearest neighbours depending on
    ///     `enforceNearestNeighbor`.
    ///   - Control / target assignment is 50-50.
    ///   - No qubit participates in more than one gate in the same cycle.
    ///
    /// @param numQubits              number of qubits
    /// @param circuitDepth           number of instruction cycles to generate
    /// @param enforceNearestNeighbor restrict CX partners to |i-j| == 1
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
    ///   - Odd CX layers act on pairs (1,2), (3,4), ...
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
    /// Constructs a random Clifford circuit based on parsed attribute pairs such as type, qubit count,
    /// circuit depth, and generator-specific options. Supports Uniform, Brickwork, and Unitary types.
    /// All fields should be present as named ("QubitCount", "Depth", "CircuitID", etc.).
    ///
    /// @param attributes Vector of (attribute name, value) pairs, typically from ParseAttributes.
    /// @return Tuple of (CircuitLayout, numQubits, depth).
    /// @throws std::invalid_argument if any required attribute is missing or malformed.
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
