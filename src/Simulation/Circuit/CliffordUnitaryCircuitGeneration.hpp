////////////////////////////////////////////////////////////
/// @file CliffordUnitaryCircuitGeneration.hpp
/// @brief Standalone sampling, construction, optimization, and scheduling of Cliffords.
///
/// Samples Bravyi-Maslov canonical layers and expands them directly into H/S/CX
/// operations, without tableau resynthesis or Python. The optional optimizer
/// cancels dependency-adjacent self-inverse pairs; it is not a general transpiler.
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CLIFFORD_UNITARY_CIRCUIT_GENERATION_HPP
#define CLIFFORD_UNITARY_CIRCUIT_GENERATION_HPP

#include <Simulation/Utility/Types.hpp>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Operation index for a single-qubit Hadamard gate.
////////////////////////////////////////////////////////////
inline constexpr std::uint32_t OPERATION_H = 0;
////////////////////////////////////////////////////////////
/// @brief Operation index for a single-qubit S phase gate.
////////////////////////////////////////////////////////////
inline constexpr std::uint32_t OPERATION_S = 1;
////////////////////////////////////////////////////////////
/// @brief Operation index for a controlled-X gate.
////////////////////////////////////////////////////////////
inline constexpr std::uint32_t OPERATION_CX = 2;

////////////////////////////////////////////////////////////
/// @brief One primitive gate represented by its operation index and ordered qubit indices.
///
/// The first element is OPERATION_H, OPERATION_S, or OPERATION_CX. The second
/// contains one target for H/S, or distinct control and target indices for CX,
/// in that order. Indices are zero-based within the declared register.
////////////////////////////////////////////////////////////
using QuantumOperation = std::pair<std::uint32_t, std::vector<std::uint32_t>>;

////////////////////////////////////////////////////////////
/// @struct BravyiMaslovLayers
/// @brief Retained canonical sampling choices, not an exponential unitary matrix.
///
/// For n = numQubits and stride = ceil(n/64), each bit vector has stride words
/// and each matrix has n*stride words in row-major order. Bit q uses bit q%64
/// of word q/64; matrix column bits use the same ordering within each row.
/// Padding bits must be zero. Both gamma matrices are symmetric; both delta
/// matrices are lower triangular with unit diagonal. permutation contains each
/// index in [0,n) exactly once, with permutation[destination] giving the source.
///
/// Additional first-block constraints use h_i = hadamards[i] (as a bit) and
/// p_i = permutation[i]. A gamma1 diagonal bit must be zero when h_i is zero.
/// For i > j, gamma1(i,j) may be nonzero only when both h bits are set, when
/// h_i is set and h_j is clear with p_i < p_j, or when h_i is clear and h_j is
/// set with p_i > p_j. delta1(i,j) may be nonzero only when h_i is clear and
/// h_j is set, when both are set with p_i > p_j, or when both are clear with
/// p_i < p_j. SampleBravyiMaslovLayers constructs data satisfying these rules;
/// ConstructCliffordCircuit validates them before expanding the gates.
/// @note A default-constructed instance has no valid register or layers yet.
////////////////////////////////////////////////////////////
struct BravyiMaslovLayers {
    ////////////////////////////////////////////////////////////
    /// @brief Full register width in [1, UINT32_MAX], including untouched qubits.
    ////////////////////////////////////////////////////////////
    std::uint64_t numQubits = 0;
    ////////////////////////////////////////////////////////////
    /// @brief Packed bits selecting H gates between the permutation and first Borel block.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> hadamards;
    ////////////////////////////////////////////////////////////
    /// @brief Source-wire index for each destination of the intervening qubit permutation.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint32_t> permutation;
    ////////////////////////////////////////////////////////////
    /// @brief Constrained first-block phase matrix: diagonal S gates and off-diagonal CZ gates.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> gamma1;
    ////////////////////////////////////////////////////////////
    /// @brief Constrained first-block CNOT matrix; bit (j,i), j > i, enables CX(i,j).
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> delta1;
    ////////////////////////////////////////////////////////////
    /// @brief Second-block phase matrix with independently sampled diagonal and lower-triangle bits.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> gamma2;
    ////////////////////////////////////////////////////////////
    /// @brief Second-block CNOT matrix with independently sampled bits below the unit diagonal.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> delta2;
    ////////////////////////////////////////////////////////////
    /// @brief Packed bits selecting X factors after the second Borel block's gates.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> pauliX;
    ////////////////////////////////////////////////////////////
    /// @brief Packed bits selecting Z factors, emitted before X on each qubit.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> pauliZ;
};

////////////////////////////////////////////////////////////
/// @brief Samples Clifford parameters using the Bravyi-Maslov quantum-Mallows law.
/// @param numQubits Register width in [1, UINT32_MAX], also representable as size_t.
/// @param seed Reproducible native seed; omission draws seed entropy from random_device.
/// @return Packed sampling parameters, including all Pauli choices.
/// @note Uses ascending ranks and destination-to-source permutations; see README.
///       Uniformity is modulo global phase. Native seeds are not NumPy-compatible.
/// @throws std::invalid_argument For an unsupported width.
/// @throws std::length_error For unrepresentable matrix storage sizes.
////////////////////////////////////////////////////////////
BravyiMaslovLayers SampleBravyiMaslovLayers(
    std::uint64_t numQubits,
    std::optional<std::uint64_t> seed = std::nullopt);

////////////////////////////////////////////////////////////
/// @brief Expands retained layers into the complete, unoptimized H/S/CX sequence.
/// @param layers Packed data satisfying the constraints documented by BravyiMaslovLayers.
/// @return Full H/S/CX sequence: Borel 2, Paulis, permutation, Hadamards, Borel 1.
/// @throws std::invalid_argument For malformed or inconsistent layer data.
/// @throws std::length_error For unrepresentable matrix storage sizes.
/// @note Within each Borel block, CNOTs are emitted in increasing-control order,
///       followed by CZ gates expanded as H-CX-H, then diagonal S gates. Paulis
///       and permutation swaps are also expanded into the same H/S/CX basis.
////////////////////////////////////////////////////////////
std::vector<QuantumOperation> ConstructCliffordCircuit(
    const BravyiMaslovLayers& layers);

////////////////////////////////////////////////////////////
/// @brief Applies the native H/S/CX cancellation pass in place.
/// @param numQubits Register width in [1, UINT32_MAX], including untouched qubits.
/// @param operations Ordered H/S/CX operations; compacted in place at level 1.
/// @param optimizationLevel 0 validates and preserves all operations; 1 cancels HH
///        and identical oriented CX/CX pairs adjacent on all their participating wires.
/// @throws std::invalid_argument For invalid width, operations, or optimization level.
/// @note Intervening operations on disjoint wires do not prevent cancellation.
///       This does not simplify SSSS, commute gates sharing a wire, or perform
///       general Clifford synthesis; the levels do not imply Qiskit equivalence.
////////////////////////////////////////////////////////////
void OptimizeCliffordCircuit(
    std::uint64_t numQubits,
    std::vector<QuantumOperation>& operations,
    unsigned int optimizationLevel = 1);

////////////////////////////////////////////////////////////
/// @brief Assigns earliest dependency-respecting cycles and converts to FaultSim layout.
/// @param numQubits Register width in [1, UINT32_MAX], including untouched qubits.
/// @param operations Ordered primitive operations; empty input is allowed.
/// @return Layout with H/S/CX labels and canonical flat qubit coordinates. No
///         identities, padding, or width metadata are added; empty input returns
///         an empty layout. Gates in one cycle have disjoint qubit support.
/// @throws std::invalid_argument For invalid width, operations, or qubit indices.
////////////////////////////////////////////////////////////
CircuitLayout AssignExecutionCycles(
    std::uint64_t numQubits,
    const std::vector<QuantumOperation>& operations);

////////////////////////////////////////////////////////////
/// @brief Samples and builds a full native Clifford circuit layout.
/// @param numQubits Register width in [1, UINT32_MAX]; retain it separately because
///        the layout may omit untouched qubits or be entirely empty.
/// @param optimizationLevel 0 or 1, defaulting to 1.
/// @param seed Optional native seed; omitted means a newly randomly seeded sample.
/// @return Dependency-respecting H/S/CX layout, without preparation, readout, or noise.
/// @throws std::invalid_argument For unsupported width or optimization level.
/// @throws std::length_error For unrepresentable matrix storage sizes.
/// @see SampleBravyiMaslovLayers, ConstructCliffordCircuit, OptimizeCliffordCircuit, AssignExecutionCycles
////////////////////////////////////////////////////////////
CircuitLayout GenerateCliffordUnitaryCircuit(
    std::uint64_t numQubits,
    unsigned int optimizationLevel = 1,
    std::optional<std::uint64_t> seed = std::nullopt);

#endif  // CLIFFORD_UNITARY_CIRCUIT_GENERATION_HPP
