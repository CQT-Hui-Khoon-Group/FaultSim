////////////////////////////////////////////////////////////
/// @file CliffordUnitaryCircuitGeneration.hpp
/// @brief Standalone sampling, construction, optimization, and scheduling of Cliffords.
///
/// Samples Bravyi-Maslov canonical layers and expands them directly into H/S/CX
/// operations, without tableau resynthesis or Python. The optional optimizer
/// cancels dependency-adjacent self-inverse pairs; it is not a general transpiler.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CLIFFORD_UNITARY_CIRCUIT_GENERATION_HPP
#define CLIFFORD_UNITARY_CIRCUIT_GENERATION_HPP

#include <Simulation/Utility/Types.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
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
/// @brief Canonical sampling choices stored without materializing the unitary matrix.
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
///
/// @param numQubits Register width in [1, UINT32_MAX], also representable as size_t.
/// @param seed Reproducible native seed; omission draws seed entropy from random_device.
/// @return Packed sampling parameters, including all Pauli choices.
/// @note Uses ascending ranks and destination-to-source permutations; see README.
///       Uniformity is modulo global phase. Native seeds are not NumPy-compatible.
/// @throws std::invalid_argument For an unsupported width.
/// @throws std::length_error For unrepresentable matrix storage sizes.
////////////////////////////////////////////////////////////
BravyiMaslovLayers SampleBravyiMaslovLayers(std::uint64_t numQubits, std::optional<std::uint64_t> seed = std::nullopt);

////////////////////////////////////////////////////////////
/// @brief Expands retained layers into the complete, unoptimized H/S/CX sequence.
///
/// @param layers Packed data satisfying the constraints documented by BravyiMaslovLayers.
/// @return Full H/S/CX sequence: Borel 2, Paulis, permutation, Hadamards, Borel 1.
/// @throws std::invalid_argument For malformed or inconsistent layer data.
/// @throws std::length_error For unrepresentable matrix storage sizes.
/// @note Within each Borel block, CNOTs are emitted in increasing-control order,
///       followed by CZ gates expanded as H-CX-H, then diagonal S gates. Paulis
///       and permutation swaps are also expanded into the same H/S/CX basis.
////////////////////////////////////////////////////////////
std::vector<QuantumOperation> ConstructCliffordCircuit(const BravyiMaslovLayers& layers);

////////////////////////////////////////////////////////////
/// @brief Applies the native H/S/CX cancellation pass in place.
///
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
///
/// @param numQubits Register width in [1, UINT32_MAX], including untouched qubits.
/// @param operations Ordered primitive operations; empty input is allowed.
/// @return Layout with H/S/CX labels and canonical flat qubit coordinates. No
///         identities, padding, or width metadata are added; empty input returns
///         an empty layout. Gates in one cycle have disjoint qubit support.
/// @throws std::invalid_argument For invalid width, operations, or qubit indices.
////////////////////////////////////////////////////////////
CircuitLayout AssignExecutionCycles(std::uint64_t numQubits, const std::vector<QuantumOperation>& operations);

////////////////////////////////////////////////////////////
/// @brief Samples and builds a full native Clifford circuit layout.
///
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

////////////////////////////////////////////////////////////
/// @brief Validates and converts the declared register width for native indexing.
///
/// @param numQubits Requested register width.
/// @return Width representable by both size_t and the operation's uint32_t indices.
/// @throws std::invalid_argument If the width is zero or exceeds either representation.
////////////////////////////////////////////////////////////
std::size_t CliffordUnitaryCircuitGenerationValidateWidth(std::uint64_t numQubits);

////////////////////////////////////////////////////////////
/// @brief Computes the number of 64-bit words needed for one packed row.
///
/// @param n Number of meaningful bits in the row.
/// @return Ceiling of n/64, without overflowing an intermediate n+63 sum.
////////////////////////////////////////////////////////////
std::size_t CliffordUnitaryCircuitGenerationWordsPerRow(std::size_t n);

////////////////////////////////////////////////////////////
/// @brief Checks the storage size of an n-row packed matrix.
///
/// @param n Validated positive register width and row count.
/// @param stride Positive number of words per row, obtained from WordsPerRow.
/// @return Total word count n*stride.
/// @throws std::length_error If the word count exceeds vector storage limits.
////////////////////////////////////////////////////////////
std::size_t CliffordUnitaryCircuitGenerationMatrixWords(std::size_t n, std::size_t stride);

////////////////////////////////////////////////////////////
/// @brief Reads a bit from an already sized packed vector.
///
/// @param bits Packed words, with low-index bits stored least-significant-bit first.
/// @param q Bit index within the allocated storage.
/// @return Whether the selected bit is set.
////////////////////////////////////////////////////////////
bool CliffordUnitaryCircuitGenerationBit(const std::vector<std::uint64_t>& bits, std::size_t q);

////////////////////////////////////////////////////////////
/// @brief Sets a sampled true bit without clearing any existing bits.
///
/// @param bits Preallocated, initially zeroed packed storage.
/// @param q Bit index within the allocated storage.
/// @param value True sets the bit; false leaves it unchanged.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationSetBit(std::vector<std::uint64_t>& bits, std::size_t q, bool value);

////////////////////////////////////////////////////////////
/// @brief Reads one entry of an already sized row-major packed matrix.
///
/// @param matrix Packed matrix words.
/// @param stride Number of words per row.
/// @param row Row index within the allocated matrix.
/// @param column Column bit index within the allocated row.
/// @return Whether the selected matrix entry is set.
////////////////////////////////////////////////////////////
bool CliffordUnitaryCircuitGenerationMatrixBit(
    const std::vector<std::uint64_t>& matrix,
    std::size_t stride,
    std::size_t row,
    std::size_t column);

////////////////////////////////////////////////////////////
/// @brief Sets a sampled true matrix entry without clearing existing bits.
///
/// @param matrix Preallocated, initially zeroed row-major packed storage.
/// @param stride Number of words per row.
/// @param row Row index within the allocated matrix.
/// @param column Column bit index within the allocated row.
/// @param value True sets the entry; false leaves it unchanged.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationSetMatrixBit(
    std::vector<std::uint64_t>& matrix,
    std::size_t stride,
    std::size_t row,
    std::size_t column,
    bool value);

////////////////////////////////////////////////////////////
/// @brief Obtains a seed when the caller has not supplied one.
///
/// @return Two random_device draws combined using 32 bits from each draw.
////////////////////////////////////////////////////////////
std::uint64_t CliffordUnitaryCircuitGenerationRandomSeed();

////////////////////////////////////////////////////////////
/// @brief Tests the canonical first-block restriction on a gamma off-diagonal bit.
///
/// @param layers Valid-width Hadamard bits and destination-to-source permutation.
/// @param i Lower-triangle row index.
/// @param j Column index, strictly less than i.
/// @return True when gamma1(i,j) is eligible for sampling; false fixes it at zero.
////////////////////////////////////////////////////////////
bool CliffordUnitaryCircuitGenerationAllowsGamma1(const BravyiMaslovLayers& layers, std::size_t i, std::size_t j);

////////////////////////////////////////////////////////////
/// @brief Tests the canonical first-block restriction on a delta off-diagonal bit.
///
/// @param layers Valid-width Hadamard bits and destination-to-source permutation.
/// @param i Lower-triangle row index.
/// @param j Column index, strictly less than i.
/// @return True when delta1(i,j) is eligible for sampling; false fixes it at zero.
////////////////////////////////////////////////////////////
bool CliffordUnitaryCircuitGenerationAllowsDelta1(const BravyiMaslovLayers& layers, std::size_t i, std::size_t j);

////////////////////////////////////////////////////////////
/// @brief Validates the dimensions and unused padding of packed layer storage.
///
/// @param bits Packed vector or matrix words.
/// @param n Number of meaningful bits per row.
/// @param rows One for a bit vector, or n for a matrix.
/// @param stride WordsPerRow(n); rows*stride must already be representable.
/// @throws std::invalid_argument If dimensions differ or a padding bit is nonzero.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationValidatePacked(
    const std::vector<std::uint64_t>& bits,
    std::size_t n,
    std::size_t rows,
    std::size_t stride);

////////////////////////////////////////////////////////////
/// @brief Checks every storage, permutation, and canonical matrix constraint.
///
/// @param layers Retained sampling choices to validate before gate construction.
/// @throws std::invalid_argument If any BravyiMaslovLayers invariant is violated.
/// @throws std::length_error If the declared matrix storage size is unrepresentable.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationValidateLayers(const BravyiMaslovLayers& layers);

////////////////////////////////////////////////////////////
/// @brief Checks primitive gate labels, arities, and register coordinates.
///
/// @param numQubits Declared positive register width.
/// @param operations Ordered gates; an empty sequence is valid.
/// @throws std::invalid_argument For unsupported widths or gates, out-of-range
///         indices, incorrect arities, or a CX with equal control and target.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationValidateOperations(
    std::uint64_t numQubits,
    const std::vector<QuantumOperation>& operations);

////////////////////////////////////////////////////////////
/// @brief Appends one single-qubit primitive without additional validation.
///
/// @param operations Destination sequence in execution order.
/// @param operation OPERATION_H or OPERATION_S.
/// @param qubit Validated target index.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationAppendSingle(
    std::vector<QuantumOperation>& operations,
    std::uint32_t operation,
    std::uint32_t qubit);

////////////////////////////////////////////////////////////
/// @brief Appends one controlled-X primitive without additional validation.
///
/// @param operations Destination sequence in execution order.
/// @param control Validated control index.
/// @param target Validated target index, distinct from control.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationAppendCX(
    std::vector<QuantumOperation>& operations,
    std::uint32_t control,
    std::uint32_t target);

////////////////////////////////////////////////////////////
/// @brief Expands a retained Hadamard-free Borel block into primitive gates.
///
/// @param operations Destination sequence; existing gates remain before this block.
/// @param n Validated register width.
/// @param gamma Validated symmetric packed phase matrix: CZ off diagonal, S on diagonal.
/// @param delta Validated unit-lower-triangular packed matrix selecting CX gates.
/// @note Emits increasing-control CNOTs, then H-CX-H expansions of CZ, then S.
////////////////////////////////////////////////////////////
void CliffordUnitaryCircuitGenerationAppendBorel(
    std::vector<QuantumOperation>& operations,
    std::size_t n,
    const std::vector<std::uint64_t>& gamma,
    const std::vector<std::uint64_t>& delta);

#endif  // CLIFFORD_UNITARY_CIRCUIT_GENERATION_HPP
