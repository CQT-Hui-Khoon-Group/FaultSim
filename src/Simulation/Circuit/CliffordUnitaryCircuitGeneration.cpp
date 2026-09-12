////////////////////////////////////////////////////////////
/// @file CliffordUnitaryCircuitGeneration.cpp
/// @brief Native Clifford sampling, H/S/CX construction, optimization, and scheduling.
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CliffordUnitaryCircuitGeneration.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

  ////////////////////////////////////////////////////////////
  /// @brief Sentinel for a wire with no surviving predecessor in the cancellation pass.
  ////////////////////////////////////////////////////////////
  constexpr std::size_t NO_OPERATION = std::numeric_limits<std::size_t>::max();

  ////////////////////////////////////////////////////////////
  /// @brief Validates and converts the declared register width for native indexing.
  /// @param numQubits Requested register width.
  /// @return Width representable by both size_t and the operation's uint32_t indices.
  /// @throws std::invalid_argument If the width is zero or exceeds either representation.
  ////////////////////////////////////////////////////////////
  std::size_t ValidateWidth(
      std::uint64_t numQubits) {
    if (numQubits == 0 || numQubits > std::numeric_limits<std::uint32_t>::max() || numQubits > std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("numQubits must be in [1, UINT32_MAX] and fit size_t");
    }
    return static_cast<std::size_t>(numQubits);
  }

  ////////////////////////////////////////////////////////////
  /// @brief Computes the number of 64-bit words needed for one packed row.
  /// @param n Number of meaningful bits in the row.
  /// @return Ceiling of n/64, without overflowing an intermediate n+63 sum.
  ////////////////////////////////////////////////////////////
  std::size_t WordsPerRow(
      std::size_t n) {
    return n / 64 + (n % 64 != 0);
  }

  ////////////////////////////////////////////////////////////
  /// @brief Checks the storage size of an n-row packed matrix.
  /// @param n Validated positive register width and row count.
  /// @param stride Positive number of words per row, obtained from WordsPerRow.
  /// @return Total word count n*stride.
  /// @throws std::length_error If the word count exceeds vector storage limits.
  ////////////////////////////////////////////////////////////
  std::size_t MatrixWords(
      std::size_t n, std::size_t stride) {
    if (n > std::vector<std::uint64_t>().max_size() / stride) {
      throw std::length_error("Packed Clifford matrices exceed addressable storage");
    }
    return n * stride;
  }

  ////////////////////////////////////////////////////////////
  /// @brief Reads a bit from an already sized packed vector.
  /// @param bits Packed words, with low-index bits stored least-significant-bit first.
  /// @param q Bit index within the allocated storage.
  /// @return Whether the selected bit is set.
  ////////////////////////////////////////////////////////////
  bool Bit(
      const std::vector<std::uint64_t>& bits, std::size_t q) {
    return (bits[q / 64] >> (q % 64)) & 1U;
  }

  ////////////////////////////////////////////////////////////
  /// @brief Sets a sampled true bit without clearing any existing bits.
  /// @param bits Preallocated, initially zeroed packed storage.
  /// @param q Bit index within the allocated storage.
  /// @param value True sets the bit; false leaves it unchanged.
  ////////////////////////////////////////////////////////////
  void SetBit(
      std::vector<std::uint64_t>& bits, std::size_t q, bool value) {
    if (value) {
      bits[q / 64] |= std::uint64_t{1} << (q % 64);
    }
  }

  ////////////////////////////////////////////////////////////
  /// @brief Reads one entry of an already sized row-major packed matrix.
  /// @param matrix Packed matrix words.
  /// @param stride Number of words per row.
  /// @param row Row index within the allocated matrix.
  /// @param column Column bit index within the allocated row.
  /// @return Whether the selected matrix entry is set.
  ////////////////////////////////////////////////////////////
  bool MatrixBit(
      const std::vector<std::uint64_t>& matrix, std::size_t stride, std::size_t row, std::size_t column) {
    return (matrix[row * stride + column / 64] >> (column % 64)) & 1U;
  }

  ////////////////////////////////////////////////////////////
  /// @brief Sets a sampled true matrix entry without clearing existing bits.
  /// @param matrix Preallocated, initially zeroed row-major packed storage.
  /// @param stride Number of words per row.
  /// @param row Row index within the allocated matrix.
  /// @param column Column bit index within the allocated row.
  /// @param value True sets the entry; false leaves it unchanged.
  ////////////////////////////////////////////////////////////
  void SetMatrixBit(
      std::vector<std::uint64_t>& matrix, std::size_t stride, std::size_t row, std::size_t column, bool value) {
    if (value) {
      matrix[row * stride + column / 64] |= std::uint64_t{1} << (column % 64);
    }
  }

  ////////////////////////////////////////////////////////////
  /// @class RandomBits
  /// @brief Supplies a deterministic bit stream from a native 64-bit seed.
  ///
  /// Consumes each mt19937_64 output least-significant-bit first, avoiding
  /// implementation-dependent uniform or Bernoulli distribution adapters.
  ////////////////////////////////////////////////////////////
  class RandomBits {
    public:
      ////////////////////////////////////////////////////////////
      /// @brief Initializes an independent bit stream.
      /// @param seed Seed passed directly to mt19937_64.
      ////////////////////////////////////////////////////////////
      explicit RandomBits(
          std::uint64_t seed) : generator(seed) {
      }

      ////////////////////////////////////////////////////////////
      /// @brief Consumes one bit, refilling the word buffer when exhausted.
      /// @return Next pseudorandom bit in least-significant-bit-first order.
      ////////////////////////////////////////////////////////////
      bool Next() {
        if (remaining == 0) {
          buffer = generator();
          remaining = 64;
        }
        const bool result = buffer & 1U;
        buffer >>= 1;
        --remaining;
        return result;
      }

    private:
      ////////////////////////////////////////////////////////////
      /// @brief Engine producing the successive 64-bit words.
      ////////////////////////////////////////////////////////////
      std::mt19937_64 generator;
      ////////////////////////////////////////////////////////////
      /// @brief Unconsumed bits of the current word, shifted toward bit zero.
      ////////////////////////////////////////////////////////////
      std::uint64_t buffer = 0;
      ////////////////////////////////////////////////////////////
      /// @brief Number of valid unconsumed bits in buffer, from zero through 64.
      ////////////////////////////////////////////////////////////
      unsigned int remaining = 0;
  };

  ////////////////////////////////////////////////////////////
  /// @brief Obtains a seed when the caller has not supplied one.
  /// @return Two random_device draws combined using 32 bits from each draw.
  ////////////////////////////////////////////////////////////
  std::uint64_t RandomSeed() {
    std::random_device source;
    const auto high = static_cast<std::uint64_t>(source()) & 0xFFFFFFFFULL;
    const auto low = static_cast<std::uint64_t>(source()) & 0xFFFFFFFFULL;
    return (high << 32) | low;
  }

  ////////////////////////////////////////////////////////////
  /// @brief Tests the canonical first-block restriction on a gamma off-diagonal bit.
  /// @param layers Valid-width Hadamard bits and destination-to-source permutation.
  /// @param i Lower-triangle row index.
  /// @param j Column index, strictly less than i.
  /// @return True when gamma1(i,j) may be sampled rather than forced to zero.
  ////////////////////////////////////////////////////////////
  bool AllowsGamma1(
      const BravyiMaslovLayers& layers, std::size_t i, std::size_t j) {
    const bool hi = Bit(layers.hadamards, i);
    const bool hj = Bit(layers.hadamards, j);
    return (hi && hj) || (hi && !hj && layers.permutation[i] < layers.permutation[j]) || (!hi && hj && layers.permutation[i] > layers.permutation[j]);
  }

  ////////////////////////////////////////////////////////////
  /// @brief Tests the canonical first-block restriction on a delta off-diagonal bit.
  /// @param layers Valid-width Hadamard bits and destination-to-source permutation.
  /// @param i Lower-triangle row index.
  /// @param j Column index, strictly less than i.
  /// @return True when delta1(i,j) may be sampled rather than forced to zero.
  ////////////////////////////////////////////////////////////
  bool AllowsDelta1(
      const BravyiMaslovLayers& layers, std::size_t i, std::size_t j) {
    const bool hi = Bit(layers.hadamards, i);
    const bool hj = Bit(layers.hadamards, j);
    return (!hi && hj) || (hi && hj && layers.permutation[i] > layers.permutation[j]) || (!hi && !hj && layers.permutation[i] < layers.permutation[j]);
  }

  ////////////////////////////////////////////////////////////
  /// @brief Validates the dimensions and unused padding of packed layer storage.
  /// @param bits Packed vector or matrix words.
  /// @param n Number of meaningful bits per row.
  /// @param rows One for a bit vector, or n for a matrix.
  /// @param stride WordsPerRow(n); rows*stride must already be representable.
  /// @throws std::invalid_argument If dimensions differ or a padding bit is nonzero.
  ////////////////////////////////////////////////////////////
  void ValidatePacked(
      const std::vector<std::uint64_t>& bits, std::size_t n, std::size_t rows, std::size_t stride) {
    if (bits.size() != rows * stride) {
      throw std::invalid_argument("Incorrect packed layer dimensions");
    }
    if (n % 64 != 0) {
      const auto mask = ~((std::uint64_t{1} << (n % 64)) - 1);
      for (std::size_t row = 0; row < rows; ++row) {
        if ((bits[(row + 1) * stride - 1] & mask) != 0) {
          throw std::invalid_argument("Packed layer padding bits must be zero");
        }
      }
    }
  }

  ////////////////////////////////////////////////////////////
  /// @brief Checks every storage, permutation, and canonical matrix constraint.
  /// @param layers Retained sampling choices to validate before gate construction.
  /// @throws std::invalid_argument If any BravyiMaslovLayers invariant is violated.
  /// @throws std::length_error If the declared matrix storage size is unrepresentable.
  ////////////////////////////////////////////////////////////
  void ValidateLayers(
      const BravyiMaslovLayers& layers) {
    const auto n = ValidateWidth(layers.numQubits);
    const auto stride = WordsPerRow(n);
    (void)MatrixWords(n, stride);
    for (const auto* bits : {&layers.hadamards, &layers.pauliX, &layers.pauliZ}) {
      ValidatePacked(*bits, n, 1, stride);
    }
    for (const auto* matrix : {&layers.gamma1, &layers.delta1, &layers.gamma2, &layers.delta2}) {
      ValidatePacked(*matrix, n, n, stride);
    }
    if (layers.permutation.size() != n) {
      throw std::invalid_argument("Incorrect permutation size");
    }
    std::vector<bool> seen(n, false);
    for (const auto destination : layers.permutation) {
      if (destination >= n || seen[destination]) {
        throw std::invalid_argument("Permutation must contain every qubit exactly once");
      }
      seen[destination] = true;
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (!MatrixBit(layers.delta1, stride, i, i) || !MatrixBit(layers.delta2, stride, i, i) || (!Bit(layers.hadamards, i) && MatrixBit(layers.gamma1, stride, i, i))) {
        throw std::invalid_argument("Invalid canonical matrix diagonal");
      }
      for (std::size_t j = 0; j < i; ++j) {
        if (MatrixBit(layers.gamma1, stride, i, j) != MatrixBit(layers.gamma1, stride, j, i) || MatrixBit(layers.gamma2, stride, i, j) != MatrixBit(layers.gamma2, stride, j, i) || MatrixBit(layers.delta1, stride, j, i) || MatrixBit(layers.delta2, stride, j, i) || (!AllowsGamma1(layers, i, j) && MatrixBit(layers.gamma1, stride, i, j)) || (!AllowsDelta1(layers, i, j) && MatrixBit(layers.delta1, stride, i, j))) {
          throw std::invalid_argument("Invalid canonical matrix constraints");
        }
      }
    }
  }

  ////////////////////////////////////////////////////////////
  /// @brief Checks primitive gate labels, arities, and register coordinates.
  /// @param numQubits Declared positive register width.
  /// @param operations Ordered gates; an empty sequence is valid.
  /// @throws std::invalid_argument For unsupported widths or gates, out-of-range
  ///         indices, incorrect arities, or a CX with equal control and target.
  ////////////////////////////////////////////////////////////
  void ValidateOperations(
      std::uint64_t numQubits,
      const std::vector<QuantumOperation>& operations) {
    (void)ValidateWidth(numQubits);
    for (const auto& [operation, qubits] : operations) {
      if (operation > OPERATION_CX || qubits.size() != (operation == OPERATION_CX ? 2U : 1U)) {
        throw std::invalid_argument("Expected H/S with one target or CX with two targets");
      }
      for (const auto qubit : qubits) {
        if (qubit >= numQubits) {
          throw std::invalid_argument("Operation qubit is outside the register");
        }
      }
      if (operation == OPERATION_CX && qubits[0] == qubits[1]) {
        throw std::invalid_argument("CX control and target must differ");
      }
    }
  }

  ////////////////////////////////////////////////////////////
  /// @brief Appends one single-qubit primitive without additional validation.
  /// @param operations Destination sequence in execution order.
  /// @param operation OPERATION_H or OPERATION_S.
  /// @param qubit Validated target index.
  ////////////////////////////////////////////////////////////
  void AppendSingle(
      std::vector<QuantumOperation>& operations,
      std::uint32_t operation,
      std::uint32_t qubit) {
    operations.emplace_back(operation, std::vector<std::uint32_t>{qubit});
  }

  ////////////////////////////////////////////////////////////
  /// @brief Appends one controlled-X primitive without additional validation.
  /// @param operations Destination sequence in execution order.
  /// @param control Validated control index.
  /// @param target Validated target index, distinct from control.
  ////////////////////////////////////////////////////////////
  void AppendCX(
      std::vector<QuantumOperation>& operations, std::uint32_t control, std::uint32_t target) {
    operations.emplace_back(OPERATION_CX, std::vector<std::uint32_t>{control, target});
  }

  ////////////////////////////////////////////////////////////
  /// @brief Expands a retained Hadamard-free Borel block into primitive gates.
  /// @param operations Destination sequence; existing gates remain before this block.
  /// @param n Validated register width.
  /// @param gamma Validated symmetric packed phase matrix: CZ off diagonal, S on diagonal.
  /// @param delta Validated unit-lower-triangular packed matrix selecting CX gates.
  /// @note Emits increasing-control CNOTs, then H-CX-H expansions of CZ, then S.
  ////////////////////////////////////////////////////////////
  void AppendBorel(
      std::vector<QuantumOperation>& operations, std::size_t n, const std::vector<std::uint64_t>& gamma, const std::vector<std::uint64_t>& delta) {
    const auto stride = WordsPerRow(n);
    // Retain increasing-control CNOT order, followed by CZs and then S gates.
    for (std::uint32_t i = 0; i < n; ++i) {
      for (std::uint32_t j = i + 1; j < n; ++j) {
        if (MatrixBit(delta, stride, j, i)) {
          AppendCX(operations, i, j);
        }
      }
    }
    for (std::uint32_t i = 0; i < n; ++i) {
      for (std::uint32_t j = i + 1; j < n; ++j) {
        if (MatrixBit(gamma, stride, i, j)) {
          AppendSingle(operations, OPERATION_H, j);
          AppendCX(operations, i, j);
          AppendSingle(operations, OPERATION_H, j);
        }
      }
    }
    for (std::uint32_t i = 0; i < n; ++i) {
      if (MatrixBit(gamma, stride, i, i)) {
        AppendSingle(operations, OPERATION_S, i);
      }
    }
  }

}  // namespace

BravyiMaslovLayers SampleBravyiMaslovLayers(
    std::uint64_t numQubits,
    std::optional<std::uint64_t> seed) {
  const auto n = ValidateWidth(numQubits);
  const auto stride = WordsPerRow(n);
  const auto matrixWords = MatrixWords(n, stride);
  RandomBits random(seed ? *seed : RandomSeed());
  BravyiMaslovLayers layers;
  layers.numQubits = numQubits;
  layers.hadamards.resize(stride);
  layers.pauliX.resize(stride);
  layers.pauliZ.resize(stride);
  layers.permutation.resize(n);
  for (auto* matrix : {&layers.gamma1, &layers.delta1, &layers.gamma2, &layers.delta2}) {
    matrix->resize(matrixWords);
  }
  std::vector<std::uint32_t> available(n);
  std::iota(available.begin(), available.end(), 0U);
  for (std::size_t i = 0; i < n; ++i) {
    const auto m = available.size();
    std::uint64_t zeros;
    // A run of k zeros then a one has probability 2^(-k-1). Reject an
    // all-zero 2m-bit prefix: exponent e=2m-1-k then has probability
    // 2^e/(4^m-1), the quantum-Mallows exponent weights, without floats.
    do {
      zeros = 0;
      while (zeros < 2ULL * m && !random.Next()) {
        ++zeros;
      }
    } while (zeros == 2ULL * m);
    const auto exponent = 2ULL * m - 1 - zeros;
    const bool hadamard = exponent >= m;
    const auto k = hadamard ? 2ULL * m - exponent : exponent + 1;
    // Appendix C uses the kth smallest available index (k is one-based).
    // Reversing this rank biases the resulting Clifford distribution.
    const auto position = static_cast<std::size_t>(k - 1);
    SetBit(layers.hadamards, i, hadamard);
    layers.permutation[i] = available[position];
    available.erase(available.begin() + static_cast<std::ptrdiff_t>(position));
  }
  for (std::size_t i = 0; i < n; ++i) {
    SetBit(layers.pauliX, i, random.Next());
  }
  for (std::size_t i = 0; i < n; ++i) {
    SetBit(layers.pauliZ, i, random.Next());
    SetMatrixBit(layers.delta1, stride, i, i, true);
    SetMatrixBit(layers.delta2, stride, i, i, true);
  }
  for (std::size_t i = 0; i < n; ++i) {
    SetMatrixBit(layers.gamma2, stride, i, i, random.Next());
    if (Bit(layers.hadamards, i)) {
      SetMatrixBit(layers.gamma1, stride, i, i, random.Next());
    }
  }
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = j + 1; i < n; ++i) {
      const bool gamma2 = random.Next();
      SetMatrixBit(layers.gamma2, stride, i, j, gamma2);
      SetMatrixBit(layers.gamma2, stride, j, i, gamma2);
      SetMatrixBit(layers.delta2, stride, i, j, random.Next());
      if (AllowsGamma1(layers, i, j)) {
        const bool gamma1 = random.Next();
        SetMatrixBit(layers.gamma1, stride, i, j, gamma1);
        SetMatrixBit(layers.gamma1, stride, j, i, gamma1);
      }
      if (AllowsDelta1(layers, i, j)) {
        SetMatrixBit(layers.delta1, stride, i, j, random.Next());
      }
    }
  }
  return layers;
}

std::vector<QuantumOperation> ConstructCliffordCircuit(
    const BravyiMaslovLayers& layers) {
  ValidateLayers(layers);
  const auto n = static_cast<std::size_t>(layers.numQubits);
  std::vector<QuantumOperation> operations;
  // Two Borel blocks cost at most 4*n*(n-1) gates, plus O(n) local/permutation gates.
  if (n <= (std::numeric_limits<std::size_t>::max() - 10) / 4 && n <= operations.max_size() / (4 * n + 10)) {
    operations.reserve(2 * n * n + 10 * n);
  }
  AppendBorel(operations, n, layers.gamma2, layers.delta2);
  for (std::uint32_t q = 0; q < n; ++q) {
    if (Bit(layers.pauliZ, q)) {
      AppendSingle(operations, OPERATION_S, q);
      AppendSingle(operations, OPERATION_S, q);
    }
    if (Bit(layers.pauliX, q)) {
      AppendSingle(operations, OPERATION_H, q);
      AppendSingle(operations, OPERATION_S, q);
      AppendSingle(operations, OPERATION_S, q);
      AppendSingle(operations, OPERATION_H, q);
    }
  }
  std::vector<std::uint32_t> current(n), positions(n);
  // Output wire i receives input permutation[i], as in Appendix D.
  const auto& target = layers.permutation;
  std::iota(current.begin(), current.end(), 0U);
  std::iota(positions.begin(), positions.end(), 0U);
  for (std::uint32_t pos = 0; pos < n; ++pos) {
    if (current[pos] == target[pos]) {
      continue;
    }
    const auto other = positions[target[pos]];
    AppendCX(operations, pos, other);
    AppendCX(operations, other, pos);
    AppendCX(operations, pos, other);
    std::swap(current[pos], current[other]);
    positions[current[pos]] = pos;
    positions[current[other]] = other;
  }
  for (std::uint32_t q = 0; q < n; ++q) {
    if (Bit(layers.hadamards, q)) {
      AppendSingle(operations, OPERATION_H, q);
    }
  }
  AppendBorel(operations, n, layers.gamma1, layers.delta1);
  return operations;
}

void OptimizeCliffordCircuit(
    std::uint64_t numQubits,
    std::vector<QuantumOperation>& operations,
    unsigned int optimizationLevel) {
  if (optimizationLevel > 1) {
    throw std::invalid_argument("Only optimization levels 0 and 1 are supported");
  }
  ValidateOperations(numQubits, operations);
  if (optimizationLevel == 0 || operations.empty()) {
    return;
  }
  std::vector<std::size_t> last(static_cast<std::size_t>(numQubits), NO_OPERATION);
  std::vector<std::array<std::size_t, 2>> previous(operations.size());
  std::vector<bool> alive(operations.size(), true);
  for (std::size_t index = 0; index < operations.size(); ++index) {
    const auto& [operation, qubits] = operations[index];
    const auto predecessor = last[qubits[0]];
    const bool cancels = operation != OPERATION_S && predecessor != NO_OPERATION && operations[predecessor] == operations[index] && (qubits.size() == 1 || last[qubits[1]] == predecessor);
    if (cancels) {
      alive[index] = false;
      alive[predecessor] = false;
      for (std::size_t slot = 0; slot < qubits.size(); ++slot) {
        last[qubits[slot]] = previous[predecessor][slot];
      }
    } else {
      for (std::size_t slot = 0; slot < qubits.size(); ++slot) {
        previous[index][slot] = last[qubits[slot]];
        last[qubits[slot]] = index;
      }
    }
  }
  std::size_t output = 0;
  for (std::size_t index = 0; index < operations.size(); ++index) {
    if (alive[index]) {
      if (index != output) {
        operations[output] = std::move(operations[index]);
      }
      ++output;
    }
  }
  operations.resize(output);
}

CircuitLayout AssignExecutionCycles(
    std::uint64_t numQubits,
    const std::vector<QuantumOperation>& operations) {
  ValidateOperations(numQubits, operations);
  std::vector<std::size_t> nextAvailable(static_cast<std::size_t>(numQubits), 0);
  std::vector<std::size_t> cycles;
  cycles.reserve(operations.size());
  std::vector<std::array<std::size_t, 3>> counts;
  for (const auto& [operation, qubits] : operations) {
    auto cycle = nextAvailable[qubits[0]];
    if (qubits.size() == 2) {
      cycle = std::max(cycle, nextAvailable[qubits[1]]);
    }
    if (cycle >= counts.size()) {
      counts.resize(cycle + 1, {0, 0, 0});
    }
    counts[cycle][operation] += qubits.size();
    cycles.push_back(cycle);
    for (const auto qubit : qubits) {
      nextAvailable[qubit] = cycle + 1;
    }
  }
  ////////////////////////////////////////////////////////////
  /// @brief Circuit-layout labels indexed by the packed operation code.
  ////////////////////////////////////////////////////////////
  static const std::array<std::string, 3> labels = {"H", "S", "CX"};
  CircuitLayout layout(counts.size());
  for (std::size_t cycle = 0; cycle < counts.size(); ++cycle) {
    layout[cycle].reserve(3);
    for (std::size_t operation = 0; operation < labels.size(); ++operation) {
      if (counts[cycle][operation] != 0) {
        layout[cycle][labels[operation]].reserve(counts[cycle][operation]);
      }
    }
  }
  for (std::size_t index = 0; index < operations.size(); ++index) {
    const auto& [operation, qubits] = operations[index];
    auto& coordinates = layout[cycles[index]].at(labels[operation]);
    for (const auto qubit : qubits) {
      coordinates.push_back(EncodeFlatQubitIndex(qubit));
    }
  }
  return layout;
}

CircuitLayout GenerateCliffordUnitaryCircuit(
    std::uint64_t numQubits,
    unsigned int optimizationLevel,
    std::optional<std::uint64_t> seed) {
  (void)ValidateWidth(numQubits);
  if (optimizationLevel > 1) {
    throw std::invalid_argument("Only optimization levels 0 and 1 are supported");
  }
  auto layers = SampleBravyiMaslovLayers(numQubits, seed);
  auto operations = ConstructCliffordCircuit(layers);
  OptimizeCliffordCircuit(numQubits, operations, optimizationLevel);
  return AssignExecutionCycles(numQubits, operations);
}
