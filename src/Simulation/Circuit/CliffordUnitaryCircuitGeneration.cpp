////////////////////////////////////////////////////////////
/// @file CliffordUnitaryCircuitGeneration.cpp
/// @brief Native Clifford sampling, H/S/CX construction, optimization, and scheduling.
///
/// Builds random Clifford transformations using binary symplectic data, decomposes
/// them into H/S/CX operations, and removes redundant gates before scheduling
/// disjoint operations into circuit cycles.
///
/// Author: Mark Myers II with the aid of Codex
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

////////////////////////////////////////////////////////////
/// @brief Sentinel for a wire with no surviving predecessor in the cancellation pass.
////////////////////////////////////////////////////////////
constexpr std::size_t NO_OPERATION = std::numeric_limits<std::size_t>::max();

std::size_t CliffordUnitaryCircuitGenerationValidateWidth(std::uint64_t numQubits) {
  if (numQubits == 0 || numQubits > std::numeric_limits<std::uint32_t>::max() ||
      numQubits > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument("numQubits must be in [1, UINT32_MAX] and fit size_t");
  }
  return static_cast<std::size_t>(numQubits);
}

std::size_t CliffordUnitaryCircuitGenerationWordsPerRow(std::size_t n) {
  return n / 64 + (n % 64 != 0);
}

std::size_t CliffordUnitaryCircuitGenerationMatrixWords(std::size_t n, std::size_t stride) {
  if (n > std::vector<std::uint64_t>().max_size() / stride) {
    throw std::length_error("Packed Clifford matrices exceed addressable storage");
  }
  return n * stride;
}

bool CliffordUnitaryCircuitGenerationBit(const std::vector<std::uint64_t>& bits, std::size_t q) {
  return (bits[q / 64] >> (q % 64)) & 1U;
}

void CliffordUnitaryCircuitGenerationSetBit(std::vector<std::uint64_t>& bits, std::size_t q, bool value) {
  if (value) {
    bits[q / 64] |= std::uint64_t{1} << (q % 64);
  }
}

bool CliffordUnitaryCircuitGenerationMatrixBit(
    const std::vector<std::uint64_t>& matrix,
    std::size_t stride,
    std::size_t row,
    std::size_t column) {
  return (matrix[row * stride + column / 64] >> (column % 64)) & 1U;
}

void CliffordUnitaryCircuitGenerationSetMatrixBit(
    std::vector<std::uint64_t>& matrix,
    std::size_t stride,
    std::size_t row,
    std::size_t column,
    bool value) {
  if (value) {
    matrix[row * stride + column / 64] |= std::uint64_t{1} << (column % 64);
  }
}

////////////////////////////////////////////////////////////
/// @class CliffordUnitaryCircuitGenerationRandomBits
/// @brief Supplies a deterministic bit stream from a native 64-bit seed.
///
/// Consumes each mt19937_64 output least-significant-bit first, avoiding
/// implementation-dependent uniform or Bernoulli distribution adapters.
////////////////////////////////////////////////////////////
class CliffordUnitaryCircuitGenerationRandomBits {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes an independent bit stream.
    ///
    /// @param seed Seed passed directly to mt19937_64.
    ////////////////////////////////////////////////////////////
    explicit CliffordUnitaryCircuitGenerationRandomBits(std::uint64_t seed) : generator(seed) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Consumes one bit, refilling the word buffer when exhausted.
    ///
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

std::uint64_t CliffordUnitaryCircuitGenerationRandomSeed() {
  std::random_device source;
  const auto high = static_cast<std::uint64_t>(source()) & 0xFFFFFFFFULL;
  const auto low = static_cast<std::uint64_t>(source()) & 0xFFFFFFFFULL;
  return (high << 32) | low;
}

bool CliffordUnitaryCircuitGenerationAllowsGamma1(const BravyiMaslovLayers& layers, std::size_t i, std::size_t j) {
  const bool hi = CliffordUnitaryCircuitGenerationBit(layers.hadamards, i);
  const bool hj = CliffordUnitaryCircuitGenerationBit(layers.hadamards, j);
  return (hi && hj) || (hi && !hj && layers.permutation[i] < layers.permutation[j]) ||
      (!hi && hj && layers.permutation[i] > layers.permutation[j]);
}

bool CliffordUnitaryCircuitGenerationAllowsDelta1(const BravyiMaslovLayers& layers, std::size_t i, std::size_t j) {
  const bool hi = CliffordUnitaryCircuitGenerationBit(layers.hadamards, i);
  const bool hj = CliffordUnitaryCircuitGenerationBit(layers.hadamards, j);
  return (!hi && hj) || (hi && hj && layers.permutation[i] > layers.permutation[j]) ||
      (!hi && !hj && layers.permutation[i] < layers.permutation[j]);
}

void CliffordUnitaryCircuitGenerationValidatePacked(
    const std::vector<std::uint64_t>& bits,
    std::size_t n,
    std::size_t rows,
    std::size_t stride) {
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

void CliffordUnitaryCircuitGenerationValidateLayers(const BravyiMaslovLayers& layers) {
  const auto n = CliffordUnitaryCircuitGenerationValidateWidth(layers.numQubits);
  const auto stride = CliffordUnitaryCircuitGenerationWordsPerRow(n);
  (void)CliffordUnitaryCircuitGenerationMatrixWords(n, stride);
  for (const auto* bits : {&layers.hadamards, &layers.pauliX, &layers.pauliZ}) {
    CliffordUnitaryCircuitGenerationValidatePacked(*bits, n, 1, stride);
  }
  for (const auto* matrix : {&layers.gamma1, &layers.delta1, &layers.gamma2, &layers.delta2}) {
    CliffordUnitaryCircuitGenerationValidatePacked(*matrix, n, n, stride);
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
    if (!CliffordUnitaryCircuitGenerationMatrixBit(layers.delta1, stride, i, i) ||
        !CliffordUnitaryCircuitGenerationMatrixBit(layers.delta2, stride, i, i) ||
        (!CliffordUnitaryCircuitGenerationBit(layers.hadamards, i) &&
         CliffordUnitaryCircuitGenerationMatrixBit(layers.gamma1, stride, i, i))) {
      throw std::invalid_argument("Invalid canonical matrix diagonal");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (CliffordUnitaryCircuitGenerationMatrixBit(layers.gamma1, stride, i, j) !=
              CliffordUnitaryCircuitGenerationMatrixBit(layers.gamma1, stride, j, i) ||
          CliffordUnitaryCircuitGenerationMatrixBit(layers.gamma2, stride, i, j) !=
              CliffordUnitaryCircuitGenerationMatrixBit(layers.gamma2, stride, j, i) ||
          CliffordUnitaryCircuitGenerationMatrixBit(layers.delta1, stride, j, i) ||
          CliffordUnitaryCircuitGenerationMatrixBit(layers.delta2, stride, j, i) ||
          (!CliffordUnitaryCircuitGenerationAllowsGamma1(layers, i, j) &&
           CliffordUnitaryCircuitGenerationMatrixBit(layers.gamma1, stride, i, j)) ||
          (!CliffordUnitaryCircuitGenerationAllowsDelta1(layers, i, j) &&
           CliffordUnitaryCircuitGenerationMatrixBit(layers.delta1, stride, i, j))) {
        throw std::invalid_argument("Invalid canonical matrix constraints");
      }
    }
  }
}

void CliffordUnitaryCircuitGenerationValidateOperations(
    std::uint64_t numQubits,
    const std::vector<QuantumOperation>& operations) {
  (void)CliffordUnitaryCircuitGenerationValidateWidth(numQubits);
  for (const auto& [operation, qubits] : operations) {
    if (operation > OPERATION_CX || qubits.size() != ((operation == OPERATION_CX) ? 2U : 1U)) {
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

void CliffordUnitaryCircuitGenerationAppendSingle(
    std::vector<QuantumOperation>& operations,
    std::uint32_t operation,
    std::uint32_t qubit) {
  operations.emplace_back(operation, std::vector<std::uint32_t>{qubit});
}

void CliffordUnitaryCircuitGenerationAppendCX(
    std::vector<QuantumOperation>& operations,
    std::uint32_t control,
    std::uint32_t target) {
  operations.emplace_back(OPERATION_CX, std::vector<std::uint32_t>{control, target});
}

void CliffordUnitaryCircuitGenerationAppendBorel(
    std::vector<QuantumOperation>& operations,
    std::size_t n,
    const std::vector<std::uint64_t>& gamma,
    const std::vector<std::uint64_t>& delta) {
  const auto stride = CliffordUnitaryCircuitGenerationWordsPerRow(n);
  // Retain increasing-control CNOT order, followed by CZs and then S gates.
  for (std::uint32_t i = 0; i < n; ++i) {
    for (std::uint32_t j = i + 1; j < n; ++j) {
      if (CliffordUnitaryCircuitGenerationMatrixBit(delta, stride, j, i)) {
        CliffordUnitaryCircuitGenerationAppendCX(operations, i, j);
      }
    }
  }
  for (std::uint32_t i = 0; i < n; ++i) {
    for (std::uint32_t j = i + 1; j < n; ++j) {
      if (CliffordUnitaryCircuitGenerationMatrixBit(gamma, stride, i, j)) {
        CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_H, j);
        CliffordUnitaryCircuitGenerationAppendCX(operations, i, j);
        CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_H, j);
      }
    }
  }
  for (std::uint32_t i = 0; i < n; ++i) {
    if (CliffordUnitaryCircuitGenerationMatrixBit(gamma, stride, i, i)) {
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_S, i);
    }
  }
}

BravyiMaslovLayers SampleBravyiMaslovLayers(std::uint64_t numQubits, std::optional<std::uint64_t> seed) {
  const auto n = CliffordUnitaryCircuitGenerationValidateWidth(numQubits);
  const auto stride = CliffordUnitaryCircuitGenerationWordsPerRow(n);
  const auto matrixWords = CliffordUnitaryCircuitGenerationMatrixWords(n, stride);
  CliffordUnitaryCircuitGenerationRandomBits random(seed ? *seed : CliffordUnitaryCircuitGenerationRandomSeed());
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
    const bool hadamard = (exponent >= m);
    const auto k = (hadamard ? 2ULL * m - exponent : exponent + 1);
    // Appendix C uses the kth smallest available index (k is one-based).
    // Reversing this rank biases the resulting Clifford distribution.
    const auto position = static_cast<std::size_t>(k - 1);
    CliffordUnitaryCircuitGenerationSetBit(layers.hadamards, i, hadamard);
    layers.permutation[i] = available[position];
    available.erase(available.begin() + static_cast<std::ptrdiff_t>(position));
  }
  for (std::size_t i = 0; i < n; ++i) {
    CliffordUnitaryCircuitGenerationSetBit(layers.pauliX, i, random.Next());
  }
  for (std::size_t i = 0; i < n; ++i) {
    CliffordUnitaryCircuitGenerationSetBit(layers.pauliZ, i, random.Next());
    CliffordUnitaryCircuitGenerationSetMatrixBit(layers.delta1, stride, i, i, true);
    CliffordUnitaryCircuitGenerationSetMatrixBit(layers.delta2, stride, i, i, true);
  }
  for (std::size_t i = 0; i < n; ++i) {
    CliffordUnitaryCircuitGenerationSetMatrixBit(layers.gamma2, stride, i, i, random.Next());
    if (CliffordUnitaryCircuitGenerationBit(layers.hadamards, i)) {
      CliffordUnitaryCircuitGenerationSetMatrixBit(layers.gamma1, stride, i, i, random.Next());
    }
  }
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = j + 1; i < n; ++i) {
      const bool gamma2 = random.Next();
      CliffordUnitaryCircuitGenerationSetMatrixBit(layers.gamma2, stride, i, j, gamma2);
      CliffordUnitaryCircuitGenerationSetMatrixBit(layers.gamma2, stride, j, i, gamma2);
      CliffordUnitaryCircuitGenerationSetMatrixBit(layers.delta2, stride, i, j, random.Next());
      if (CliffordUnitaryCircuitGenerationAllowsGamma1(layers, i, j)) {
        const bool gamma1 = random.Next();
        CliffordUnitaryCircuitGenerationSetMatrixBit(layers.gamma1, stride, i, j, gamma1);
        CliffordUnitaryCircuitGenerationSetMatrixBit(layers.gamma1, stride, j, i, gamma1);
      }
      if (CliffordUnitaryCircuitGenerationAllowsDelta1(layers, i, j)) {
        CliffordUnitaryCircuitGenerationSetMatrixBit(layers.delta1, stride, i, j, random.Next());
      }
    }
  }
  return layers;
}

std::vector<QuantumOperation> ConstructCliffordCircuit(const BravyiMaslovLayers& layers) {
  CliffordUnitaryCircuitGenerationValidateLayers(layers);
  const auto n = static_cast<std::size_t>(layers.numQubits);
  std::vector<QuantumOperation> operations;
  // Two Borel blocks cost at most 4*n*(n-1) gates, plus O(n) local/permutation gates.
  if (n <= (std::numeric_limits<std::size_t>::max() - 10) / 4 && n <= operations.max_size() / (4 * n + 10)) {
    operations.reserve(2 * n * n + 10 * n);
  }
  CliffordUnitaryCircuitGenerationAppendBorel(operations, n, layers.gamma2, layers.delta2);
  for (std::uint32_t q = 0; q < n; ++q) {
    if (CliffordUnitaryCircuitGenerationBit(layers.pauliZ, q)) {
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_S, q);
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_S, q);
    }
    if (CliffordUnitaryCircuitGenerationBit(layers.pauliX, q)) {
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_H, q);
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_S, q);
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_S, q);
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_H, q);
    }
  }
  std::vector<std::uint32_t> current(n);
  std::vector<std::uint32_t> positions(n);
  // Output wire i receives input permutation[i], as in Appendix D.
  const auto& target = layers.permutation;
  std::iota(current.begin(), current.end(), 0U);
  std::iota(positions.begin(), positions.end(), 0U);
  for (std::uint32_t pos = 0; pos < n; ++pos) {
    if (current[pos] == target[pos]) {
      continue;
    }
    const auto other = positions[target[pos]];
    CliffordUnitaryCircuitGenerationAppendCX(operations, pos, other);
    CliffordUnitaryCircuitGenerationAppendCX(operations, other, pos);
    CliffordUnitaryCircuitGenerationAppendCX(operations, pos, other);
    std::swap(current[pos], current[other]);
    positions[current[pos]] = pos;
    positions[current[other]] = other;
  }
  for (std::uint32_t q = 0; q < n; ++q) {
    if (CliffordUnitaryCircuitGenerationBit(layers.hadamards, q)) {
      CliffordUnitaryCircuitGenerationAppendSingle(operations, OPERATION_H, q);
    }
  }
  CliffordUnitaryCircuitGenerationAppendBorel(operations, n, layers.gamma1, layers.delta1);
  return operations;
}

void OptimizeCliffordCircuit(
    std::uint64_t numQubits,
    std::vector<QuantumOperation>& operations,
    unsigned int optimizationLevel) {
  if (optimizationLevel > 1) {
    throw std::invalid_argument("Only optimization levels 0 and 1 are supported");
  }
  CliffordUnitaryCircuitGenerationValidateOperations(numQubits, operations);
  if (optimizationLevel == 0 || operations.empty()) {
    return;
  }
  std::vector<std::size_t> last(static_cast<std::size_t>(numQubits), NO_OPERATION);
  std::vector<std::array<std::size_t, 2>> previous(operations.size());
  std::vector<bool> alive(operations.size(), true);
  for (std::size_t index = 0; index < operations.size(); ++index) {
    const auto& [operation, qubits] = operations[index];
    const auto predecessor = last[qubits[0]];
    const bool cancels =
        (operation != OPERATION_S && predecessor != NO_OPERATION && operations[predecessor] == operations[index] &&
         (qubits.size() == 1 || last[qubits[1]] == predecessor));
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

CircuitLayout AssignExecutionCycles(std::uint64_t numQubits, const std::vector<QuantumOperation>& operations) {
  CliffordUnitaryCircuitGenerationValidateOperations(numQubits, operations);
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
  (void)CliffordUnitaryCircuitGenerationValidateWidth(numQubits);
  if (optimizationLevel > 1) {
    throw std::invalid_argument("Only optimization levels 0 and 1 are supported");
  }
  auto layers = SampleBravyiMaslovLayers(numQubits, seed);
  auto operations = ConstructCliffordCircuit(layers);
  OptimizeCliffordCircuit(numQubits, operations, optimizationLevel);
  return AssignExecutionCycles(numQubits, operations);
}
