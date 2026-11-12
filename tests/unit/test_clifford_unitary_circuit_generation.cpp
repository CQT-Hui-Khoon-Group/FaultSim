////////////////////////////////////////////////////////////
/// @file test_clifford_unitary_circuit_generation.cpp
/// @brief Native Clifford construction, uniformity, unitary, and integration tests.
///
/// Validates the generated symplectic transformations and their H/S/CX circuits.
/// Tests cover sampling, unitary equivalence, simplification and integration with
/// circuit storage and simulation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/CliffordUnitaryCircuitGeneration.hpp>
#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <test_paths.hpp>
#include <type_traits>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Reports a nonfatal GoogleTest failure when a condition is false.
///
/// @param condition Condition required to hold.
/// @param message Failure diagnostic text.
////////////////////////////////////////////////////////////
static void TestCliffordUnitaryCircuitGenerationCheck(bool condition, const char* message) {
  EXPECT_TRUE(condition) << message;
}

////////////////////////////////////////////////////////////
/// @brief Requires a callable to throw std::invalid_argument.
///
/// @tparam Function Callable type taking no arguments.
/// @param function Callable expected to reject its input.
////////////////////////////////////////////////////////////
template <typename Function>
static void Rejects(Function function) {
  EXPECT_THROW(function(), std::invalid_argument);
}

// Independent signed Pauli propagation, deliberately not shared with the library.
// Only used at small n; no dense quantum state or matrix is needed.

////////////////////////////////////////////////////////////
/// @brief Packed X support, Z support, and negative-sign bit for one Pauli image, in that order.
////////////////////////////////////////////////////////////
using TestCliffordUnitaryCircuitGenerationPauliImage = std::array<std::uint64_t, 3>;

////////////////////////////////////////////////////////////
/// @brief Propagates all X/Z generators through an H/S/CX operation list.
///
/// @param n Number of qubits, at most 64 for this packed test helper.
/// @param operations Valid ordered H/S/CX operations on the register.
/// @return X images followed by Z images, each stored as X bits, Z bits, and a sign bit.
////////////////////////////////////////////////////////////
static std::vector<TestCliffordUnitaryCircuitGenerationPauliImage> TestCliffordUnitaryCircuitGenerationSignedImages(
    std::size_t n,
    const std::vector<QuantumOperation>& operations) {
  std::vector<TestCliffordUnitaryCircuitGenerationPauliImage> images(2 * n, {0, 0, 0});
  for (std::size_t q = 0; q < n; ++q) {
    images[q][0] = std::uint64_t{1} << q;
    images[n + q][1] = std::uint64_t{1} << q;
  }
  for (const auto& [operation, targets] : operations) {
    const auto a = targets[0];
    for (auto& [x, z, sign] : images) {
      const auto xa = (x >> a) & 1U;
      const auto za = (z >> a) & 1U;
      if (operation == OPERATION_H) {
        sign ^= xa & za;
        x ^= (xa ^ za) << a;
        z ^= (xa ^ za) << a;
      } else if (operation == OPERATION_S) {
        sign ^= xa & za;
        z ^= xa << a;
      } else {
        const auto b = targets[1];
        const auto xb = (x >> b) & 1U;
        const auto zb = (z >> b) & 1U;
        sign ^= xa & zb & (xb ^ za ^ 1U);
        x ^= xa << b;
        z ^= zb << a;
      }
    }
  }
  return images;
}

////////////////////////////////////////////////////////////
/// @brief Constructs packed Bravyi–Maslov layers representing the identity.
///
/// @param n Number of qubits.
/// @return Identity permutation and delta matrices with all other fields zero.
////////////////////////////////////////////////////////////
static BravyiMaslovLayers TestCliffordUnitaryCircuitGenerationIdentityLayers(std::uint32_t n) {
  auto result = SampleBravyiMaslovLayers(n, 0);
  for (auto* data :
       {&result.hadamards,
        &result.gamma1,
        &result.delta1,
        &result.gamma2,
        &result.delta2,
        &result.pauliX,
        &result.pauliZ}) {
    std::fill(data->begin(), data->end(), 0);
  }
  const auto stride = (n + 63U) / 64U;
  for (std::uint32_t q = 0; q < n; ++q) {
    result.permutation[q] = q;
    result.delta1[q * stride + q / 64] |= std::uint64_t{1} << (q % 64);
    result.delta2[q * stride + q / 64] |= std::uint64_t{1} << (q % 64);
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Checks identity layers, permutation orientation, and Pauli sign expansion.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, Construction) {
  auto layers = TestCliffordUnitaryCircuitGenerationIdentityLayers(3);
  TestCliffordUnitaryCircuitGenerationCheck(
      ConstructCliffordCircuit(layers).empty(), "Identity layers should emit no operations");
  layers.permutation = {1, 2, 0};
  const std::vector<QuantumOperation> permutation = {
      {OPERATION_CX, {0, 1}},
      {OPERATION_CX, {1, 0}},
      {OPERATION_CX, {0, 1}},
      {OPERATION_CX, {1, 2}},
      {OPERATION_CX, {2, 1}},
      {OPERATION_CX, {1, 2}}};
  TestCliffordUnitaryCircuitGenerationCheck(
      ConstructCliffordCircuit(layers) == permutation, "Three-cycle permutation orientation/order");
  const auto images = TestCliffordUnitaryCircuitGenerationSignedImages(3, permutation);
  for (std::size_t q = 0; q < 3; ++q) {
    TestCliffordUnitaryCircuitGenerationCheck(
        images[layers.permutation[q]][0] == (std::uint64_t{1} << q), "Permutation X image");
    TestCliffordUnitaryCircuitGenerationCheck(
        images[layers.permutation[q] + 3][1] == (std::uint64_t{1} << q), "Permutation Z image");
  }
  for (unsigned int bits = 0; bits < 4; ++bits) {
    auto local = TestCliffordUnitaryCircuitGenerationIdentityLayers(1);
    local.pauliX[0] = bits & 1U;
    local.pauliZ[0] = (bits >> 1) & 1U;
    const auto operations = ConstructCliffordCircuit(local);
    const auto signs = TestCliffordUnitaryCircuitGenerationSignedImages(1, operations);
    TestCliffordUnitaryCircuitGenerationCheck(
        signs[0] == TestCliffordUnitaryCircuitGenerationPauliImage{1, 0, (bits >> 1) & 1U}, "Pauli expansion X sign");
    TestCliffordUnitaryCircuitGenerationCheck(
        signs[1] == TestCliffordUnitaryCircuitGenerationPauliImage{0, 1, bits & 1U}, "Pauli expansion Z sign");
    TestCliffordUnitaryCircuitGenerationCheck(
        operations.size() == 4U * (bits & 1U) + 2U * ((bits >> 1) & 1U), "Pauli gate count");
  }
  auto cz = TestCliffordUnitaryCircuitGenerationIdentityLayers(2);
  cz.gamma2 = {2, 1};
  TestCliffordUnitaryCircuitGenerationCheck(
      ConstructCliffordCircuit(cz) ==
          std::vector<QuantumOperation>{{OPERATION_H, {1}}, {OPERATION_CX, {0, 1}}, {OPERATION_H, {1}}},
      "CZ decomposition");
}

////////////////////////////////////////////////////////////
/// @brief Checks cancellation examples, dependency blocking, and execution-cycle assignment.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, OptimizerAndSchedule) {
  std::vector<QuantumOperation> operations = {{OPERATION_H, {0}}, {OPERATION_S, {1}}, {OPERATION_H, {0}}};
  auto original = operations;
  OptimizeCliffordCircuit(3, operations, 0);
  TestCliffordUnitaryCircuitGenerationCheck(operations == original, "Level 0 must preserve input exactly");
  OptimizeCliffordCircuit(3, operations, 1);
  TestCliffordUnitaryCircuitGenerationCheck(
      operations == std::vector<QuantumOperation>{{OPERATION_S, {1}}}, "Disjoint cancellation");
  operations = {{OPERATION_CX, {0, 1}}, {OPERATION_H, {0}}, {OPERATION_H, {0}}, {OPERATION_CX, {0, 1}}};
  OptimizeCliffordCircuit(2, operations);
  TestCliffordUnitaryCircuitGenerationCheck(operations.empty(), "Cancellation cascade");
  operations = {{OPERATION_CX, {0, 1}}, {OPERATION_CX, {1, 0}}};
  original = operations;
  OptimizeCliffordCircuit(2, operations);
  TestCliffordUnitaryCircuitGenerationCheck(operations == original, "Reversed CX must not cancel");
  operations = {{OPERATION_H, {0}}, {OPERATION_S, {0}}, {OPERATION_H, {0}}};
  original = operations;
  OptimizeCliffordCircuit(1, operations);
  TestCliffordUnitaryCircuitGenerationCheck(operations == original, "Shared-wire blocker");
  operations.assign(4, {OPERATION_S, {0}});
  OptimizeCliffordCircuit(1, operations);
  TestCliffordUnitaryCircuitGenerationCheck(
      operations.size() == 4, "SSSS must remain unchanged despite ideal identity");
  const auto layout = AssignExecutionCycles(3, {{OPERATION_H, {0}}, {OPERATION_S, {1}}, {OPERATION_CX, {0, 1}}});
  TestCliffordUnitaryCircuitGenerationCheck(layout.size() == 2, "ASAP depth");
  TestCliffordUnitaryCircuitGenerationCheck(layout[0].at("H") == std::vector<QubitCoordinates>{{0}}, "H schedule");
  TestCliffordUnitaryCircuitGenerationCheck(layout[0].at("S") == std::vector<QubitCoordinates>{{1}}, "S schedule");
  TestCliffordUnitaryCircuitGenerationCheck(
      layout[1].at("CX") == std::vector<QubitCoordinates>{{0}, {1}}, "CX pair order");
  TestCliffordUnitaryCircuitGenerationCheck(
      AssignExecutionCycles(12, {}).empty(), "Empty circuit retains width externally");
  const auto largeCoordinate = AssignExecutionCycles(65537, {{OPERATION_H, {65536}}});
  TestCliffordUnitaryCircuitGenerationCheck(
      largeCoordinate[0].at("H")[0] == QubitCoordinates{0, 1}, "Base-65536 coordinate encoding");
  TestCliffordUnitaryCircuitGenerationCheck(
      AssignExecutionCycles(65536, {{OPERATION_H, {65535}}})[0].at("H")[0] == QubitCoordinates{65535},
      "Single-limb boundary");
}

////////////////////////////////////////////////////////////
/// @brief Rejects malformed operations and packed layers without partially modifying the input.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, Validation) {
  Rejects([] { SampleBravyiMaslovLayers(0, 0); });
  Rejects([] { SampleBravyiMaslovLayers(std::uint64_t{1} << 32, 0); });
  Rejects([] { GenerateCliffordUnitaryCircuit(2, 2, 0); });
  for (const auto& operation : std::vector<QuantumOperation>{
           {99, {0}},
           {OPERATION_H, {}},
           {OPERATION_H, {0, 1}},
           {OPERATION_CX, {0}},
           {OPERATION_CX, {0, 0}},
           {OPERATION_S, {2}}}) {
    Rejects([&] { AssignExecutionCycles(2, {operation}); });
    auto operations = std::vector<QuantumOperation>{operation};
    const auto original = operations;
    Rejects([&] { OptimizeCliffordCircuit(2, operations); });
    TestCliffordUnitaryCircuitGenerationCheck(operations == original, "Invalid input should not be partially modified");
  }
  auto bad = TestCliffordUnitaryCircuitGenerationIdentityLayers(2);
  bad.permutation = {0, 0};
  Rejects([&] { ConstructCliffordCircuit(bad); });
  bad = TestCliffordUnitaryCircuitGenerationIdentityLayers(2);
  bad.hadamards[0] = 8;
  Rejects([&] { ConstructCliffordCircuit(bad); });
  bad = TestCliffordUnitaryCircuitGenerationIdentityLayers(2);
  bad.gamma2[0] = 2;
  Rejects([&] { ConstructCliffordCircuit(bad); });
  bad = TestCliffordUnitaryCircuitGenerationIdentityLayers(2);
  bad.delta2[0] |= 2;
  Rejects([&] { ConstructCliffordCircuit(bad); });
  bad = TestCliffordUnitaryCircuitGenerationIdentityLayers(2);
  bad.gamma1[0] = 1;
  Rejects([&] { ConstructCliffordCircuit(bad); });
  bad = TestCliffordUnitaryCircuitGenerationIdentityLayers(2);
  bad.delta1.pop_back();
  Rejects([&] { ConstructCliffordCircuit(bad); });
}

////////////////////////////////////////////////////////////
/// @brief Checks seeded generation, optimizer idempotence, and signed-generator preservation.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, RandomProperties) {
  for (const auto n : {1U, 2U, 3U, 5U, 10U, 20U}) {
    for (std::uint64_t seed = 0; seed < 50; ++seed) {
      const auto layers = SampleBravyiMaslovLayers(n, seed);
      auto raw = ConstructCliffordCircuit(layers);
      TestCliffordUnitaryCircuitGenerationCheck(
          raw == ConstructCliffordCircuit(SampleBravyiMaslovLayers(n, seed)), "Native seed reproducibility");
      const auto ideal = TestCliffordUnitaryCircuitGenerationSignedImages(n, raw);
      OptimizeCliffordCircuit(n, raw);
      TestCliffordUnitaryCircuitGenerationCheck(
          TestCliffordUnitaryCircuitGenerationSignedImages(n, raw) == ideal,
          "Optimizer must preserve all signed generators");
      const auto optimized = raw;
      OptimizeCliffordCircuit(n, raw);
      TestCliffordUnitaryCircuitGenerationCheck(raw == optimized, "Optimizer idempotence");
      TestCliffordUnitaryCircuitGenerationCheck(
          GenerateCliffordUnitaryCircuit(n, 1, seed) == AssignExecutionCycles(n, raw),
          "Convenience entry point argument order and output");
    }
  }
  // Random H/S/CX words exercise dependencies beyond the canonical generator.
  std::mt19937_64 random(781);
  for (unsigned int sample = 0; sample < 200; ++sample) {
    std::vector<QuantumOperation> operations;
    for (unsigned int i = 0; i < 200; ++i) {
      const auto op = static_cast<std::uint32_t>(random() % 3);
      const auto a = static_cast<std::uint32_t>(random() % 5);
      if (op == OPERATION_CX) {
        operations.push_back({op, {a, (a + 1U + static_cast<std::uint32_t>(random() % 4)) % 5}});
      } else {
        operations.push_back({op, {a}});
      }
    }
    const auto before = TestCliffordUnitaryCircuitGenerationSignedImages(5, operations);
    OptimizeCliffordCircuit(5, operations);
    TestCliffordUnitaryCircuitGenerationCheck(
        before == TestCliffordUnitaryCircuitGenerationSignedImages(5, operations), "Random-word signed equivalence");
  }
  // Fixed-seed distribution check: n=1 has 24 equally likely Cliffords.
  // The loose 8-standard-deviation threshold can detect gross bias but cannot establish uniformity.
  std::map<std::vector<TestCliffordUnitaryCircuitGenerationPauliImage>, unsigned int> frequencies;
  unsigned int hadamards = 0;
  constexpr unsigned int samples = 24000;
  for (unsigned int seed = 0; seed < samples; ++seed) {
    auto layers = SampleBravyiMaslovLayers(1, seed);
    hadamards += static_cast<unsigned int>(layers.hadamards[0]);
    ++frequencies[TestCliffordUnitaryCircuitGenerationSignedImages(1, ConstructCliffordCircuit(layers))];
  }
  TestCliffordUnitaryCircuitGenerationCheck(frequencies.size() == 24, "Single-qubit sampler must cover all Cliffords");
  for (const auto& [image, count] : frequencies) {
    (void)image;
    TestCliffordUnitaryCircuitGenerationCheck(count > 750 && count < 1250, "Single-qubit distribution bias");
  }
  TestCliffordUnitaryCircuitGenerationCheck(hadamards > 15000 && hadamards < 17000, "Quantum-Mallows n=1 has P(H)=2/3");
  // At the first n=2 draw the ascending-rank Mallows weights are 1:2:4:8.
  // This checks the actual mapping from random number generator (RNG) draws to ranks; exact group enumeration is
  // below.
  std::array<unsigned int, 4> mallowsCounts{};
  for (unsigned int seed = 0; seed < 60000; ++seed) {
    const auto layers = SampleBravyiMaslovLayers(2, seed);
    const auto h = layers.hadamards[0] & 1U;
    const auto k = 1U + layers.permutation[0];
    const auto exponent = (h ? 4U - k : k - 1U);
    ++mallowsCounts[exponent];
  }
  for (unsigned int exponent = 0; exponent < 4; ++exponent) {
    const auto expected = 4000U << exponent;
    TestCliffordUnitaryCircuitGenerationCheck(
        mallowsCounts[exponent] > expected - 1200 && mallowsCounts[exponent] < expected + 1200,
        "Two-qubit Mallows weights");
  }
  for (const auto n : {63U, 64U, 65U, 127U, 128U, 1024U}) {
    const auto layers = SampleBravyiMaslovLayers(n, 73);
    TestCliffordUnitaryCircuitGenerationCheck(layers.hadamards.size() == (n + 63U) / 64U, "Packed-bit vector width");
    TestCliffordUnitaryCircuitGenerationCheck(layers.gamma1.size() == n * ((n + 63U) / 64U), "Packed matrix stride");
  }
}

static_assert(std::is_same_v<QuantumOperation, std::pair<std::uint32_t, std::vector<std::uint32_t>>>);

////////////////////////////////////////////////////////////
/// @brief Reads one bit from a packed 64-bit word vector.
///
/// @param bits Packed bit-vector words.
/// @param index Zero-based bit index.
/// @return Value of the requested bit; throws if its word is out of range.
////////////////////////////////////////////////////////////
static bool TestCliffordUnitaryCircuitGenerationPackedBit(const std::vector<std::uint64_t>& bits, std::size_t index) {
  return (bits.at(index / 64) >> (index % 64)) & 1U;
}

////////////////////////////////////////////////////////////
/// @brief Reads a matrix bit using the padded row stride.
///
/// @param matrix Packed binary matrix.
/// @param n Number of qubits.
/// @param row Zero-based matrix row.
/// @param column Zero-based matrix column.
/// @return Value at the requested row and column.
////////////////////////////////////////////////////////////
static bool TestCliffordUnitaryCircuitGenerationLayerBit(
    const std::vector<std::uint64_t>& matrix,
    std::size_t n,
    std::size_t row,
    std::size_t column) {
  return TestCliffordUnitaryCircuitGenerationPackedBit(matrix, row * ((n + 63) / 64) * 64 + column);
}

////////////////////////////////////////////////////////////
/// @brief Builds positive single-qubit X generators followed by Z generators.
///
/// @param n Number of qubits.
/// @return The 2n generators in X-then-Z order.
////////////////////////////////////////////////////////////
static std::vector<PauliOperator> TestCliffordUnitaryCircuitGenerationPauliGenerators(std::size_t n) {
  std::vector<PauliOperator> result;
  for (char letter : {'X', 'Z'}) {
    for (std::size_t q = 0; q < n; ++q) {
      result.push_back({false, {{EncodeFlatQubitIndex(q), letter}}});
    }
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Appends a reference CX/CZ/S realization of one Borel layer.
///
/// @param layout Instruction layout to inspect or construct.
/// @param n Number of qubits.
/// @param gamma Packed symmetric gamma matrix.
/// @param delta Packed delta matrix.
////////////////////////////////////////////////////////////
static void TestCliffordUnitaryCircuitGenerationAppendReferenceBorel(
    CircuitLayout& layout,
    std::size_t n,
    const std::vector<std::uint64_t>& gamma,
    const std::vector<std::uint64_t>& delta) {
  for (std::size_t control = 0; control < n; ++control) {
    for (std::size_t target = control + 1; target < n; ++target) {
      if (TestCliffordUnitaryCircuitGenerationLayerBit(delta, n, target, control)) {
        layout.push_back({{"CX", {EncodeFlatQubitIndex(control), EncodeFlatQubitIndex(target)}}});
      }
    }
  }
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = a + 1; b < n; ++b) {
      if (TestCliffordUnitaryCircuitGenerationLayerBit(gamma, n, a, b)) {
        layout.push_back({{"CZ", {EncodeFlatQubitIndex(a), EncodeFlatQubitIndex(b)}}});
      }
    }
    if (TestCliffordUnitaryCircuitGenerationLayerBit(gamma, n, a, a)) {
      layout.push_back({{"S", {EncodeFlatQubitIndex(a)}}});
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Computes reference generator images independently of the native gate emitter.
///
/// @param layers Canonical Bravyi–Maslov layer data.
/// @return Signed generator images under the supplied canonical layers.
////////////////////////////////////////////////////////////
static std::vector<PauliOperator> TestCliffordUnitaryCircuitGenerationIntendedSignedImages(
    const BravyiMaslovLayers& layers) {
  const auto n = layers.numQubits;
  CircuitLayout prefix;
  TestCliffordUnitaryCircuitGenerationAppendReferenceBorel(prefix, n, layers.gamma2, layers.delta2);
  for (std::size_t q = 0; q < n; ++q) {
    if (TestCliffordUnitaryCircuitGenerationPackedBit(layers.pauliZ, q)) {
      prefix.push_back({{"Z", {EncodeFlatQubitIndex(q)}}});
    }
    if (TestCliffordUnitaryCircuitGenerationPackedBit(layers.pauliX, q)) {
      prefix.push_back({{"X", {EncodeFlatQubitIndex(q)}}});
    }
  }
  auto images =
      StabilizerState::ConjugatePauliOperators(TestCliffordUnitaryCircuitGenerationPauliGenerators(n), prefix);
  std::vector<std::size_t> destinationOf(n);
  for (std::size_t destination = 0; destination < n; ++destination) {
    destinationOf[layers.permutation[destination]] = destination;
  }
  for (auto& image : images) {
    std::map<QubitCoordinates, char> relabeled;
    for (const auto& [coordinate, letter] : image.second) {
      relabeled.emplace(EncodeFlatQubitIndex(destinationOf.at(DecodeFlatQubitIndex(coordinate))), letter);
    }
    image.second = std::move(relabeled);
  }
  CircuitLayout suffix;
  for (std::size_t q = 0; q < n; ++q) {
    if (TestCliffordUnitaryCircuitGenerationPackedBit(layers.hadamards, q)) {
      suffix.push_back({{"H", {EncodeFlatQubitIndex(q)}}});
    }
  }
  TestCliffordUnitaryCircuitGenerationAppendReferenceBorel(suffix, n, layers.gamma1, layers.delta1);
  return StabilizerState::ConjugatePauliOperators(images, suffix);
}

// Exhaustively enumerate the canonical free bits for small n.

////////////////////////////////////////////////////////////
/// @struct TestCliffordUnitaryCircuitGenerationFreeLayerBit
/// @brief One independent packed-matrix bit in a Clifford parameterization.
////////////////////////////////////////////////////////////
struct TestCliffordUnitaryCircuitGenerationFreeLayerBit {
    ////////////////////////////////////////////////////////////
    /// @brief Matrix selector: 0 gamma1, 1 delta1, 2 gamma2, or 3 delta2.
    ////////////////////////////////////////////////////////////
    unsigned int field;

    ////////////////////////////////////////////////////////////
    /// @brief Zero-based matrix row.
    ////////////////////////////////////////////////////////////
    std::size_t row;

    ////////////////////////////////////////////////////////////
    /// @brief Zero-based matrix column.
    ////////////////////////////////////////////////////////////
    std::size_t column;

    ////////////////////////////////////////////////////////////
    /// @brief Whether toggling this bit also toggles its transposed partner.
    ////////////////////////////////////////////////////////////
    bool symmetric;
};

////////////////////////////////////////////////////////////
/// @brief Enumerates matrix bits allowed by the Hadamard/permutation constraints.
///
/// @param layers Canonical Bravyi–Maslov layer data.
/// @return Free bit descriptors, including whether a symmetric partner must be toggled.
////////////////////////////////////////////////////////////
static std::vector<TestCliffordUnitaryCircuitGenerationFreeLayerBit> TestCliffordUnitaryCircuitGenerationFreeBits(
    const BravyiMaslovLayers& layers) {
  std::vector<TestCliffordUnitaryCircuitGenerationFreeLayerBit> bits;
  const std::size_t n = layers.numQubits;
  for (std::size_t i = 0; i < n; ++i) {
    bits.push_back({2, i, i, false});
    if (TestCliffordUnitaryCircuitGenerationPackedBit(layers.hadamards, i)) {
      bits.push_back({0, i, i, false});
    }
    for (std::size_t j = 0; j < i; ++j) {
      bits.push_back({2, i, j, true});
      bits.push_back({3, i, j, false});
      const bool hi = TestCliffordUnitaryCircuitGenerationPackedBit(layers.hadamards, i);
      const bool hj = TestCliffordUnitaryCircuitGenerationPackedBit(layers.hadamards, j);
      const bool less = (layers.permutation[i] < layers.permutation[j]);
      if ((hi && hj) || (hi && !hj && less) || (!hi && hj && !less)) {
        bits.push_back({0, i, j, true});
      }
      if ((!hi && hj) || (hi && hj && !less) || (!hi && !hj && less)) {
        bits.push_back({1, i, j, false});
      }
    }
  }
  return bits;
}

////////////////////////////////////////////////////////////
/// @brief Evaluates the exponent of the sampled Hadamard/permutation weight.
///
/// @param layers Canonical Bravyi–Maslov layer data.
/// @return Integer exponent used in the exact parameterization-weight check.
////////////////////////////////////////////////////////////
static unsigned int TestCliffordUnitaryCircuitGenerationMallowsExponent(const BravyiMaslovLayers& layers) {
  std::vector<std::uint32_t> remaining(layers.numQubits);
  std::iota(remaining.begin(), remaining.end(), 0U);
  unsigned int exponent = 0;
  for (std::size_t i = 0; i < layers.numQubits; ++i) {
    const auto it = std::find(remaining.begin(), remaining.end(), layers.permutation[i]);
    const auto k = static_cast<unsigned int>(it - remaining.begin() + 1);
    exponent += (TestCliffordUnitaryCircuitGenerationPackedBit(layers.hadamards, i) ? 2 * remaining.size() - k : k - 1);
    remaining.erase(it);
  }
  return exponent;
}

////////////////////////////////////////////////////////////
/// @brief Packs small-register generator images into a comparison key.
///
/// @param n Number of qubits.
/// @param images X/Z generator images.
/// @param signedImages Whether sign bits are included in the comparison key.
/// @return Packed key, including sign bits only when requested.
////////////////////////////////////////////////////////////
static std::uint64_t TestCliffordUnitaryCircuitGenerationImageKey(
    std::size_t n,
    const std::vector<TestCliffordUnitaryCircuitGenerationPauliImage>& images,
    bool signedImages) {
  std::uint64_t result = 0;
  for (const auto& [x, z, sign] : images) {
    result = (result << (2 * n)) | x | (z << n);
    if (signedImages) {
      result = (result << 1) | sign;
    }
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Enumerates small Clifford parameterizations and verifies group size and equal weights.
///
/// @param n Number of qubits.
/// @param includePaulis Whether to enumerate Pauli sign degrees of freedom.
/// @param expectedSize Expected number of distinct group elements.
////////////////////////////////////////////////////////////
static void TestCliffordUnitaryCircuitGenerationCheckExhaustiveGroup(
    std::size_t n,
    bool includePaulis,
    std::uint64_t expectedSize) {
  std::unordered_set<std::uint64_t> distinct;
  distinct.reserve(expectedSize);
  std::uint64_t total = 0;
  auto layers = TestCliffordUnitaryCircuitGenerationIdentityLayers(n);
  std::vector<std::uint32_t> permutation = layers.permutation;
  do {
    for (std::uint64_t h = 0; h < (1ULL << n); ++h) {
      layers = TestCliffordUnitaryCircuitGenerationIdentityLayers(n);
      layers.permutation = permutation;
      layers.hadamards[0] = h;
      const auto bits = TestCliffordUnitaryCircuitGenerationFreeBits(layers);
      const auto firstFree = std::count_if(bits.begin(), bits.end(), [](const auto& b) { return b.field < 2; });
      // Exact weights: P(h,p)=2^exponent/product(4^m-1); free bits contribute
      // 2^-(firstFree+n*n+2*n). Thus every signed parameterization has weight
      // exactly 1/[2^(n*n+2*n)*product(4^m-1)] iff exponent == firstFree.
      ASSERT_EQ(TestCliffordUnitaryCircuitGenerationMallowsExponent(layers), firstFree);
      std::array<std::vector<std::uint64_t>*, 4> fields = {
          &layers.gamma1, &layers.delta1, &layers.gamma2, &layers.delta2};
      for (std::uint64_t assignment = 0; assignment < (1ULL << bits.size()); ++assignment) {
        // Gray-code iteration changes one free bit between adjacent assignments.
        if (assignment != 0) {
          const auto& bit = bits[std::countr_zero(assignment)];
          auto& matrix = *fields[bit.field];
          matrix[bit.row] ^= 1ULL << bit.column;
          if (bit.symmetric) {
            matrix[bit.column] ^= 1ULL << bit.row;
          }
        }
        const std::uint64_t pauliCount = (includePaulis ? 1ULL << (2 * n) : 1);
        for (std::uint64_t pauli = 0; pauli < pauliCount; ++pauli) {
          layers.pauliX[0] = pauli & ((1ULL << n) - 1);
          layers.pauliZ[0] = pauli >> n;
          const auto images = TestCliffordUnitaryCircuitGenerationSignedImages(n, ConstructCliffordCircuit(layers));
          distinct.insert(TestCliffordUnitaryCircuitGenerationImageKey(n, images, includePaulis));
          ++total;
        }
      }
    }
  } while (std::next_permutation(permutation.begin(), permutation.end()));
  EXPECT_EQ(total, expectedSize);
  EXPECT_EQ(distinct.size(), expectedSize);  // Require equal weights and a bijection as well as coverage.
}

////////////////////////////////////////////////////////////
/// @brief Verifies intended unitary across registers and levels.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, IntendedUnitaryAcrossRegistersAndLevels) {
  for (auto n : {1U, 2U, 3U, 5U, 10U, 20U, 35U, 63U, 64U, 65U, 85U, 127U, 128U}) {
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
      SCOPED_TRACE("n=" + std::to_string(n) + " seed=" + std::to_string(seed));
      const auto layers = SampleBravyiMaslovLayers(n, seed);
      const auto expected = TestCliffordUnitaryCircuitGenerationIntendedSignedImages(layers);
      for (auto level : {0U, 1U}) {
        const auto layout = GenerateCliffordUnitaryCircuit(n, level, seed);
        EXPECT_EQ(
            StabilizerState::ConjugatePauliOperators(TestCliffordUnitaryCircuitGenerationPauliGenerators(n), layout),
            expected);
        EXPECT_EQ(Random::GenerateRandomCliffordUnitaryCircuit(n, level, seed), layout);
        for (const auto& cycle : layout) {
          ASSERT_FALSE(cycle.empty());
          std::set<QubitCoordinates> occupied;
          for (const auto& [operation, coordinates] : cycle) {
            ASSERT_TRUE(operation == "H" || operation == "S" || operation == "CX");
            if (operation == "CX") {
              EXPECT_EQ(coordinates.size() % 2, 0u);
            }
            for (const auto& coordinate : coordinates) {
              EXPECT_LT(DecodeFlatQubitIndex(coordinate), n);
              EXPECT_TRUE(occupied.insert(coordinate).second);
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies exhaustive uniform signed one and two qubit groups.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, ExhaustiveUniformSignedOneAndTwoQubitGroups) {
  TestCliffordUnitaryCircuitGenerationCheckExhaustiveGroup(1, true, 24);
  TestCliffordUnitaryCircuitGenerationCheckExhaustiveGroup(2, true, 11520);
}

////////////////////////////////////////////////////////////
/// @brief Verifies exhaustive three qubit symplectic group.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, ExhaustiveThreeQubitSymplecticGroup) {
  // Pauli choices independently supply all 2^(2n) sign patterns.
  TestCliffordUnitaryCircuitGenerationCheckExhaustiveGroup(3, false, 1451520);
}

////////////////////////////////////////////////////////////
/// @brief Verifies exact mallows weight identity through six qubits.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, ExactMallowsWeightIdentityThroughSixQubits) {
  for (std::size_t n = 1; n <= 6; ++n) {
    auto layers = TestCliffordUnitaryCircuitGenerationIdentityLayers(n);
    do {
      for (std::uint64_t h = 0; h < (1ULL << n); ++h) {
        layers.hadamards[0] = h;
        const auto bits = TestCliffordUnitaryCircuitGenerationFreeBits(layers);
        const auto firstFree = std::count_if(bits.begin(), bits.end(), [](const auto& b) { return b.field < 2; });
        ASSERT_EQ(TestCliffordUnitaryCircuitGenerationMallowsExponent(layers), firstFree) << "n=" << n;
      }
    } while (std::next_permutation(layers.permutation.begin(), layers.permutation.end()));
  }
}

////////////////////////////////////////////////////////////
/// @brief Seeds zero and the largest value reproduce their circuits, both optimization levels are accepted through
///        Random, and an unsupported level is rejected.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, SeedZeroMaxAndOptimizationLevels) {
  for (auto seed : {0ULL, std::numeric_limits<unsigned long long>::max()}) {
    EXPECT_EQ(GenerateCliffordUnitaryCircuit(65, 1, seed), GenerateCliffordUnitaryCircuit(65, 1, seed));
  }
  EXPECT_NO_THROW(Random::GenerateRandomCliffordUnitaryCircuit(1, 1, 0));
  EXPECT_NO_THROW(Random::GenerateRandomCliffordUnitaryCircuit(1, 0, 0));
  EXPECT_THROW(Random::GenerateRandomCliffordUnitaryCircuit(2, 3, 0), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies declared width survives empty and untouched bodies.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, DeclaredWidthSurvivesEmptyAndUntouchedBodies) {
  const std::string circuitId = "NativeWidthFixture";
  const std::vector<QubitCoordinates> registerQubits = {{0}, {1}, {2}};
  const CircuitConfigurationMap configs = {{PauliEigenstate{}, {{PauliOperator{}, circuitId}}}};
  for (const auto& body : std::vector<CircuitLayout>{{}, {{{"H", {{0}}}}}}) {
    for (const std::string scheme : {"None", "CliNR(1|960101)"}) {
      Noise noise("Depolarizing[GateLevel(1|10)]", {1e-4, 1e-4, 1});
      Encoding encoding(scheme);
      encoding().Initialize({{circuitId, body}}, configs, noise, false, false, "StabilizerState", 3);
      EXPECT_EQ(encoding().GetLogicalQubitCount(), 3u);
      EXPECT_EQ(encoding().GetEncodedQubitCount(), (scheme == "None") ? 3u : 10u);
      EXPECT_EQ(encoding().GetLogicalCircuit(), body);
      EXPECT_EQ(encoding().GetLogicalQubits(), registerQubits);
    }
  }
  Noise noise("Depolarizing", {1e-4, 1e-4, 1});
  Encoding encoding("None");
  const std::unordered_map<std::string, CircuitLayout> outside = {{circuitId, {{{"H", {{3}}}}}}};
  EXPECT_THROW(
      encoding().Initialize(outside, configs, noise, false, false, "StabilizerState", 3), std::invalid_argument);
  const std::unordered_map<std::string, CircuitLayout> identity = {{circuitId, {}}};
  EXPECT_THROW(
      encoding().Initialize(identity, configs, noise, false, false, "StabilizerState", 0), std::invalid_argument);
  EXPECT_THROW(encoding().Initialize({}, configs, noise, false, false), std::invalid_argument);
  const std::unordered_map<std::string, CircuitLayout> malformed = {{circuitId, {{{"H", {{0, 0, 0, 0, 1}}}}}}};
  EXPECT_THROW(
      encoding().Initialize(malformed, configs, noise, false, false, "StabilizerState", 3), std::invalid_argument);
  // Retain one-qubit identity as a valid uniform sample.
  for (const std::string scheme : {"None", "CliNR(1|960113)"}) {
    Encoding single(scheme);
    single().Initialize(identity, configs, noise, false, false, "StabilizerState", 1);
    EXPECT_EQ(single().GetLogicalQubitCount(), 1u);
    EXPECT_EQ(single().GetEncodedQubitCount(), (scheme == "None") ? 1u : 4u);
    EXPECT_TRUE(single().GetLogicalCircuit().empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies cached register width and unitary identifier (ID) ranges.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGeneration, CachedRegisterWidthAndUnitaryIdRanges) {
  // The global test environment redirects Resources and Results into Testing/.
  WriteTestNoiseConfigFile("native_clifford_logical_spam.json", R"json({
    "useTwoQubitChannels": false,
    "relativePhysicalMetricValues": true,
    "logicalNoise": {"gates": "NONE", "initialization": true, "measurement": true},
    "physicalNoise": [
      {"gateType": "RZ", "channel": "Depolarizing", "channelInfidelity": 1.0},
      {"gateType": "MZ", "channel": "Depolarizing", "channelInfidelity": 1.0}
    ]
  })json");
  std::filesystem::create_directories(GetRandomCircuitDir());
  for (std::uint64_t id = 960110; id <= 960111; ++id) {
    const CircuitLayout body = ((id == 960110) ? CircuitLayout{} : CircuitLayout{{{"H", {{0}}}}});
    const std::string args = "Unitary|3|" + std::to_string(id);
    const auto file = GetRandomCircuitDir() / ("Unitary_3_" + std::to_string(id) + ".bin");
    SaveCircuitLayout(body, file);
    const auto [loaded, width, depth] = Random::GetRandomCircuit(Random::ParseAttributes(args));
    EXPECT_EQ(loaded, body);
    EXPECT_EQ(width, 3u);
    EXPECT_EQ(depth, body.size());
    for (const std::string scheme : {"None", "CliNR(1|960112)"}) {
      Random circuit(
          "Random(" + args + ")",
          "Depolarizing[GateLevel(1|10)]",
          {1e-4, 1e-4, 1},
          "ChannelInfidelity(WRST)",
          scheme,
          {"Native"},
          "StabilizerState",
          false);
      EXPECT_EQ(circuit.encoding().GetLogicalQubitCount(), 3u);
      EXPECT_EQ(circuit.encoding().GetLogicalCircuit(), body);
      for (const auto& [identifier, expectation] : circuit.GetIdealCircuitObservableExpectation()) {
        EXPECT_NEAR(expectation, 1.0, ROUNDING_TOLERANCE) << identifier;
      }
    }
    EXPECT_EQ(LoadCircuitLayout(file), body);
    // Explicit logical state preparation and measurement (SPAM) initializes and reads out every wire, even when
    // the cached unitary body is completely empty. Built-in GateLevel and
    // CircuitLevel deliberately keep logical boundary SPAM ideal.
    for (const std::string scheme : {"None", "CliNR(1|960114)"}) {
      Random circuit(
          "Random(" + args + ")",
          "Depolarizing[LocalizationFile(native_clifford_logical_spam.json)]",
          {1e-4, 1e-4, 1},
          "ChannelInfidelity(WRST)",
          scheme,
          {"Native"},
          "StabilizerState",
          false);
      EXPECT_TRUE(Random::HasSPAMErrors(args, circuit.noise));
      const auto& logical = circuit.encoding().GetLogicalCircuit();
      ASSERT_FALSE(logical.empty());
      EXPECT_EQ(logical.front().at("RZ").size(), 3u);
      EXPECT_EQ(logical.back().at("MZ").size(), 3u);
      EXPECT_EQ(circuit.encoding().GetLogicalQubitCount(), 3u);
    }
  }
  const auto components = Random::GetComponentCircuitConfigurations("Unitary|3|1:10");
  ASSERT_EQ(components.size(), 10u);
  EXPECT_EQ(components.front(), "Random(Unitary|3|1)");
  EXPECT_EQ(components.back(), "Random(Unitary|3|10)");
}
