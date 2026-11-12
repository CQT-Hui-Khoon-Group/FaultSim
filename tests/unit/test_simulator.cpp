////////////////////////////////////////////////////////////
/// @file test_simulator.cpp
/// @brief Checks the simulator backends, the Simulator wrapper and prepared-circuit execution.
///
/// Covers FrameFactoredStateVector evolution against dense references, backend and prepared-circuit
/// ownership, mapping compatibility, measurement random number generators (RNGs), resets, noise
/// placement, postselection, allocation and template dispatch. Analytical asymmetric-channel cases check
/// tensor target ordering on the StateVector, DensityMatrix and FrameFactoredStateVector backends,
/// including prepared execution and nonconsecutive coordinate mappings.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/None.hpp>
#include <Simulation/Encoding/RepetitionCode.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/FrameFactoredStateVector.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance between a factored-state Pauli expectation and its dense state-vector reference, which
///        reach the value through different matrix products.
////////////////////////////////////////////////////////////
constexpr double DENSE_REFERENCE_TOLERANCE = 2e-11;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for norms, postselection probabilities and fixed Pauli expectations of factored states,
///        which renormalize after each channel or measurement.
////////////////////////////////////////////////////////////
constexpr double NORMALIZATION_TOLERANCE = 2e-13;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for Pauli expectations that a factored state keeps in its Pauli frame.
////////////////////////////////////////////////////////////
constexpr double FRAME_EXPECTATION_TOLERANCE = 1e-13;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for the expectation of about 2e-12 left by a rotation through a tiny angle, fine enough to
///        resolve that value.
////////////////////////////////////////////////////////////
constexpr double SMALL_ROTATION_EXPECTATION_TOLERANCE = 1e-24;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for Pauli expectations checked on every simulator backend, including the dense
///        state-vector and density-matrix backends.
////////////////////////////////////////////////////////////
constexpr double CROSS_BACKEND_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance on an outcome frequency from 4096 seeded measurements, about five binomial standard
///        deviations.
////////////////////////////////////////////////////////////
constexpr double SAMPLED_FREQUENCY_TOLERANCE = 0.04;

////////////////////////////////////////////////////////////
/// @class TestFrameFactoredProbe
/// @brief Exposes validated direct matrix evolution without constructing noise fixtures.
////////////////////////////////////////////////////////////
class TestFrameFactoredProbe : public FrameFactoredStateVector {
  public:
    // Inherited constructors; their contracts are documented in FrameFactoredStateVector.
    using FrameFactoredStateVector::FrameFactoredStateVector;

    ////////////////////////////////////////////////////////////
    /// @brief Applies a small test channel in canonical tensor order.
    ///
    /// @param operators Ordered trace-preserving Kraus matrices.
    /// @param targets Physical target identifiers (IDs), leftmost tensor factor first.
    ////////////////////////////////////////////////////////////
    void Channel(const std::vector<Eigen::MatrixXcd>& operators, const std::vector<std::uint64_t>& targets) {
      ApplyChannel(ExpandKrausOperators(operators, targets.size()), targets);
    }
};

////////////////////////////////////////////////////////////
/// @brief Checks the full Pauli basis against an independent little-endian dense vector.
///
/// @param simulator Small factored state with registered numeric coordinates.
/// @param state Normalized dense reference vector.
////////////////////////////////////////////////////////////
static void ExpectFactoredDenseEqual(const FrameFactoredStateVector& simulator, const Eigen::VectorXcd& state) {
  const auto width = std::countr_zero(static_cast<unsigned>(state.size()));
  for (unsigned word = 0; word < static_cast<unsigned>(state.size() * state.size()); ++word) {
    PauliOperator pauli{false, {}};
    Eigen::MatrixXcd matrix = Eigen::MatrixXcd::Ones(1, 1);
    for (int q = width - 1; q >= 0; --q) {
      const unsigned axis = (word >> (2 * q)) & 3;
      if (axis) {
        pauli.second.emplace(QubitCoordinates{static_cast<std::uint16_t>(q)}, "IXYZ"[axis]);
      }
      const Eigen::MatrixXcd factor = ((axis == 0) ? I : (axis == 1) ? X : (axis == 2) ? Y : Z);
      matrix = Eigen::kroneckerProduct(matrix, factor).eval();
    }
    EXPECT_NEAR(
        simulator.PeekPauliExpectation(pauli),
        (state.adjoint() * matrix * state)(0, 0).real(),
        DENSE_REFERENCE_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Applies a local dense matrix independently of simulator Pauli expansions.
///
/// @param state Little-endian reference state.
/// @param matrix Local matrix in leftmost-target-first tensor order.
/// @param targets Ordered physical bit positions.
/// @return Unnormalized dense output.
////////////////////////////////////////////////////////////
static Eigen::VectorXcd ApplyFactoredDenseReference(
    const Eigen::VectorXcd& state,
    const Eigen::MatrixXcd& matrix,
    const std::vector<std::uint64_t>& targets) {
  Eigen::VectorXcd output = Eigen::VectorXcd::Zero(state.size());
  for (Eigen::Index i = 0; i < state.size(); ++i) {
    std::size_t column = 0;
    std::size_t cleared = i;
    for (const auto q : targets) {
      column = 2 * column + ((i >> q) & 1);
      cleared &= ~(std::size_t{1} << q);
    }
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
      auto index = cleared;
      for (std::size_t t = 0; t < targets.size(); ++t) {
        index |= ((row >> (targets.size() - 1 - t)) & 1) << targets[t];
      }
      output[index] += matrix(row, column) * state[i];
    }
  }
  return output;
}

////////////////////////////////////////////////////////////
/// @brief General two-qubit orbits, retained content caches and clones match dense trajectories.
///
/// Fixed complex matrices provide non-product Kraus maps without channel-generation
/// randomness. Repeated and changing plans are interleaved with changing Clifford frames.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, GeneralChannelTilesAndProbabilityCache) {
  const std::complex<double> imaginary(0, 1);
  Eigen::MatrixXcd raw(4, 4);
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      raw(i, j) = {std::sin(0.31 + 1.7 * i + 0.83 * j), std::cos(0.47 + 0.9 * i - 1.21 * j)};
    }
  }
  const Eigen::MatrixXcd basis = raw.householderQr().householderQ();
  const Eigen::MatrixXcd h = (X + Z) / std::sqrt(2.0);
  for (unsigned seed = 0; seed < 4; ++seed) {
    TestFrameFactoredProbe simulator(4, std::mt19937(seed));
    simulator.RegisterQubits({{0}, {1}, {2}, {3}});
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(16);
    state[0] = 1;
    for (unsigned q = 0; q < 4; ++q) {
      const Eigen::MatrixXcd rotation = std::cos(0.17 + q * 0.1) * I - imaginary * std::sin(0.17 + q * 0.1) * Y;
      simulator.Channel({rotation}, {q});
      state = ApplyFactoredDenseReference(state, rotation, {q});
    }
    Eigen::MatrixXcd cnot = Eigen::MatrixXcd::Zero(4, 4);
    for (unsigned i = 0; i < 4; ++i) {
      cnot(i ^ ((i & 2) ? 1 : 0), i) = 1.0;
    }
    for (const auto q : {0U, 2U}) {
      simulator.H({q});
      state = ApplyFactoredDenseReference(state, h, {q});
      simulator.CNOT({q, q + 1});
      state = ApplyFactoredDenseReference(state, cnot, {q, q + 1});
    }
    std::mt19937 referenceRng(seed);
    for (unsigned step = 0; step < 74; ++step) {
      SCOPED_TRACE("seed=" + std::to_string(seed) + " step=" + std::to_string(step));
      const auto variant = ((step < 72) ? step / 2 : 0);
      const double angle = 0.13 + variant * 0.003;
      const Eigen::MatrixXcd rotation = std::cos(angle) * Eigen::MatrixXcd::Identity(4, 4) -
          imaginary * std::sin(angle) * Eigen::kroneckerProduct(Y, X).eval();
      Eigen::MatrixXcd a = Eigen::MatrixXcd::Zero(4, 4), b = a;
      for (int q = 0; q < 4; ++q) {
        const double probability = 0.12 + 0.21 * q;
        a(q, q) = std::sqrt(probability);
        b(q, q) = std::sqrt(1.0 - probability);
      }
      const std::vector<Eigen::MatrixXcd> operators = {
          rotation * basis * a * basis.adjoint(),
          Eigen::MatrixXcd::Zero(4, 4),
          basis.adjoint() * rotation * b * basis.adjoint()};
      const std::vector<std::uint64_t> targets =
          (step % 2 ? std::vector<std::uint64_t>{0, 3} : std::vector<std::uint64_t>{3, 1});
      simulator.H({2});
      state = ApplyFactoredDenseReference(state, h, {2});
      double draw = std::generate_canonical<double, 53>(referenceRng);
      bool selected = false;
      for (const auto& op : operators) {
        const auto candidate = ApplyFactoredDenseReference(state, op, targets);
        const double probability = candidate.squaredNorm();
        if (draw < probability) {
          state = candidate / std::sqrt(probability);
          selected = true;
          break;
        }
        draw -= probability;
      }
      ASSERT_TRUE(selected);
      auto copy = simulator;
      simulator.Channel(operators, targets);
      copy.Channel(operators, targets);
      if (step % 12 == 0 || step >= 72) {
        ExpectFactoredDenseEqual(simulator, state);
        ExpectFactoredDenseEqual(copy, state);
      }
      EXPECT_NEAR(simulator.PeekPauliExpectation({false, {}}), 1.0, NORMALIZATION_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Large Kraus lists match dense evolution.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, LargeProbabilityPlanMatchesDense) {
  const std::complex<double> imaginary(0, 1);
  const Eigen::MatrixXcd a = std::cos(.31) * I - imaginary * std::sin(.31) * (X + Y + Z) / std::sqrt(3.0);
  const Eigen::MatrixXcd b = std::cos(.27) * I - imaginary * std::sin(.27) * (X + Y + Z) / std::sqrt(3.0);
  const Eigen::MatrixXcd unitary = Eigen::kroneckerProduct(a, b).eval();
  const std::vector<Eigen::MatrixXcd> operators(128, unitary / std::sqrt(128.0));
  const auto expansion = ExpandKrausOperators(operators, 2);
  std::size_t terms = 0;
  for (const auto& branch : expansion) {
    terms += branch.terms.size();
  }
  ASSERT_GT(expansion.size(), 64U);
  ASSERT_GT(terms, 1024U);
  TestFrameFactoredProbe simulator(2, std::mt19937(81));
  simulator.RegisterQubits({{0}, {1}});
  Eigen::VectorXcd state = Eigen::VectorXcd::Zero(4);
  state[0] = 1.0;
  for (unsigned step = 0; step < 3; ++step) {
    simulator.Channel(operators, {0, 1});
    state = ApplyFactoredDenseReference(state, unitary, {0, 1});
    ExpectFactoredDenseEqual(simulator, state);
  }
}

////////////////////////////////////////////////////////////
/// @brief Pair specializations preserve phases, signed masks and nonadjacent target order.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, PairCoefficientPatternsMatchDense) {
  const std::complex<double> imaginary(0, 1);
  TestFrameFactoredProbe simulator(4, std::mt19937(391));
  simulator.RegisterQubits({{0}, {1}, {2}, {3}});
  Eigen::VectorXcd state = Eigen::VectorXcd::Zero(16);
  state[0] = 1.0;
  for (unsigned q = 0; q < 4; ++q) {
    const Eigen::MatrixXcd rotation = std::cos(.17 + .04 * q) * I - imaginary * std::sin(.17 + .04 * q) * Y;
    simulator.Channel({rotation}, {q});
    state = ApplyFactoredDenseReference(state, rotation, {q});
  }
  const std::array<Eigen::MatrixXcd, 4> paulis{I, X, Y, Z};
  for (unsigned first = 0; first < 4; ++first) {
    for (unsigned second = 1; second < 4; ++second) {
      SCOPED_TRACE("axes=" + std::to_string(first) + "," + std::to_string(second));
      const Eigen::MatrixXcd pauli = Eigen::kroneckerProduct(paulis[first], paulis[second]).eval();
      for (const double phase : {0.0, 0.37}) {
        const double angle = .071 + .013 * (first + second);
        const Eigen::MatrixXcd rotation = std::polar(1.0, phase) *
            (std::cos(angle) * Eigen::MatrixXcd::Identity(4, 4) - imaginary * std::sin(angle) * pauli);
        const std::vector<std::uint64_t> targets =
            (first % 2 ? std::vector<std::uint64_t>{3, 0} : std::vector<std::uint64_t>{1, 3});
        simulator.Channel({rotation}, targets);
        state = ApplyFactoredDenseReference(state, rotation, targets);
      }
      ExpectFactoredDenseEqual(simulator, state);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Shared branch moments are invalidated across channels, frames and copies.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, SharedProbabilityMomentsMatchDenseBranches) {
  const std::complex<double> imaginary(0, 1);
  const Eigen::MatrixXcd h = (X + Z) / std::sqrt(2.0);
  const Eigen::MatrixXcd entangler = std::cos(.23) * Eigen::MatrixXcd::Identity(4, 4) -
      imaginary * std::sin(.23) * Eigen::kroneckerProduct(X, Y).eval();
  std::vector<Eigen::MatrixXcd> operators(4, Eigen::MatrixXcd::Zero(4, 4));
  for (unsigned column = 0; column < 4; ++column) {
    double total = 0;
    for (unsigned branch = 0; branch < 4; ++branch) {
      total += 1 + ((branch + 2 * column) % 5);
    }
    for (unsigned branch = 0; branch < 4; ++branch) {
      operators[branch](column, column) = std::sqrt((1 + ((branch + 2 * column) % 5)) / total);
    }
  }
  for (auto& op : operators) {
    op = entangler * op;
  }
  for (unsigned seed = 0; seed < 8; ++seed) {
    TestFrameFactoredProbe simulator(3, std::mt19937(seed));
    simulator.RegisterQubits({{0}, {1}, {2}});
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
    state[0] = 1;
    for (unsigned q = 0; q < 3; ++q) {
      const Eigen::MatrixXcd rotation = std::cos(.21 + .1 * q) * I - imaginary * std::sin(.21 + .1 * q) * Y;
      simulator.Channel({rotation}, {q});
      state = ApplyFactoredDenseReference(state, rotation, {q});
    }
    std::mt19937 referenceRng(seed);
    for (unsigned step = 0; step < 16; ++step) {
      SCOPED_TRACE("seed=" + std::to_string(seed) + " step=" + std::to_string(step));
      simulator.H({step % 3});
      state = ApplyFactoredDenseReference(state, h, {step % 3});
      const std::vector<std::uint64_t> targets =
          (step % 2 ? std::vector<std::uint64_t>{2, 0} : std::vector<std::uint64_t>{0, 2});
      double draw = std::generate_canonical<double, 53>(referenceRng);
      bool selected = false;
      for (const auto& op : operators) {
        const auto candidate = ApplyFactoredDenseReference(state, op, targets);
        const double probability = candidate.squaredNorm();
        if (draw < probability) {
          state = candidate / std::sqrt(probability);
          selected = true;
          break;
        }
        draw -= probability;
      }
      ASSERT_TRUE(selected);
      auto copy = simulator;
      simulator.Channel(operators, targets);
      copy.Channel(operators, targets);
      ExpectFactoredDenseEqual(simulator, state);
      ExpectFactoredDenseEqual(copy, state);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A local operator can promote several virtual axes in one allocation.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, MultiAxisPromotionPreservesDenseState) {
  TestFrameFactoredProbe simulator(4, std::mt19937(173));
  simulator.RegisterQubits({{0}, {1}, {2}, {3}});
  Eigen::VectorXcd state = Eigen::VectorXcd::Zero(16);
  state[0] = 1;
  const Eigen::MatrixXcd h = (X + Z) / std::sqrt(2.0);
  Eigen::MatrixXcd cnot = Eigen::MatrixXcd::Identity(4, 4);
  cnot(2, 2) = cnot(3, 3) = 0;
  cnot(2, 3) = cnot(3, 2) = 1;
  for (unsigned q = 0; q < 2; ++q) {
    simulator.H({q});
    simulator.CNOT({q, q + 2});
    state = ApplyFactoredDenseReference(state, h, {q});
    state = ApplyFactoredDenseReference(state, cnot, {q, q + 2});
  }
  ASSERT_EQ(simulator.GetNumActiveQubits(), 0U);
  Eigen::MatrixXcd raw(4, 4);
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      raw(i, j) = {std::sin(.31 + 1.7 * i + .83 * j), std::cos(.47 + .9 * i - 1.21 * j)};
    }
  }
  const Eigen::MatrixXcd unitary = raw.householderQr().householderQ();
  simulator.Channel({unitary}, {1, 0});
  state = ApplyFactoredDenseReference(state, unitary, {1, 0});
  EXPECT_EQ(simulator.GetNumActiveQubits(), 4U);
  ExpectFactoredDenseEqual(simulator, state);
  auto copy = simulator;
  simulator.RZ({0, 1, 2, 3});
  EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
  ExpectFactoredDenseEqual(copy, state);
  simulator.Channel({unitary}, {0, 3});
  Eigen::VectorXcd zero = Eigen::VectorXcd::Zero(16);
  zero[0] = 1;
  ExpectFactoredDenseEqual(simulator, ApplyFactoredDenseReference(zero, unitary, {0, 3}));
}

////////////////////////////////////////////////////////////
/// @brief Wide Pauli readouts and pair updates agree across reduction and parity boundaries.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, WidePairAndExpectationBoundariesMatchDense) {
  const std::complex<double> imaginary(0, 1);
  const Eigen::MatrixXcd h = (X + Z) / std::sqrt(2.0);
  for (const unsigned width : {5U, 6U, 7U, 8U, 9U, 10U}) {
    SCOPED_TRACE("width=" + std::to_string(width));
    TestFrameFactoredProbe simulator(width, std::mt19937(231));
    std::vector<QubitCoordinates> coordinates;
    for (unsigned q = 0; q < width; ++q) {
      coordinates.push_back({static_cast<std::uint16_t>(q)});
    }
    simulator.RegisterQubits(coordinates);
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(std::size_t{1} << width);
    state[0] = 1;
    for (unsigned q = 0; q < width; ++q) {
      const double angle = .17 + .013 * q;
      const Eigen::MatrixXcd rotation = std::cos(angle) * I - imaginary * std::sin(angle) * Y;
      simulator.Channel({rotation}, {q});
      state = ApplyFactoredDenseReference(state, rotation, {q});
    }
    ASSERT_EQ(simulator.GetNumActiveQubits(), width);
    for (unsigned q = 0; q + 1 < width; ++q) {
      simulator.CNOT({q, width - 1});
      state = ApplyFactoredDenseReference(state, CNOT_01, {q, width - 1});
    }
    // Cross 64-contribution and 256-entry boundaries with changing frame masks,
    // real/imaginary pair coefficients, and an overall complex scalar.
    for (unsigned step = 0; step < 12; ++step) {
      const unsigned first = step % width;
      const unsigned second = (first + width - 1) % width;
      const Eigen::MatrixXcd axis = Eigen::kroneckerProduct(step % 2 ? X : Y, Z).eval();
      const double angle = .11 + .007 * step;
      const Eigen::MatrixXcd rotation = std::exp(imaginary * (.03 * step)) *
          (std::cos(angle) * Eigen::MatrixXcd::Identity(4, 4) - imaginary * std::sin(angle) * axis);
      simulator.Channel({rotation}, {first, second});
      state = ApplyFactoredDenseReference(state, rotation, {first, second});
      simulator.H({second});
      state = ApplyFactoredDenseReference(state, h, {second});
    }
    for (unsigned pattern = 0; pattern < 3 * width + 32; ++pattern) {
      SCOPED_TRACE("pattern=" + std::to_string(pattern));
      PauliOperator observable{false, {}};
      Eigen::VectorXcd transformed = state;
      for (unsigned q = 0; q < width; ++q) {
        const unsigned axis =
            ((pattern < 3 * width) ? ((q == pattern / 3) ? pattern % 3 + 1 : 0)
                                   : ((pattern + 1) * (q + 3) + (pattern >> (q % 5))) % 4);
        if (!axis) {
          continue;
        }
        observable.second.emplace(coordinates[q], "IXYZ"[axis]);
        transformed = ApplyFactoredDenseReference(transformed, (axis == 1) ? X : (axis == 2) ? Y : Z, {q});
      }
      const double expected = (state.adjoint() * transformed)(0, 0).real();
      EXPECT_NEAR(simulator.PeekPauliExpectation(observable), expected, DENSE_REFERENCE_TOLERANCE);
    }
    EXPECT_NEAR(simulator.PeekPauliExpectation({false, {}}), 1.0, DENSE_REFERENCE_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Larger local expansions retain exact coherent fallback evolution.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, GeneralChannelFallbackMatchesDense) {
  Eigen::MatrixXcd raw(8, 8);
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      raw(i, j) = {std::sin(0.31 + 1.7 * i + 0.83 * j), std::cos(0.47 + 0.9 * i - 1.21 * j)};
    }
  }
  const Eigen::MatrixXcd basis = raw.householderQr().householderQ();
  Eigen::MatrixXcd a = Eigen::MatrixXcd::Zero(8, 8), b = a;
  for (int j = 0; j < 8; ++j) {
    a(j, j) = std::sqrt(0.1 + 0.1 * j);
    b(j, j) = std::sqrt(0.9 - 0.1 * j);
  }
  const std::vector<Eigen::MatrixXcd> operators = {basis * a, basis.adjoint() * b};
  TestFrameFactoredProbe simulator(3, std::mt19937(912));
  simulator.RegisterQubits({{0}, {1}, {2}});
  Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
  state[0] = 1;
  std::mt19937 referenceRng(912);
  for (unsigned step = 0; step < 12; ++step) {
    const std::vector<std::uint64_t> targets =
        (step % 2 ? std::vector<std::uint64_t>{2, 0, 1} : std::vector<std::uint64_t>{1, 2, 0});
    double draw = std::generate_canonical<double, 53>(referenceRng);
    bool selected = false;
    for (const auto& op : operators) {
      const auto candidate = ApplyFactoredDenseReference(state, op, targets);
      const double probability = candidate.squaredNorm();
      if (draw < probability) {
        state = candidate / std::sqrt(probability);
        selected = true;
        break;
      }
      draw -= probability;
    }
    ASSERT_TRUE(selected);
    simulator.Channel(operators, targets);
    ExpectFactoredDenseEqual(simulator, state);
  }
}

////////////////////////////////////////////////////////////
/// @brief Common physical Paulis do not promote otherwise dormant general-channel axes.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, GeneralCommonPauliRemainsInFrame) {
  const std::complex<double> imaginary(0, 1);
  Eigen::MatrixXcd diagonal = Eigen::MatrixXcd::Zero(4, 4);
  for (unsigned j = 0; j < 4; ++j) {
    diagonal(j, j) = std::exp(imaginary * (0.17 + 0.23 * j + 0.11 * j * j));
  }
  const Eigen::MatrixXcd operation = Eigen::kroneckerProduct(X, Y).eval() * diagonal;
  TestFrameFactoredProbe mixed(3, std::mt19937(0));
  mixed.RegisterQubits({{0}, {1}, {2}});
  mixed.Channel({std::sqrt(0.9) * Eigen::kroneckerProduct(X, Y).eval(), std::sqrt(0.1) * operation}, {2, 0});
  EXPECT_EQ(mixed.GetNumActiveQubits(), 0U);
  EXPECT_NEAR(mixed.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0, FRAME_EXPECTATION_TOLERANCE);
  EXPECT_NEAR(mixed.PeekPauliExpectation({false, {{{2}, 'Z'}}}), -1.0, FRAME_EXPECTATION_TOLERANCE);
  for (const bool active : {false, true}) {
    TestFrameFactoredProbe simulator(3);
    simulator.RegisterQubits({{0}, {1}, {2}});
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
    state[0] = 1;
    if (active) {
      const Eigen::MatrixXcd rotation = std::cos(0.29) * I - imaginary * std::sin(0.29) * Y;
      simulator.Channel({rotation}, {2});
      state = ApplyFactoredDenseReference(state, rotation, {2});
      simulator.CNOT({2, 0});
      state = ApplyFactoredDenseReference(state, CNOT_01, {2, 0});
    }
    for (unsigned step = 0; step < 8; ++step) {
      simulator.Channel({operation}, {2, 0});
      state = ApplyFactoredDenseReference(state, operation, {2, 0});
      ExpectFactoredDenseEqual(simulator, state);
      EXPECT_EQ(simulator.GetNumActiveQubits(), active ? 1U : 0U);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Inverse-S basis changes preserve signed projections without logical gate rewrites.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, InternalInversePhaseProjectionMatchesDense) {
  const std::complex<double> imaginary(0, 1);
  const Eigen::MatrixXcd h = (X + Z) / std::sqrt(2.0);
  const Eigen::MatrixXcd s = (I + Z) * 0.5 + imaginary * (I - Z) * 0.5;
  for (const int turns : {1, 3}) {
    for (const std::int8_t outcome : {-1, 1}) {
      TestFrameFactoredProbe simulator(3, std::mt19937(18));
      simulator.RegisterQubits({{0}, {1}, {2}});
      Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
      state[0] = 1;
      for (unsigned q = 0; q < 3; ++q) {
        const Eigen::MatrixXcd rotation = std::cos(0.23 + 0.1 * q) * I - imaginary * std::sin(0.23 + 0.1 * q) * Y;
        simulator.Channel({rotation}, {q});
        state = ApplyFactoredDenseReference(state, rotation, {q});
      }
      for (int repeat = 0; repeat < turns; ++repeat) {
        simulator.S({0});
        state = ApplyFactoredDenseReference(state, s, {0});
      }
      simulator.H({0});
      state = ApplyFactoredDenseReference(state, h, {0});
      simulator.BeginPostselectedMeasurements({{{0}, outcome}});
      simulator.MZ({0});
      const double probability = simulator.EndPostselectedMeasurements();
      for (Eigen::Index i = 0; i < state.size(); ++i) {
        if (bool(i & 1) != (outcome < 0)) {
          state[i] = 0;
        }
      }
      EXPECT_NEAR(probability, state.squaredNorm(), NORMALIZATION_TOLERANCE);
      state.normalize();
      ExpectFactoredDenseEqual(simulator, state);
      EXPECT_EQ(simulator.GetNumActiveQubits(), 2U);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Coherent non-Clifford rotations survive entanglement, all-axis resets and contraction.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, CoherentEvolutionAndMeasurementContract) {
  TestFrameFactoredProbe simulator(3, std::mt19937(31));
  simulator.RegisterQubits({{0}, {1}, {2}});
  Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
  state[0] = 1;
  const std::complex<double> imaginary(0, 1);
  for (unsigned round = 0; round < 12; ++round) {
    const double angle = 0.13 + round * 0.019;
    const Eigen::MatrixXcd rotation = std::cos(angle) * I - imaginary * std::sin(angle) * Y;
    simulator.Channel({rotation}, {0});
    state = Eigen::kroneckerProduct(Eigen::MatrixXcd::Identity(4, 4), rotation).eval() * state;
    simulator.CNOT({0, 2});
    for (unsigned i = 0; i < 8; ++i) {
      if ((i & 1) && !(i & 4)) {
        std::swap(state[i], state[i | 4]);
      }
    }
    simulator.S({1});
    for (unsigned i = 0; i < 8; ++i) {
      if (i & 2) {
        state[i] *= imaginary;
      }
    }
    ExpectFactoredDenseEqual(simulator, state);
  }
  EXPECT_LE(simulator.GetNumActiveQubits(), 3U);
  simulator.RX({0});
  simulator.RY({1});
  simulator.RZ({2});
  EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
  EXPECT_NEAR(simulator.PeekPauliExpectation({false, {{{0}, 'X'}, {{1}, 'Y'}, {{2}, 'Z'}}}), 1, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief General complex Kraus trajectories match an independent dense branch calculation.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, GeneralKrausTrajectoriesPreserveInterference) {
  const double gamma = 0.37;
  Eigen::MatrixXcd k0 = Eigen::MatrixXcd::Zero(2, 2), k1 = k0;
  k0(0, 0) = 1;
  k0(1, 1) = std::sqrt(1 - gamma);
  k1(0, 1) = std::sqrt(gamma);
  const Eigen::MatrixXcd rotation = std::cos(0.23) * I + std::complex<double>(0, -std::sin(0.23)) * X;
  const std::vector<Eigen::MatrixXcd> operators = {rotation * k0, rotation * k1};
  for (unsigned seed = 0; seed < 64; ++seed) {
    TestFrameFactoredProbe simulator(3, std::mt19937(seed));
    simulator.RegisterQubits({{0}, {1}, {2}});
    simulator.H({0});
    simulator.CNOT({0, 2});
    simulator.S({0});
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
    state[0] = std::sqrt(0.5);
    state[5] = std::complex<double>(0, std::sqrt(0.5));
    std::mt19937 referenceRng(seed);
    for (unsigned step = 0; step < 5; ++step) {
      double draw = std::generate_canonical<double, 53>(referenceRng);
      for (const auto& op : operators) {
        const Eigen::VectorXcd candidate = Eigen::kroneckerProduct(Eigen::MatrixXcd::Identity(4, 4), op).eval() * state;
        const double probability = candidate.squaredNorm();
        if (draw < probability) {
          state = candidate / std::sqrt(probability);
          break;
        }
        draw -= probability;
      }
      simulator.Channel(operators, {0});
      ExpectFactoredDenseEqual(simulator, state);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Two-term branches preserve phases, dormant support and seeded dense trajectories.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, TwoTermKrausBranchesMatchDenseTrajectories) {
  const std::complex<double> imaginary(0, 1);
  Eigen::MatrixXcd k0 = Eigen::MatrixXcd::Zero(2, 2), k1 = k0;
  k0(0, 0) = 1;
  k0(1, 1) = std::sqrt(0.63);
  k1(0, 1) = std::sqrt(0.37);
  const Eigen::MatrixXcd h = (X + Z) / std::sqrt(2.0);
  const Eigen::MatrixXcd s = (I + Z) * 0.5 + imaginary * (I - Z) * 0.5;
  for (unsigned seed = 0; seed < 48; ++seed) {
    TestFrameFactoredProbe simulator(3, std::mt19937(seed));
    simulator.RegisterQubits({{0}, {1}, {2}});
    simulator.H({0});
    simulator.CNOT({0, 2});
    simulator.S({2});
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
    state[0] = std::sqrt(0.5);
    state[5] = imaginary * std::sqrt(0.5);
    std::mt19937 referenceRng(seed);
    for (unsigned step = 0; step < 8; ++step) {
      const Eigen::MatrixXcd basis = ((step % 3 == 0) ? Eigen::MatrixXcd(I) : (step % 3 == 1) ? h : (s * h).eval());
      const Eigen::MatrixXcd left = ((step % 4 == 0) ? I : (step % 4 == 1) ? X : (step % 4 == 2) ? Y : Z);
      const std::vector<Eigen::MatrixXcd> operators = {
          left * basis * k0 * basis.adjoint(), Eigen::MatrixXcd::Zero(2, 2), left * basis * k1 * basis.adjoint()};
      const std::uint64_t target = (step % 2 ? 2 : 0);
      double draw = std::generate_canonical<double, 53>(referenceRng);
      bool selected = false;
      for (const auto& op : operators) {
        const Eigen::MatrixXcd full =
            ((target == 0) ? Eigen::kroneckerProduct(Eigen::MatrixXcd::Identity(4, 4), op).eval()
                           : Eigen::kroneckerProduct(op, Eigen::MatrixXcd::Identity(4, 4)).eval());
        const Eigen::VectorXcd candidate = full * state;
        const double probability = candidate.squaredNorm();
        if (draw < probability) {
          state = candidate / std::sqrt(probability);
          selected = true;
          break;
        }
        draw -= probability;
      }
      ASSERT_TRUE(selected);
      simulator.Channel(operators, {target});
      SCOPED_TRACE("seed=" + std::to_string(seed) + " step=" + std::to_string(step));
      ExpectFactoredDenseEqual(simulator, state);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Destructive two-term cancellation retains valid zero and tiny branch handling.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, TwoTermCancellationAndNearZeroBranches) {
  for (const double amplitude : {0.0, 1e-12, 1e-7, 0.2}) {
    Eigen::MatrixXcd k0 = Eigen::MatrixXcd::Identity(2, 2), k1 = Eigen::MatrixXcd::Zero(2, 2);
    k0(0, 0) = amplitude;
    k1(1, 0) = std::sqrt(1 - amplitude * amplitude);
    for (unsigned seed = 0; seed < 32; ++seed) {
      TestFrameFactoredProbe simulator(3, std::mt19937(seed));
      simulator.RegisterQubits({{0}, {1}, {2}});
      std::mt19937 referenceRng(seed);
      const bool first = (std::generate_canonical<double, 53>(referenceRng) < amplitude * amplitude);
      simulator.Channel({k0, k1}, {0});
      Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
      state[first ? 0 : 1] = 1;
      ExpectFactoredDenseEqual(simulator, state);
      EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Anticommuting two-target terms preserve imaginary product phases and tensor order.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, TwoTargetPauliPairBranchesMatchDense) {
  const Eigen::MatrixXcd p = Eigen::kroneckerProduct(Y, X).eval();
  const Eigen::MatrixXcd q = Eigen::kroneckerProduct(Z, I).eval();
  const auto phase = std::polar(1.0, 0.37);
  const std::vector<Eigen::MatrixXcd> operators = {(p + phase * q) * 0.5, (p - phase * q) * 0.5};
  for (unsigned seed = 0; seed < 48; ++seed) {
    TestFrameFactoredProbe simulator(3, std::mt19937(seed));
    simulator.RegisterQubits({{0}, {1}, {2}});
    simulator.H({0});
    simulator.CNOT({0, 1, 1, 2});
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
    state[0] = state[7] = std::sqrt(0.5);
    std::mt19937 referenceRng(seed);
    for (unsigned step = 0; step < 4; ++step) {
      const std::vector<std::uint64_t> targets =
          (step % 2 ? std::vector<std::uint64_t>{0, 2} : std::vector<std::uint64_t>{2, 0});
      double draw = std::generate_canonical<double, 53>(referenceRng);
      bool selected = false;
      for (const auto& op : operators) {
        Eigen::MatrixXcd full = Eigen::MatrixXcd::Zero(8, 8);
        for (unsigned input = 0; input < 8; ++input) {
          const unsigned column = (((input >> targets[0]) & 1) << 1) | ((input >> targets[1]) & 1);
          for (unsigned row = 0; row < 4; ++row) {
            const unsigned output = (input & ~5U) | (((row >> 1) & 1) << targets[0]) | ((row & 1) << targets[1]);
            full(output, input) = op(row, column);
          }
        }
        const Eigen::VectorXcd candidate = full * state;
        const double probability = candidate.squaredNorm();
        if (draw < probability) {
          state = candidate / std::sqrt(probability);
          selected = true;
          break;
        }
        draw -= probability;
      }
      ASSERT_TRUE(selected);
      simulator.Channel(operators, targets);
      SCOPED_TRACE("seed=" + std::to_string(seed) + " step=" + std::to_string(step));
      ExpectFactoredDenseEqual(simulator, state);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Wide coherent vectors remain normalized after conditioning on a rare branch.
///
/// The analytical product state avoids a large dense reference. A small selected
/// probability amplifies any mismatch between the expectation-derived Born
/// probability and surviving mass; the following dormant measurement must stay valid.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, WideVectorConditioningPreservesNormalization) {
  constexpr unsigned width = 18;
  constexpr double rareAngle = 1e-4;
  for (const double angle : {0.33, rareAngle}) {
    TestFrameFactoredProbe simulator(width + 1, std::mt19937(600001));
    for (unsigned q = 0; q <= width; ++q) {
      simulator.RegisterQubits({{static_cast<std::uint16_t>(q)}});
    }
    for (unsigned q = 0; q < width; ++q) {
      const double rotationAngle = ((q == 0) ? angle : 0.731 + q * 0.0007);
      const Eigen::MatrixXcd rotation =
          std::cos(rotationAngle) * I - std::complex<double>(0, std::sin(rotationAngle)) * Y;
      simulator.Channel({rotation}, {q});
    }
    ASSERT_EQ(simulator.GetNumActiveQubits(), width);
    EXPECT_NEAR(simulator.PeekPauliExpectation({false, {}}), 1.0, NORMALIZATION_TOLERANCE);
    simulator.BeginPostselectedMeasurements({{{0}, -1}});
    const auto measured = simulator.MZ({0});
    ASSERT_EQ(measured.size(), 1U);
    EXPECT_LT(measured.front(), 0);
    EXPECT_NEAR(simulator.EndPostselectedMeasurements(), std::pow(std::sin(angle), 2), NORMALIZATION_TOLERANCE);
    EXPECT_NEAR(simulator.PeekPauliExpectation({false, {}}), 1.0, NORMALIZATION_TOLERANCE);
    EXPECT_NEAR(simulator.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0, NORMALIZATION_TOLERANCE);
    EXPECT_NO_THROW(simulator.MZ({width}));
    EXPECT_EQ(simulator.GetNumActiveQubits(), width - 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Large stabilizer registers and repeated reset cycles do not grow a physical vector.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, LargeRegisterAndRepeatedContraction) {
  TestFrameFactoredProbe simulator(512, std::mt19937(13));
  for (std::uint64_t q = 0; q < 512; ++q) {
    simulator.H({q});
  }
  for (std::uint64_t q = 1; q < 512; ++q) {
    simulator.CNOT({q - 1, q});
  }
  EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
  const Eigen::MatrixXcd rotation = std::cos(0.19) * I + std::complex<double>(0, -std::sin(0.19)) * Z;
  for (unsigned repeat = 0; repeat < 16; ++repeat) {
    simulator.Channel({rotation}, {511});
    EXPECT_LE(simulator.GetNumActiveQubits(), 1U);
    simulator.RZ({511});
    EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
    simulator.H({511});
  }

  // Rejected jump branches must not activate every site of a large Greenberger-Horne-Zeilinger (GHZ) register.
  TestFrameFactoredProbe ghz(128, std::mt19937(23));
  ghz.H({0});
  for (std::uint64_t q = 1; q < 128; ++q) {
    ghz.CNOT({q - 1, q});
  }
  Eigen::MatrixXcd k0 = Eigen::MatrixXcd::Zero(2, 2), k1 = k0;
  k0(0, 0) = 1;
  k0(1, 1) = std::sqrt(0.99);
  k1(0, 1) = 0.1;
  for (std::uint64_t q = 0; q < 128; ++q) {
    ghz.Channel({k0, k1}, {q});
    ASSERT_LE(ghz.GetNumActiveQubits(), 2U);
  }
}

////////////////////////////////////////////////////////////
/// @brief Non-Clifford branch probabilities and conditional states agree with Born's rule.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, NonCliffordConditionalReadout) {
  TestFrameFactoredProbe initial(3, std::mt19937(17));
  initial.RegisterQubits({{0}, {1}, {2}});
  const double angle = 0.31;
  const Eigen::MatrixXcd rotation = std::cos(angle) * I - std::complex<double>(0, std::sin(angle)) * Y;
  initial.Channel({rotation}, {0});
  initial.CNOT({0, 2});
  for (const std::int8_t outcome : {1, -1}) {
    auto simulator = initial;
    simulator.BeginConditionedMeasurements({outcome});
    simulator.MZ({2});
    const auto records = simulator.EndConditionedMeasurements();
    ASSERT_EQ(records.size(), 1U);
    EXPECT_NEAR(records.front().plusProbability, std::pow(std::cos(angle), 2), ROUNDING_TOLERANCE);
    EXPECT_EQ(records.front().measurementEigenvalue, outcome);
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
    state[(outcome == 1) ? 0 : 5] = 1;
    ExpectFactoredDenseEqual(simulator, state);
    simulator.RZ({0, 1, 2});
    EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
  }
}

////////////////////////////////////////////////////////////
/// @brief Asymmetric nonadjacent two-qubit coherent matrices retain canonical tensor ordering.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, GeneralTwoQubitCoherentMatrix) {
  TestFrameFactoredProbe simulator(3, std::mt19937(7));
  simulator.RegisterQubits({{0}, {1}, {2}});
  Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
  state[0] = 1;
  const Eigen::MatrixXcd generator = Eigen::kroneckerProduct(X, Y).eval();
  const Eigen::MatrixXcd rotation =
      std::cos(0.27) * Eigen::MatrixXcd::Identity(4, 4) + std::complex<double>(0, -std::sin(0.27)) * generator;
  for (unsigned round = 0; round < 8; ++round) {
    const std::vector<std::uint64_t> targets =
        (round % 2 ? std::vector<std::uint64_t>{0, 2} : std::vector<std::uint64_t>{2, 0});
    Eigen::VectorXcd next = Eigen::VectorXcd::Zero(8);
    for (unsigned b = 0; b < 8; ++b) {
      const unsigned column = (((b >> targets[0]) & 1) << 1) | ((b >> targets[1]) & 1);
      for (unsigned row = 0; row < 4; ++row) {
        const unsigned output = (b & 2) | (((row >> 1) & 1) << targets[0]) | ((row & 1) << targets[1]);
        next[output] += rotation(row, column) * state[b];
      }
    }
    state = next;
    simulator.Channel({rotation}, targets);
    ExpectFactoredDenseEqual(simulator, state);
  }
}

////////////////////////////////////////////////////////////
/// @brief Cached exact Clifford matrices remain dormant; nearby rotations are not snapped.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, ExactCliffordChannelsAndNearCliffordRotations) {
  TestFrameFactoredProbe simulator(3, std::mt19937(8));
  simulator.RegisterQubits({{0}, {1}, {2}});
  Eigen::VectorXcd state = Eigen::VectorXcd::Zero(8);
  state[0] = 1;
  for (const Eigen::MatrixXcd& gate : std::vector<Eigen::MatrixXcd>{H, S, V, W, X, Y, Z, H * S, S * H}) {
    simulator.Channel({gate}, {0});
    state = Eigen::kroneckerProduct(Eigen::MatrixXcd::Identity(4, 4), gate).eval() * state;
    EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
    ExpectFactoredDenseEqual(simulator, state);
    simulator.Channel({CNOT_01}, {0, 2});
    for (unsigned i = 0; i < 8; ++i) {
      if ((i & 1) && !(i & 4)) {
        std::swap(state[i], state[i | 4]);
      }
    }
    EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
    ExpectFactoredDenseEqual(simulator, state);
  }
  TestFrameFactoredProbe near(1);
  near.RegisterQubits({{0}});
  const double angle = 1e-12;
  near.Channel({std::cos(angle) * I - std::complex<double>(0, std::sin(angle)) * X}, {0});
  EXPECT_EQ(near.GetNumActiveQubits(), 1U);
  EXPECT_NEAR(
      near.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -std::sin(2 * angle), SMALL_ROTATION_EXPECTATION_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Reset Kraus channels contract their known output without recording internal measurements.
////////////////////////////////////////////////////////////
TEST(FrameFactoredStateVectorTest, ResetChannelsContractWithoutMeasurementSideEffects) {
  const std::vector<std::vector<Eigen::MatrixXcd>> channels = {
      RESET_X_PLUS, RESET_X_MINUS, RESET_Y_PLUS, RESET_Y_MINUS, RESET_Z_PLUS, RESET_Z_MINUS};
  for (std::size_t index = 0; index < channels.size(); ++index) {
    for (unsigned seed = 0; seed < 16; ++seed) {
      TestFrameFactoredProbe simulator(64, std::mt19937(seed));
      simulator.RegisterQubits({{0}});
      const Eigen::MatrixXcd rotation = std::cos(0.31) * I - std::complex<double>(0, std::sin(0.31)) * Y;
      simulator.Channel({rotation}, {0});
      simulator.BeginConditionedMeasurements();
      simulator.Channel(channels[index], {0});
      EXPECT_TRUE(simulator.EndConditionedMeasurements().empty());
      EXPECT_EQ(simulator.GetNumActiveQubits(), 0U);
      EXPECT_NEAR(
          simulator.PeekPauliExpectation({false, {{{0}, "XYZ"[index / 2]}}}), index % 2 ? -1 : 1, ROUNDING_TOLERANCE);

      // A reset must also preserve the conditional state of an entangled partner.
      TestFrameFactoredProbe entangled(3, std::mt19937(seed));
      entangled.RegisterQubits({{0}, {1}, {2}});
      entangled.Channel({rotation}, {0});
      entangled.CNOT({0, 2});
      Eigen::VectorXcd reference = Eigen::VectorXcd::Zero(8);
      reference[0] = std::cos(0.31);
      reference[5] = std::sin(0.31);
      std::mt19937 referenceRng(seed);
      double draw = std::generate_canonical<double, 53>(referenceRng);
      for (const auto& op : channels[index]) {
        const Eigen::VectorXcd candidate =
            Eigen::kroneckerProduct(op, Eigen::MatrixXcd::Identity(4, 4)).eval() * reference;
        const double probability = candidate.squaredNorm();
        if (draw < probability) {
          reference = candidate / std::sqrt(probability);
          break;
        }
        draw -= probability;
      }
      entangled.Channel(channels[index], {2});
      ExpectFactoredDenseEqual(entangled, reference);
    }
  }
}

////////////////////////////////////////////////////////////
/// @class TestSimulatorPreparedNoneProbe
/// @brief Exposes prepared ownership and initialized state for direct-encoding checks.
////////////////////////////////////////////////////////////
class TestSimulatorPreparedNoneProbe : public None {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Uses the direct-encoding constructor.
    ///
    /// @copydetails None::None
    ////////////////////////////////////////////////////////////
    using None::None;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the first prepared batch for the requested initialization.
    ///
    /// @param initialization Initialization key.
    /// @return Shared immutable executable.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const SimulatorBase::PreparedCircuit> FirstBatch(const PauliEigenstate& initialization) const {
      return preparedEncodedCircuits.at(initialization)->batches.front();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies the initialized state for independent readable/prepared comparison.
    ///
    /// @param initialization Initialization key.
    /// @return Independent mutable simulator.
    ////////////////////////////////////////////////////////////
    Simulator InitialState(const PauliEigenstate& initialization) const {
      return encodedIdealInitalizationStates.at(initialization);
    }
};

////////////////////////////////////////////////////////////
/// @brief Compares the complete three-qubit Pauli basis and measurement bookkeeping.
///
/// @param first Simulator with registered coordinates {0}, {1}, and {2}.
/// @param second Second simulator with the same coordinate mapping.
////////////////////////////////////////////////////////////
static void TestSimulatorExpectPreparedStateEqual(const SimulatorBase& first, const SimulatorBase& second) {
  for (unsigned word = 0; word < 64; ++word) {
    PauliOperator pauli{false, {}};
    unsigned remaining = word;
    for (std::uint16_t q = 0; q < 3; ++q) {
      const char axis = "IXYZ"[remaining % 4];
      remaining /= 4;
      if (axis != 'I') {
        pauli.second.emplace(QubitCoordinates{q}, axis);
      }
    }
    EXPECT_NEAR(first.PeekPauliExpectation(pauli), second.PeekPauliExpectation(pauli), ACCUMULATED_ROUNDING_TOLERANCE);
  }
  EXPECT_EQ(first.GetCycleIndex(), second.GetCycleIndex());
  EXPECT_EQ(first.GetMeasurementRegister(), second.GetMeasurementRegister());
}

////////////////////////////////////////////////////////////
/// @brief Prepared gates, generic resets, and measurements match readable execution on all backends.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, PreparedCircuitsMatchCompletePauliBasisForEveryBackend) {
  const std::vector<std::string> gates = {"I",  "H",   "S",   "St",  "SqrtX", "SqrtXt", "X",   "Y",  "Z",  "V",
                                          "W",  "HX",  "HY",  "HZ",  "VX",    "VY",     "VZ",  "WX", "WY", "WZ",
                                          "HW", "HWX", "HWY", "HWZ", "HV",    "HVX",    "HVY", "HVZ"};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator readable(backend, 3);
    Simulator prepared(backend, 3);
    readable().RegisterQubits({{0}, {1}, {2}});
    prepared().RegisterQubits({{0}, {1}, {2}});
    const CircuitLayout initial = {{{"H", {{0}, {2}}}}, {{"CNOT", {{0}, {1}}}}, {{"S", {{1}}}}};
    readable().Evolve(initial);
    prepared().Evolve(initial);
    for (const auto& gate : gates) {
      SCOPED_TRACE(gate);
      const CircuitLayout layout = {{{gate, {{2}, {0}, {0}, {1}}}}};
      const auto executable = prepared().PrepareCircuit(layout);
      readable().Evolve(layout);
      prepared().Evolve(*executable);
      TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    }
    for (const std::string gate : {"CNOT", "CX", "CY", "CZ", "XCY", "SWAP"}) {
      SCOPED_TRACE(gate);
      const CircuitLayout layout = {{{gate, {{0}, {1}, {1}, {2}, {2}, {0}, {2}, {0}}}}};
      readable().Evolve(layout);
      prepared().Evolve(*prepared().PrepareCircuit(layout));
      TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    }
    const CircuitLayout readout = {
        {{"RGHZ2", {{0}, {1}}}},
        {{"MZ", {{0}, {1}}}},
        {{"RX", {{0}, {2}}}},
        {{"MY", {{0}, {1}, {2}}}},
        {{"R_Y", {{0}, {1}}}},
        {{"MX", {{0}, {1}}}},
        {{"R_X", {{1}, {2}}}},
        {{"R_Z", {{0}, {2}}}}};
    readable().BeginConditionedMeasurements(std::vector<std::int8_t>(64, -1));
    prepared().BeginConditionedMeasurements(std::vector<std::int8_t>(64, -1));
    readable().Evolve(readout);
    prepared().Evolve(*prepared().PrepareCircuit(readout));
    const auto a = readable().EndConditionedMeasurements();
    const auto b = prepared().EndConditionedMeasurements();
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].measurementEigenvalue, b[i].measurementEigenvalue);
      EXPECT_NEAR(a[i].plusProbability, b[i].plusProbability, ROUNDING_TOLERANCE);
      EXPECT_NEAR(a[i].minusProbability, b[i].minusProbability, ROUNDING_TOLERANCE);
      EXPECT_EQ(a[i].branchDecisionIndex, b[i].branchDecisionIndex);
      EXPECT_EQ(a[i].resetMeasurement, b[i].resetMeasurement);
    }
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
  }
}

////////////////////////////////////////////////////////////
/// @brief Prepared layouts retain interleaving, source independence, and RNG state during preparation.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, PreparedCircuitLifetimeInterleavingAndRandomness) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator readable(backend, 3);
    readable().RegisterQubits({{0}, {1}, {2}});
    Simulator prepared = readable;
    std::shared_ptr<const SimulatorBase::PreparedCircuit> executable;
    {
      const std::vector<CircuitLayout> layouts = {
          {{{"H", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}}, {{{"Z", {{0}}}}}, CircuitLayout{}};
      executable = prepared().PrepareCircuit(layouts);
      TestSimulatorExpectPreparedStateEqual(readable(), prepared());
      readable().Evolve(layouts);
    }
    prepared().Evolve(*executable);
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    EXPECT_NEAR(prepared().PeekPauliExpectation(PauliOperator{false, {{{0}, 'Z'}}}), -1.0, ROUNDING_TOLERANCE);
    const CircuitLayout random = {{{"RX", {{0}}}}, {{"MZ", {{0}}}}};
    prepared = readable;
    (void)prepared().PrepareCircuit(random);
    {
      Simulator compiler = prepared;
      executable = compiler().PrepareCircuit(random);
    }
    for (unsigned i = 0; i < 64; ++i) {
      readable().Evolve(random);
      prepared().Evolve(*executable);
      EXPECT_EQ(readable().GetMeasurementRegister(), prepared().GetMeasurementRegister());
    }
    prepared().Evolve(*prepared().PrepareCircuit(CircuitLayout{}));
    prepared().Evolve(*prepared().PrepareCircuit(std::vector<CircuitLayout>{}));
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
  }
}

////////////////////////////////////////////////////////////
/// @brief Rejects incompatible execution mappings and invalid preparation targets.
///
/// Unsupported labels retain ordinary execution-time validation.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, PreparedCircuitRejectsIncompatibleMappingsAndTargets) {
  Simulator compiler("StabilizerState", 3);
  compiler().RegisterQubits({{0}, {1}});
  const CircuitLayout layout = {{{"X", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
  const auto circuit = compiler().PrepareCircuit(layout);
  Simulator reversed("StabilizerState", 3);
  reversed().RegisterQubits({{1}, {0}});
  EXPECT_THROW(reversed().Evolve(*circuit), std::invalid_argument);
  EXPECT_EQ(reversed().GetCycleIndex(), 0U);
  EXPECT_EQ(reversed().PeekPauliExpectation(PauliOperator{false, {{{0}, 'Z'}}}), 1.0);
  for (const std::string backend : {"StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    Simulator other(backend, 3);
    other().RegisterQubits({{0}, {1}});
    EXPECT_THROW(other().Evolve(*circuit), std::invalid_argument);
    EXPECT_EQ(other().GetCycleIndex(), 0U);
  }
  EXPECT_THROW(compiler().PrepareCircuit(CircuitLayout{{{"H", {{2}}}}}), std::invalid_argument);
  EXPECT_THROW(compiler().PrepareCircuit(CircuitLayout{{{"CX", {{0}, {1}, {0}}}}}), std::invalid_argument);
  EXPECT_THROW(compiler().PrepareCircuit(CircuitLayout{{{"CX", {{0}, {0}}}}}), std::invalid_argument);
  compiler().RegisterQubits({{2}});
  EXPECT_NO_THROW(compiler().Evolve(*circuit));
  EXPECT_THROW(compiler().RegisterQubits({{3}, {4}}), std::invalid_argument);
  const auto invalid = compiler().PrepareCircuit(CircuitLayout{{{"InvalidGate", {{0}}}}});
  EXPECT_THROW(compiler().Evolve(*invalid), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Encoding copies share prepared storage and reinitialization replaces only the owner's data.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, EncodingCopiesSharePreparedCircuitsAndReinitializeIndependently) {
  const PauliEigenstate initialization = {{{0}, {'Z', true}}, {{1}, {'Z', true}}, {{2}, {'Z', true}}};
  const CircuitConfigurationMap observables = {{initialization, {{PauliOperator{}, "PreparedNone"}}}};
  Noise noise("Unitary(X)[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    TestSimulatorPreparedNoneProbe encoding("");
    const CircuitLayout body = {{{"H", {{0}, {2}}}}, {{"CNOT", {{0}, {1}}}}, {{"S", {{1}}}}};
    encoding.Initialize({{"PreparedNone", body}}, observables, noise, false, false, backend);
    TestSimulatorPreparedNoneProbe copied = encoding;
    const auto oldBatch = encoding.FirstBatch(initialization);
    EXPECT_EQ(oldBatch.get(), copied.FirstBatch(initialization).get());
    Simulator readable = encoding.InitialState(initialization);
    Simulator prepared = readable;
    readable().Evolve(encoding.GetEncodedCircuit().front());
    prepared().Evolve(*oldBatch);
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    encoding.Initialize(
        {{"PreparedNone", CircuitLayout{{{"X", {{0}, {1}, {2}}}}}}}, observables, noise, false, false, backend);
    EXPECT_NE(oldBatch.get(), encoding.FirstBatch(initialization).get());
    EXPECT_EQ(oldBatch.get(), copied.FirstBatch(initialization).get());
    Simulator independent = copied.InitialState(initialization);
    independent().Evolve(*oldBatch);
    TestSimulatorExpectPreparedStateEqual(readable(), independent());
  }
}

////////////////////////////////////////////////////////////
/// @brief Prepared encoding execution preserves noiseless fidelity with ideal or explicit preparation/readout.
///
/// Exercises direct and Clifford Noise Reduction (CliNR) execution on all backends, and Steane execution
/// on the stabilizer backend, without allocating a large density-matrix register.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, EncodingRunsPreserveIdealAndNoisyInitializationReadout) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    for (const std::string scheme : {"None", "CliNR(1|1)", "SteaneCode(1|1)"}) {
      if (scheme == "SteaneCode(1|1)" && backend != "StabilizerState") {
        continue;
      }
      for (const bool noisy : {false, true}) {
        SCOPED_TRACE(backend + "/" + scheme + (noisy ? "/explicit" : "/ideal"));
        const std::string circuitId = (noisy ? "PreparedEncodingExplicit_n1" : "PreparedEncodingIdeal_n1");
        CircuitLayout layout = {{{"H", {{0}}}}, {{"H", {{0}}}}};
        if (noisy) {
          layout.insert(layout.begin(), {{"RZ", {{0}}}});
          layout.push_back({{"MZ", {{0}}}});
        }
        Noise noise("Unitary(Z)[GateLevel]", {0.0, 0.0, 1});
        Encoding encoding(scheme);
        const PauliEigenstate initialization = {{{0}, {'Z', true}}};
        encoding().Initialize(
            {{circuitId, layout}},
            {{initialization, {{PauliOperator{false, {}}, circuitId}}}},
            noise,
            noisy,
            noisy,
            backend);
        noise.localization().Initialize(encoding, noise);
        noise.localization().UpdateNoiseParameter(0.0, 0);
        Decoding decoding({NATIVE_DECODER_IDENTIFIER});
        const auto result = encoding().Run(noise, decoding, backend);
        ASSERT_EQ(result.acceptedTrials.size(), 1U);
        const auto& trials = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
        ASSERT_EQ(trials.size(), 1U);
        const auto& trial = trials.at(circuitId).at(0);
        EXPECT_NEAR(trial.trialExpectation, 1.0, ROUNDING_TOLERANCE);
        EXPECT_NEAR(trial.configurationAcceptanceProbability, 1.0, ROUNDING_TOLERANCE);
        EXPECT_TRUE(result.rejectedConfigurations.empty());
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Groups the simulator tests; holds no state.
////////////////////////////////////////////////////////////
class SimulatorTest : public ::testing::Test {};

////////////////////////////////////////////////////////////
/// @brief Builds a positive Pauli on qubit {0}.
///
/// @param basis Pauli basis.
/// @return Operator in the requested basis.
////////////////////////////////////////////////////////////
static PauliOperator TestSimulatorSingleQubitPauli(const char basis) {
  return PauliOperator{false, {{{0}, basis}}};
}

////////////////////////////////////////////////////////////
/// @brief Prepares balanced reset-basis outcomes from an initially all-zero register.
///
/// @param simulator Simulator used for the test operation.
/// @param resetOperation Reset primitive whose measurement basis is tested.
////////////////////////////////////////////////////////////
static void TestSimulatorPrepareStateRandomInResetBasis(SimulatorBase& simulator, const std::string& resetOperation) {
  if (resetOperation == "RZ" || resetOperation == "R_Z") {
    simulator.ApplyInstructionCycle({{"H", {{0}}}});
  }
}

////////////////////////////////////////////////////////////
/// @brief Samples repeated random Z measurements from freshly prepared @f$|+\rangle@f$ states.
///
/// Each iteration first resets the qubit to @f$|0\rangle@f$. The reset is deterministic after
/// the preceding Z measurement, so only the subsequent random Z measurement consumes the
/// backend's measurement RNG after the first iteration. The initial reset may
/// also consume randomness if the supplied state is not a Z eigenstate.
///
/// @param simulator One-qubit simulator reset and measured repeatedly.
/// @param sampleCount Number of balanced Z measurements to collect.
/// @return Measurement bits: true denotes eigenvalue -1, false denotes +1.
////////////////////////////////////////////////////////////
static std::vector<bool> TestSimulatorSamplePlusStateMeasurementSequence(
    Simulator& simulator,
    const std::size_t sampleCount) {
  std::vector<bool> measuredOneOutcomes;
  measuredOneOutcomes.reserve(sampleCount);
  for (std::size_t sample = 0; sample < sampleCount; ++sample) {
    simulator().RZ({0});
    simulator().H({0});
    measuredOneOutcomes.push_back(simulator().MZ({0}).at(0) < 0);
  }
  return measuredOneOutcomes;
}

////////////////////////////////////////////////////////////
/// @brief Ordinary and recording-only GHZ readout preserve conditional probabilities and collapsed states.
///
/// A repeated readout call exercises deterministic measurement after collapse. A forced-branch
/// execution supplies an independent state comparison for each sampled outcome.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, UnforcedMeasurementsMatchForcedBranchStates) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    for (const char axis : {'X', 'Y', 'Z'}) {
      SCOPED_TRACE(backend + " " + axis);
      Simulator initial(backend, 3);
      CircuitLayout preparation = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"CNOT", {{1}, {2}}}}};
      if (axis != 'Z') {
        preparation.push_back({{"H", {{0}, {1}, {2}}}});
      }
      if (axis == 'Y') {
        preparation.push_back({{"S", {{0}, {1}, {2}}}});
      }
      initial().Evolve(preparation);
      const auto Measure = [&](Simulator& simulator) {
        const std::vector<std::uint64_t> targets = {2, 0, 1};
        auto outcomes =
            ((axis == 'X') ? simulator().MX(targets)
                           : ((axis == 'Y') ? simulator().MY(targets) : simulator().MZ(targets)));
        const auto repeated =
            ((axis == 'X') ? simulator().MX({2}) : ((axis == 'Y') ? simulator().MY({2}) : simulator().MZ({2})));
        outcomes.push_back(repeated.at(0));
        return outcomes;
      };
      for (const bool recording : {false, true}) {
        std::size_t negativeCount = 0;
        for (std::size_t sample = 0; sample < 128; ++sample) {
          Simulator observed = initial;
          observed.ReseedMeasurementRNG(1900 + sample);
          if (recording) {
            observed().BeginConditionedMeasurements();
          }
          const auto outcomes = Measure(observed);
          ASSERT_EQ(outcomes.size(), 4u);
          EXPECT_EQ(std::abs(outcomes.front()), 2);
          const std::int8_t eigenvalue = ((outcomes.front() < 0) ? -1 : 1);
          negativeCount += (eigenvalue < 0);
          for (std::size_t index = 1; index < outcomes.size(); ++index) {
            EXPECT_EQ(outcomes[index], eigenvalue);
          }
          if (recording) {
            const auto records = observed().EndConditionedMeasurements();
            ASSERT_EQ(records.size(), outcomes.size());
            for (std::size_t index = 0; index < records.size(); ++index) {
              EXPECT_EQ(records[index].measurementEigenvalue, eigenvalue);
              EXPECT_FALSE(records[index].resetMeasurement);
              EXPECT_EQ(
                  records[index].branchDecisionIndex, (index == 0) ? std::optional<std::size_t>{0} : std::nullopt);
              EXPECT_NEAR(
                  records[index].plusProbability,
                  (index == 0) ? 0.5 : ((eigenvalue > 0) ? 1.0 : 0.0),
                  ROUNDING_TOLERANCE);
              EXPECT_NEAR(records[index].minusProbability, 1.0 - records[index].plusProbability, ROUNDING_TOLERANCE);
            }
          }
          Simulator reference = initial;
          reference().BeginConditionedMeasurements({eigenvalue});
          EXPECT_EQ(Measure(reference), outcomes);
          reference().EndConditionedMeasurements();
          TestSimulatorExpectPreparedStateEqual(observed(), reference());
        }
        EXPECT_GT(negativeCount, 32u);
        EXPECT_LT(negativeCount, 96u);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Measurement batches of Stim, a stabilizer-circuit simulator, retain sequential semantics for repeated
///        targets in each basis.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, StabilizerRepeatedTargetsMatchSequentialReadout) {
  for (const char axis : {'X', 'Y', 'Z'}) {
    for (const bool recording : {false, true}) {
      Simulator batch("StabilizerState", 3);
      batch().Evolve(CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"CNOT", {{1}, {2}}}}});
      if (axis != 'Z') {
        batch().H({0, 1, 2});
      }
      if (axis == 'Y') {
        batch().S({0, 1, 2});
      }
      batch.ReseedMeasurementRNG(123);
      Simulator sequential = batch;
      if (recording) {
        batch().BeginConditionedMeasurements();
        sequential().BeginConditionedMeasurements();
      }
      const auto Measure = [&](Simulator& state, const std::vector<std::uint64_t>& targets) {
        if (axis == 'X') {
          return state().MX(targets);
        }
        if (axis == 'Y') {
          return state().MY(targets);
        }
        return state().MZ(targets);
      };
      const std::vector<std::uint64_t> targets = {2, 0, 2, 1};
      const auto observed = Measure(batch, targets);
      std::vector<std::int8_t> expected;
      for (const auto target : targets) {
        expected.push_back(Measure(sequential, {target}).at(0));
      }
      EXPECT_EQ(observed, expected);
      if (recording) {
        const auto first = batch().EndConditionedMeasurements();
        const auto second = sequential().EndConditionedMeasurements();
        ASSERT_EQ(first.size(), second.size());
        for (std::size_t index = 0; index < first.size(); ++index) {
          EXPECT_EQ(first[index].measurementEigenvalue, second[index].measurementEigenvalue);
          EXPECT_EQ(first[index].branchDecisionIndex, second[index].branchDecisionIndex);
          EXPECT_DOUBLE_EQ(first[index].plusProbability, second[index].plusProbability);
          EXPECT_DOUBLE_EQ(first[index].minusProbability, second[index].minusProbability);
        }
      }
      TestSimulatorExpectPreparedStateEqual(batch(), sequential());
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Ordinary Z batches match recorded sequential readout, including RNG continuation across tableau blocks.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, ZBatchPreservesSequentialStateAndRandomStream) {
  for (const std::size_t width : {3u, 65u, 130u}) {
    for (const bool deterministic : {false, true}) {
      for (std::uint64_t seed = 0; seed < 12; ++seed) {
        SCOPED_TRACE(std::to_string(width) + ":" + std::to_string(deterministic) + ":" + std::to_string(seed));
        Simulator batch("StabilizerState", width);
        for (std::size_t index = 0; index < width; index += 3) {
          if (!deterministic) {
            batch().H({index});
          } else {
            batch().X({index});
          }
          if (index + 1 < width) {
            batch().CNOT({index, index + 1});
          }
        }
        batch.ReseedMeasurementRNG(seed);
        Simulator reference = batch;
        std::vector<std::uint64_t> targets;
        for (std::size_t index = width; index > 0; --index) {
          targets.push_back(index - 1);
        }
        targets.push_back(width - 1);
        targets.push_back(0);
        reference().BeginConditionedMeasurements();
        std::vector<std::int8_t> expected;
        for (const auto target : targets) {
          expected.push_back(reference().MZ({target}).at(0));
        }
        const auto records = reference().EndConditionedMeasurements();
        const auto observed = batch().MZ(targets);
        ASSERT_EQ(observed, expected);
        ASSERT_EQ(records.size(), targets.size());
        for (std::size_t index = 0; index < targets.size(); ++index) {
          EXPECT_EQ(std::abs(observed[index]), records[index].branchDecisionIndex.has_value() ? 2 : 1);
        }
        EXPECT_EQ(
            std::string(static_cast<const StabilizerState&>(batch())),
            std::string(static_cast<const StabilizerState&>(reference())));
        EXPECT_TRUE(batch().MZ({}).empty());
        for (std::size_t index = 0; index < width; ++index) {
          batch().H({index});
          reference().H({index});
        }
        reference().BeginConditionedMeasurements();
        expected.clear();
        for (const auto target : targets) {
          expected.push_back(reference().MZ({target}).at(0));
        }
        reference().EndConditionedMeasurements();
        EXPECT_EQ(batch().MZ(targets), expected);
        EXPECT_EQ(
            std::string(static_cast<const StabilizerState&>(batch())),
            std::string(static_cast<const StabilizerState&>(reference())));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A supplied branch prefix leaves later branches random and records reset measurements separately.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, PartialConditioningPreservesRandomBranchesAndResetRecords) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    bool sawPositive = false;
    bool sawNegative = false;
    for (std::size_t sample = 0; sample < 64; ++sample) {
      Simulator state(backend, 3);
      state().Evolve(CircuitLayout{{{"H", {{0}, {1}, {2}}}}});
      state.ReseedMeasurementRNG(2800 + sample);
      state().BeginConditionedMeasurements({-1});
      const auto outcomes = state().MZ({0, 0, 1});
      ASSERT_EQ(outcomes.size(), 3u);
      EXPECT_EQ(outcomes[0], -2);
      EXPECT_EQ(outcomes[1], -1);
      EXPECT_EQ(std::abs(outcomes[2]), 2);
      sawPositive |= (outcomes[2] > 0);
      sawNegative |= (outcomes[2] < 0);
      state().RZ({2});
      EXPECT_EQ(state().MZ({2}).at(0), 1);
      const auto records = state().EndConditionedMeasurements();
      ASSERT_EQ(records.size(), 5u);
      EXPECT_EQ(records[0].branchDecisionIndex, 0u);
      EXPECT_FALSE(records[1].branchDecisionIndex.has_value());
      EXPECT_EQ(records[2].branchDecisionIndex, 1u);
      EXPECT_EQ(records[3].branchDecisionIndex, 2u);
      EXPECT_TRUE(records[3].resetMeasurement);
      EXPECT_FALSE(records[4].resetMeasurement);
      EXPECT_FALSE(records[4].branchDecisionIndex.has_value());
      for (const std::size_t index : {0u, 2u, 3u}) {
        EXPECT_DOUBLE_EQ(records[index].plusProbability, 0.5);
        EXPECT_DOUBLE_EQ(records[index].minusProbability, 0.5);
      }
      EXPECT_DOUBLE_EQ(records[1].minusProbability, 1.0);
      EXPECT_DOUBLE_EQ(records[4].plusProbability, 1.0);
    }
    EXPECT_TRUE(sawPositive);
    EXPECT_TRUE(sawNegative);
  }
}

////////////////////////////////////////////////////////////
/// @brief StabilizerState, StateVector and DensityMatrix simulators construct with the requested register width.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorConstruction) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator simulator(backend, 2);
    EXPECT_EQ(simulator().GetNumQubits(), 2U);
  }
}

////////////////////////////////////////////////////////////
/// @brief The Simulator wrapper reports the identifier of the backend it was built with.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorIdentifierQuery) {
  EXPECT_EQ(Simulator("StabilizerState", 2).GetSimulatorIdentifier(), "StabilizerState");
  EXPECT_EQ(Simulator("StateVector", 2).GetSimulatorIdentifier(), "StateVector");
  EXPECT_EQ(Simulator("DensityMatrix", 2).GetSimulatorIdentifier(), "DensityMatrix");
}

////////////////////////////////////////////////////////////
/// @brief Explicit measurement seeds are reproducible per backend: equal seeds give equal outcome sequences and a
///        different seed gives a different sequence.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MeasurementRngExplicitSeedsAreBackendLocalAndReproducible) {
  const std::vector<std::string> simulatorIdentifiers = {
      "StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator first(simulatorIdentifier, 1);
    Simulator second(simulatorIdentifier, 1);
    Simulator different(simulatorIdentifier, 1);
    first.ReseedMeasurementRNG(0x0123456789ABCDEFULL);
    second.ReseedMeasurementRNG(0x0123456789ABCDEFULL);
    different.ReseedMeasurementRNG(0xFEDCBA9876543210ULL);

    const std::vector<bool> firstSequence = TestSimulatorSamplePlusStateMeasurementSequence(first, 128);
    const std::vector<bool> secondSequence = TestSimulatorSamplePlusStateMeasurementSequence(second, 128);
    const std::vector<bool> differentSequence = TestSimulatorSamplePlusStateMeasurementSequence(different, 128);

    EXPECT_EQ(firstSequence, secondSequence) << "simulator=" << simulatorIdentifier;
    EXPECT_NE(firstSequence, differentSequence) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Copies of a cached state give equal outcomes until reseeded, and reseeded copies sample both branches.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CachedStateCopiesCanReceiveIndependentMeasurementStreams) {
  const std::vector<std::string> simulatorIdentifiers = {
      "StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator cachedIdealState(simulatorIdentifier, 1);
    cachedIdealState.ReseedMeasurementRNG(0x13579BDF2468ACE0ULL);
    cachedIdealState().H({0});

    Simulator unchangedCopyA = cachedIdealState;
    Simulator unchangedCopyB = cachedIdealState;
    EXPECT_EQ(unchangedCopyA().MZ({0}), unchangedCopyB().MZ({0})) << "simulator=" << simulatorIdentifier;

    std::set<bool> observedBranches;
    for (std::uint64_t trialSeed = 0; trialSeed < 64; ++trialSeed) {
      Simulator trial = cachedIdealState;
      trial.ReseedMeasurementRNG(trialSeed);
      observedBranches.insert(trial().MZ({0}).at(0) < 0);
    }
    EXPECT_EQ(observedBranches.size(), 2U) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Reseeding the measurement RNG leaves the state, the measurement register and the cycle index unchanged.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MeasurementRngReseedingPreservesStateAndBookkeeping) {
  const std::vector<std::string> simulatorIdentifiers = {
      "StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator simulator(simulatorIdentifier, 1);
    simulator().ApplyInstructionCycle({{"MZ", {{0}}}});
    simulator().H({0});

    const double expectationBefore = simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X'));
    const auto measurementRegisterBefore = simulator().GetMeasurementRegister();
    const std::uint64_t cycleBefore = simulator().GetCycleIndex();

    EXPECT_NO_THROW(simulator.ReseedMeasurementRNG());
    EXPECT_NEAR(
        simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X')), expectationBefore, ROUNDING_TOLERANCE)
        << "simulator=" << simulatorIdentifier;
    EXPECT_EQ(simulator().GetMeasurementRegister(), measurementRegisterBefore) << "simulator=" << simulatorIdentifier;
    EXPECT_EQ(simulator().GetCycleIndex(), cycleBefore) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief A deterministic measurement draws no random number, so later random outcomes match a simulator that
///        skipped it.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, DeterministicMeasurementsDoNotAdvanceMeasurementRng) {
  const std::vector<std::string> simulatorIdentifiers = {
      "StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator withDeterministicMeasurement(simulatorIdentifier, 1);
    Simulator withoutDeterministicMeasurement(simulatorIdentifier, 1);
    withDeterministicMeasurement.ReseedMeasurementRNG(0xA5A5A5A55A5A5A5AULL);
    withoutDeterministicMeasurement.ReseedMeasurementRNG(0xA5A5A5A55A5A5A5AULL);

    EXPECT_EQ(withDeterministicMeasurement().MZ({0}).at(0), 1);
    withDeterministicMeasurement().H({0});
    withoutDeterministicMeasurement().H({0});

    EXPECT_EQ(withDeterministicMeasurement().MZ({0}).at(0), withoutDeterministicMeasurement().MZ({0}).at(0))
        << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Z measurements of |+> give each outcome with frequency one half, within sampling error, on every backend.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MeasurementSamplingMatchesBalancedBornProbability) {
  const std::vector<std::string> simulatorIdentifiers = {
      "StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"};

  constexpr std::size_t sampleCount = 4096;
  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator simulator(simulatorIdentifier, 1);
    simulator.ReseedMeasurementRNG(0xC001D00D12345678ULL);
    const std::vector<bool> outcomes = TestSimulatorSamplePlusStateMeasurementSequence(simulator, sampleCount);
    const double measuredOneFrequency =
        static_cast<double>(std::count(outcomes.begin(), outcomes.end(), true)) / static_cast<double>(sampleCount);
    EXPECT_NEAR(measuredOneFrequency, 0.5, SAMPLED_FREQUENCY_TOLERANCE) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Every signed single-qubit reset prepares its Pauli eigenstate from a state that is random in the reset
///        basis, on every backend.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SingleQubitResetsPrepareRequestedEigenstatesForAllBackends) {
  ////////////////////////////////////////////////////////////
  /// @struct ResetCase
  /// @brief Reset primitive and the expected Pauli eigenstate it prepares.
  ////////////////////////////////////////////////////////////
  struct ResetCase {
      ////////////////////////////////////////////////////////////
      /// @brief Reset primitive to apply.
      ////////////////////////////////////////////////////////////
      std::string operation;

      ////////////////////////////////////////////////////////////
      /// @brief Pauli basis in which the resulting state is checked.
      ////////////////////////////////////////////////////////////
      char basis;

      ////////////////////////////////////////////////////////////
      /// @brief Expected Pauli eigenvalue after reset, +1 or -1.
      ////////////////////////////////////////////////////////////
      double expectedExpectation;
  };

  const std::vector<std::string> simulatorIdentifiers = {
      "StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"};
  const std::vector<ResetCase> resetCases = {
      {"RZ", 'Z', 1.0}, {"R_Z", 'Z', -1.0}, {"RX", 'X', 1.0}, {"R_X", 'X', -1.0}, {"RY", 'Y', 1.0}, {"R_Y", 'Y', -1.0}};

  constexpr std::uint32_t baseSeed = 0xC0FFEEu;
  constexpr std::size_t trials = 64;
  constexpr double tolerance = 1e-9;

  for (const auto& simulatorIdentifier : simulatorIdentifiers) {
    for (const auto& resetCase : resetCases) {
      for (std::size_t trial = 0; trial < trials; trial++) {
        Simulator simulator(simulatorIdentifier, 1, std::mt19937(baseSeed + trial));

        TestSimulatorPrepareStateRandomInResetBasis(simulator(), resetCase.operation);
        simulator().ApplyInstructionCycle({{resetCase.operation, {{0}}}});

        EXPECT_NEAR(
            simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli(resetCase.basis)),
            resetCase.expectedExpectation,
            tolerance)
            << "simulator=" << simulatorIdentifier << " reset=" << resetCase.operation << " trial=" << trial;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Asymmetric unitary and Kraus channels preserve physical tensor target ordering.
///
/// Analytic Z expectations independently check the StateVector, DensityMatrix and FrameFactoredStateVector
/// backends, physical target orders, coordinate registration orders and readable/prepared execution. The damping
/// channel only maps |01> to |00>; its unaffected |10> branch must remain unchanged on every trajectory.
////////////////////////////////////////////////////////////
TEST(SimulatorNoiseTest, AsymmetricChannelsRespectTensorTargetOrder) {
  const QubitCoordinates first{9};
  const QubitCoordinates second{27};
  const QubitCoordinates spectator{44};
  const PauliEigenstate initialization = {{first, {'Z', true}}, {second, {'Z', true}}};
  for (const std::string scheme : {"Unitary(X|1|0|0)", "Unitary(X|0|1|0)", "AmplitudeDamping(1|0|0|0|0)"}) {
    const bool damping = scheme.starts_with("AmplitudeDamping");
    const double infidelity = (damping ? 0.2 : 0.1);
    for (const bool reverseTargets : {false, true}) {
      const std::vector<QubitCoordinates> targets =
          (reverseTargets ? std::vector<QubitCoordinates>{second, first}
                          : std::vector<QubitCoordinates>{first, second});
      const CircuitLayout layout = {{{"CZ", targets}}};
      Noise noise(scheme + "[GateLevel(1)]", {infidelity, infidelity, 1});
      Encoding encoding("None");
      encoding().Initialize(
          {{"TensorOrdering", layout}},
          {{initialization, {{PauliOperator{false, {{first, 'Z'}}}, "TensorOrdering"}}}},
          noise,
          false,
          false,
          "StateVector");
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(infidelity, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      for (const std::string backend : {"StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
        for (const bool reverseRegistration : {false, true}) {
          for (const bool prepared : {false, true}) {
            for (unsigned basis = 0; basis < (damping ? 2U : 1U); ++basis) {
              SCOPED_TRACE(
                  backend + scheme + " targets=" + std::to_string(reverseTargets) +
                  " mapping=" + std::to_string(reverseRegistration) + " prepared=" + std::to_string(prepared) +
                  " basis=" + std::to_string(basis));
              const std::size_t shots = ((!damping || backend == "DensityMatrix") ? 1 : ((basis == 0) ? 8 : 4000));
              std::array<double, 3> expected = {1.0, 1.0, 1.0}, sums{}, squares{};
              if (damping) {
                expected[basis] = ((basis == 0) ? -1.0 : 2.0 * infidelity - 1.0);
              } else {
                expected[(scheme == "Unitary(X|1|0|0)") ? 0 : 1] = 1.0 - 2.0 * infidelity;
              }
              const std::vector<QubitCoordinates> coordinates = {targets[0], targets[1], spectator};
              for (std::size_t shot = 0; shot < shots; ++shot) {
                Simulator simulator(backend, 3);
                simulator().RegisterQubits(
                    reverseRegistration ? std::vector<QubitCoordinates>{second, first, spectator}
                                        : std::vector<QubitCoordinates>{first, second, spectator});
                simulator.ReseedMeasurementRNG(200000 + shot);
                if (damping) {
                  simulator().Evolve(CircuitLayout{{{"X", {targets[basis]}}}});
                }
                if (prepared) {
                  simulator().Evolve(*simulator().PrepareCircuit(layout), {}, noise);
                } else {
                  simulator().Evolve(layout, {}, noise);
                }
                for (std::size_t index = 0; index < coordinates.size(); ++index) {
                  const double value = simulator().PeekPauliExpectation({false, {{coordinates[index], 'Z'}}});
                  ASSERT_TRUE(std::isfinite(value));
                  sums[index] += value;
                  squares[index] += value * value;
                }
              }
              for (std::size_t index = 0; index < coordinates.size(); ++index) {
                const double mean = sums[index] / shots;
                const double variance =
                    ((shots > 1) ? std::max(0.0, (squares[index] / shots - mean * mean) / (shots - 1)) : 0.0);
                const double tolerance =
                    ((damping && backend != "DensityMatrix" && basis == 1 && index == 1)
                         ? 6.0 * std::sqrt(variance) + 0.002
                         : 1e-12);
                EXPECT_NEAR(mean, expected[index], tolerance);
              }
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Native CNOT, CY and SWAP retain analytic control/target semantics on both execution paths.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, NativeTwoQubitOrderingMatchesAnalyticStates) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    for (const bool reversed : {false, true}) {
      const std::uint16_t control = (reversed ? 1 : 0);
      const std::uint16_t target = (reversed ? 0 : 1);
      for (const bool prepared : {false, true}) {
        SCOPED_TRACE(backend + " reversed=" + std::to_string(reversed) + " prepared=" + std::to_string(prepared));
        const auto EvolveCircuit = [prepared](Simulator& simulator, const CircuitLayout& layout) {
          if (prepared) {
            simulator().Evolve(*simulator().PrepareCircuit(layout));
          } else {
            simulator().Evolve(layout);
          }
        };
        for (unsigned basis = 0; basis < 4; ++basis) {
          Simulator simulator(backend, 2);
          simulator().RegisterQubits({{0}, {1}});
          if (basis & 1U) {
            simulator().X({0});
          }
          if (basis & 2U) {
            simulator().X({1});
          }
          EvolveCircuit(simulator, CircuitLayout{{{"CNOT", {{control}, {target}}}}});
          const unsigned expected = basis ^ (((basis >> control) & 1U) << target);
          for (std::uint16_t qubit = 0; qubit < 2; ++qubit) {
            EXPECT_NEAR(
                simulator().PeekPauliExpectation({false, {{{qubit}, 'Z'}}}),
                ((expected >> qubit) & 1U) ? -1.0 : 1.0,
                ROUNDING_TOLERANCE);
          }
        }
        Simulator phase(backend, 2);
        phase().RegisterQubits({{0}, {1}});
        phase().H({control});
        EvolveCircuit(phase, CircuitLayout{{{"CY", {{control}, {target}}}}});
        EXPECT_NEAR(
            phase().PeekPauliExpectation({false, {{{control}, 'X'}, {{target}, 'Y'}}}), 1.0, ROUNDING_TOLERANCE);
        EXPECT_NEAR(
            phase().PeekPauliExpectation({false, {{{control}, 'Y'}, {{target}, 'X'}}}), 1.0, ROUNDING_TOLERANCE);
        EXPECT_NEAR(phase().PeekPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'Z'}}}), 1.0, ROUNDING_TOLERANCE);
        Simulator swap(backend, 2);
        swap().RegisterQubits({{0}, {1}});
        swap().X({control});
        EvolveCircuit(swap, CircuitLayout{{{"SWAP", {{control}, {target}}}}});
        EXPECT_NEAR(swap().PeekPauliExpectation({false, {{{control}, 'Z'}}}), 1.0, ROUNDING_TOLERANCE);
        EXPECT_NEAR(swap().PeekPauliExpectation({false, {{{target}, 'Z'}}}), -1.0, ROUNDING_TOLERANCE);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief X noise follows the configured placement before or after ordinary and paired gates, always follows resets
///        and always precedes measurements, on every backend and execution path.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, NoisePlacementOrdersOrdinaryGatesAndOverridesResetAndMeasurement) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const std::vector<std::string> simulatorIdentifiers = {
      "StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"};
  const std::vector<NoisePlacement> placements = {NoisePlacement::BEFORE, NoisePlacement::AFTER};

  const auto RunNoisyLayout = [](const std::string& simulatorIdentifier,
                                 NoisePlacement placement,
                                 const CircuitLayout& layout) {
    Noise noise("Unitary(X)[CircuitLevel]", {0.1, 0.1, 1}, "ChannelInfidelity(WRST)", placement);
    Encoding encoding("None");
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"PlacementCircuit", layout}};
    const CircuitConfigurationMap initObs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "PlacementCircuit"}}}};
    encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
    noise.localization().Initialize(encoding, noise);
    const std::size_t faultCount =
        ((simulatorIdentifier == "StabilizerState") ? noise.localization().GetFaultLocationCount() : 0);
    noise.localization().UpdateNoiseParameter(1.0, faultCount);

    SampledFaultConfiguration faultConfiguration;
    if (simulatorIdentifier == "StabilizerState") {
      // Force the X branch at every site so this placement test does not
      // depend on channel-decomposition preprocessing or random sampling.
      const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
      const std::uint16_t xLabelIndex = labelIndexMap.at("X");
      const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
      for (std::size_t siteIndex = 0; siteIndex < schedule.size(); ++siteIndex) {
        const CircuitLocation& location = schedule[siteIndex].first;
        auto& cycleFaults = faultConfiguration[location.cycleIndex];
        auto& placementFaults =
            ((noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex) == NoisePlacement::BEFORE)
                 ? cycleFaults.first
                 : cycleFaults.second);
        placementFaults.first.push_back(siteIndex);
        placementFaults.second.push_back(xLabelIndex);
      }
    }

    Simulator simulator(simulatorIdentifier, GetQubitCoordinates(layout).size(), std::mt19937(0xBEEFu));
    Simulator vectorSimulator = simulator;
    const auto coordinates = GetQubitCoordinates(layout);
    const std::vector<QubitCoordinates> registrationOrder(coordinates.begin(), coordinates.end());
    simulator().RegisterQubits(registrationOrder);
    vectorSimulator().RegisterQubits(registrationOrder);
    Simulator preparedSimulator = simulator;
    const auto preparedCircuit = simulator().PrepareCircuit(layout);
    simulator().BeginConditionedMeasurements(std::vector<std::int8_t>(32, 1));
    vectorSimulator().BeginConditionedMeasurements(std::vector<std::int8_t>(32, 1));
    preparedSimulator().BeginConditionedMeasurements(std::vector<std::int8_t>(32, 1));
    simulator().Evolve(CircuitLayout{}, faultConfiguration, noise);
    simulator().Evolve(layout, faultConfiguration, noise);
    vectorSimulator().Evolve(std::vector<CircuitLayout>{layout}, faultConfiguration, noise);
    preparedSimulator().Evolve(*preparedCircuit, faultConfiguration, noise);
    const auto measurements = simulator().EndConditionedMeasurements();
    const auto vectorMeasurements = vectorSimulator().EndConditionedMeasurements();
    const auto preparedMeasurements = preparedSimulator().EndConditionedMeasurements();
    EXPECT_EQ(simulator().GetCycleIndex(), preparedSimulator().GetCycleIndex());
    EXPECT_EQ(simulator().GetMeasurementRegister(), preparedSimulator().GetMeasurementRegister());
    EXPECT_EQ(measurements.size(), preparedMeasurements.size());
    for (std::size_t i = 0; i < std::min(measurements.size(), preparedMeasurements.size()); ++i) {
      EXPECT_EQ(measurements[i].measurementEigenvalue, preparedMeasurements[i].measurementEigenvalue);
      EXPECT_NEAR(measurements[i].plusProbability, preparedMeasurements[i].plusProbability, ROUNDING_TOLERANCE);
      EXPECT_NEAR(measurements[i].minusProbability, preparedMeasurements[i].minusProbability, ROUNDING_TOLERANCE);
      EXPECT_EQ(measurements[i].branchDecisionIndex, preparedMeasurements[i].branchDecisionIndex);
      EXPECT_EQ(measurements[i].resetMeasurement, preparedMeasurements[i].resetMeasurement);
    }
    EXPECT_EQ(simulator().GetCycleIndex(), vectorSimulator().GetCycleIndex());
    EXPECT_EQ(simulator().GetMeasurementRegister(), vectorSimulator().GetMeasurementRegister());
    EXPECT_EQ(measurements.size(), vectorMeasurements.size());
    for (std::size_t i = 0; i < std::min(measurements.size(), vectorMeasurements.size()); ++i) {
      EXPECT_EQ(measurements[i].measurementEigenvalue, vectorMeasurements[i].measurementEigenvalue);
      EXPECT_NEAR(measurements[i].plusProbability, vectorMeasurements[i].plusProbability, ROUNDING_TOLERANCE);
      EXPECT_EQ(measurements[i].branchDecisionIndex, vectorMeasurements[i].branchDecisionIndex);
      EXPECT_EQ(measurements[i].resetMeasurement, vectorMeasurements[i].resetMeasurement);
    }
    for (const auto& qubit : GetQubitCoordinates(layout)) {
      for (const char basis : {'X', 'Y', 'Z'}) {
        const PauliOperator pauli{false, {{qubit, basis}}};
        EXPECT_NEAR(
            simulator().PeekPauliExpectation(pauli), vectorSimulator().PeekPauliExpectation(pauli), ROUNDING_TOLERANCE);
        EXPECT_NEAR(
            simulator().PeekPauliExpectation(pauli),
            preparedSimulator().PeekPauliExpectation(pauli),
            ROUNDING_TOLERANCE);
      }
    }
    return simulator;
  };

  for (const auto& simulatorIdentifier : simulatorIdentifiers) {
    for (const NoisePlacement placement : placements) {
      Simulator ordinaryGate = RunNoisyLayout(simulatorIdentifier, placement, {{{"H", {{0}}}}});
      const double expectedX = ((placement == NoisePlacement::BEFORE) ? -1.0 : 1.0);
      EXPECT_NEAR(
          ordinaryGate().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X')), expectedX, CROSS_BACKEND_TOLERANCE)
          << "simulator=" << simulatorIdentifier << " placement=" << NoisePlacementToString(placement);

      Simulator reset = RunNoisyLayout(simulatorIdentifier, placement, {{{"RZ", {{0}}}}});
      EXPECT_NEAR(reset().PeekPauliExpectation(TestSimulatorSingleQubitPauli('Z')), -1.0, CROSS_BACKEND_TOLERANCE)
          << "simulator=" << simulatorIdentifier << " placement=" << NoisePlacementToString(placement);

      Simulator resetBatch = RunNoisyLayout(simulatorIdentifier, placement, {{{"RZ", {{0}, {1}}}}});
      for (std::uint16_t coordinate : {0, 1}) {
        EXPECT_NEAR(
            resetBatch().PeekPauliExpectation(PauliOperator{false, {{{coordinate}, 'Z'}}}),
            -1.0,
            CROSS_BACKEND_TOLERANCE);
      }

      Simulator pairedGates = RunNoisyLayout(simulatorIdentifier, placement, {{{"CNOT", {{0}, {1}, {2}, {3}}}}});
      EXPECT_NEAR(
          pairedGates().PeekPauliExpectation(PauliOperator{false, {{{1}, 'Z'}}}),
          (placement == NoisePlacement::BEFORE) ? 1.0 : -1.0,
          CROSS_BACKEND_TOLERANCE);

      Simulator measurement = RunNoisyLayout(simulatorIdentifier, placement, {{{"MZ", {{0}}}}});
      const auto& measurementHistory = measurement().GetMeasurementRegister();
      ASSERT_FALSE(measurementHistory.empty());
      const auto& outcomes = measurementHistory.rbegin()->second;
      ASSERT_TRUE(outcomes.contains({{0}}));
      EXPECT_EQ(outcomes.at({{0}}), -1) << "simulator=" << simulatorIdentifier
                                        << " placement=" << NoisePlacementToString(placement);

      Simulator mixedCycle =
          RunNoisyLayout(simulatorIdentifier, placement, {{{"H", {{0}}}, {"RZ", {{1}}}, {"MZ", {{2}}}}});
      EXPECT_NEAR(
          mixedCycle().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X')), expectedX, CROSS_BACKEND_TOLERANCE);
      EXPECT_NEAR(mixedCycle().PeekPauliExpectation(PauliOperator{false, {{{1}, 'Z'}}}), -1.0, CROSS_BACKEND_TOLERANCE);
      const auto& mixedMeasurementHistory = mixedCycle().GetMeasurementRegister();
      ASSERT_FALSE(mixedMeasurementHistory.empty());
      EXPECT_EQ(mixedMeasurementHistory.rbegin()->second.at({{2}}), -1);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A recorded noisy readable-layout evolution registers new coordinates instead of throwing.
///
/// For each backend whose noisy readable-layout overloads register coordinates, and for the single-layout and vector
/// overloads, the recorded run on an unregistered register must not throw, must register both coordinates and
/// match an unrecorded run's register, measurements and cycle index, and must record the same operations, faults
/// and channels as a prepared run on a pre-registered register.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, RecordedNoisyLayoutEvolutionRegistersCoordinates) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  constexpr std::uint64_t REGISTER_QUBITS = 2;
  constexpr std::uint64_t MEASUREMENT_SEED = 11;
  const CircuitLayout layout = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"MZ", {{0}, {1}}}}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const bool vectorOverload : {false, true}) {
      SCOPED_TRACE(backend + (vectorOverload ? "/vector" : "/single"));
      Noise noise("Unitary(X)[CircuitLevel]", {1.0, 1.0, 1}, "ChannelInfidelity(WRST)");
      Encoding encoding("None");
      encoding().Initialize(
          {{"RecordedRegistration", layout}},
          {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "RecordedRegistration"}}}},
          noise,
          false,
          false,
          backend);
      noise.localization().Initialize(encoding, noise);
      const bool sampledFaults = (backend == "StabilizerState");
      noise.localization().UpdateNoiseParameter(1.0, sampledFaults ? noise.localization().GetFaultLocationCount() : 0);
      SampledFaultConfiguration faults;
      if (sampledFaults) {
        const std::uint16_t xLabelIndex = GetSerializedFaultOperationLabelIndexMap().at("X");
        const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
        for (std::size_t site = 0; site < schedule.size(); ++site) {
          auto& cycleFaults = faults[schedule[site].first.cycleIndex];
          auto& slot =
              ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE)
                   ? cycleFaults.first
                   : cycleFaults.second);
          slot.first.push_back(site);
          slot.second.push_back(xLabelIndex);
        }
      }
      const auto EvolveLayout = [&](SimulatorBase& state) {
        if (vectorOverload) {
          state.Evolve(std::vector<CircuitLayout>{layout}, faults, noise);
        } else {
          state.Evolve(layout, faults, noise);
        }
      };
      Simulator ordinary(backend, REGISTER_QUBITS);
      Simulator recorded(backend, REGISTER_QUBITS);
      Simulator prepared(backend, REGISTER_QUBITS);
      ordinary.ReseedMeasurementRNG(MEASUREMENT_SEED);
      recorded.ReseedMeasurementRNG(MEASUREMENT_SEED);
      prepared().RegisterQubits({{0}, {1}});
      SimulatorBase::ExecutionRecord record;
      SimulatorBase::ExecutionRecord preparedRecord;
      recorded().SetExecutionRecord(&record);
      prepared().SetExecutionRecord(&preparedRecord);
      EvolveLayout(ordinary());
      ASSERT_NO_THROW(EvolveLayout(recorded()));
      prepared().Evolve(*prepared().PrepareCircuit(layout), faults, noise);
      EXPECT_EQ(recorded().GetRegisteredQubits().size(), REGISTER_QUBITS);
      EXPECT_EQ(recorded().GetRegisteredQubits(), ordinary().GetRegisteredQubits());
      EXPECT_EQ(recorded().GetMeasurementRegister(), ordinary().GetMeasurementRegister());
      EXPECT_EQ(recorded().GetCycleIndex(), ordinary().GetCycleIndex());
      EXPECT_EQ(record.endCycle, preparedRecord.endCycle);
      EXPECT_GT(record.operations.size(), layout.size());
      ASSERT_EQ(record.operations.size(), preparedRecord.operations.size());
      for (std::size_t i = 0; i < record.operations.size(); ++i) {
        EXPECT_EQ(record.operations[i].cycle, preparedRecord.operations[i].cycle);
        EXPECT_EQ(record.operations[i].label, preparedRecord.operations[i].label);
        EXPECT_EQ(record.operations[i].qubits, preparedRecord.operations[i].qubits);
        EXPECT_EQ(record.operations[i].ideal, preparedRecord.operations[i].ideal);
        EXPECT_EQ(record.operations[i].faultSlot, preparedRecord.operations[i].faultSlot);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Single-layout evolution preserves vector-path measurements and consecutive cycle numbering.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SingleLayoutMatchesVectorEvolutionForEveryBackend) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator single(backend, 2);
    Simulator multiple(backend, 2);
    const CircuitLayout bell = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
    const CircuitLayout readout = {{{"MZ", {{0}, {1}}}}, {{"RX", {{0}, {1}}}}};
    single().Evolve(CircuitLayout{});
    multiple().Evolve(std::vector<CircuitLayout>{});
    EXPECT_EQ(single().GetCycleIndex(), 0U);
    EXPECT_EQ(multiple().GetCycleIndex(), 0U);
    single().Evolve(bell);
    multiple().Evolve(std::vector<CircuitLayout>{bell});
    for (const char basis : {'X', 'Y', 'Z'}) {
      const PauliOperator pauli{false, {{{0}, basis}, {{1}, basis}}};
      EXPECT_NEAR(single().PeekPauliExpectation(pauli), multiple().PeekPauliExpectation(pauli), ROUNDING_TOLERANCE);
    }
    single().BeginConditionedMeasurements({-1, 1, 1});
    multiple().BeginConditionedMeasurements({-1, 1, 1});
    single().Evolve(readout);
    multiple().Evolve(std::vector<CircuitLayout>{readout});
    const auto a = single().EndConditionedMeasurements();
    const auto b = multiple().EndConditionedMeasurements();
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].measurementEigenvalue, b[i].measurementEigenvalue);
      EXPECT_NEAR(a[i].plusProbability, b[i].plusProbability, ROUNDING_TOLERANCE);
      EXPECT_NEAR(a[i].minusProbability, b[i].minusProbability, ROUNDING_TOLERANCE);
      EXPECT_EQ(a[i].branchDecisionIndex, b[i].branchDecisionIndex);
      EXPECT_EQ(a[i].resetMeasurement, b[i].resetMeasurement);
    }
    EXPECT_EQ(single().GetMeasurementRegister(), multiple().GetMeasurementRegister());
    EXPECT_EQ(single().GetCycleIndex(), 4U);
    EXPECT_EQ(multiple().GetCycleIndex(), 4U);
  }
}

////////////////////////////////////////////////////////////
/// @brief Unequal-depth vector layouts preserve interleaved execution.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, VectorEvolutionPreservesInterleavingForEveryBackend) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator simulator(backend, 1);
    const CircuitLayout first = {{{"H", {{0}}}}, {{"H", {{0}}}}};
    const CircuitLayout second = {{{"Z", {{0}}}}};
    simulator().Evolve(std::vector<CircuitLayout>{first, second, CircuitLayout{}});
    EXPECT_EQ(simulator().GetCycleIndex(), 2U);
    EXPECT_NEAR(simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli('Z')), -1.0, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Assignment copies entangled state data independently for every simulator backend.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CopyAssignmentPreservesIndependentEntangledStateForEveryBackend) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator ideal(backend, 2);
    const CircuitLayout bell = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
    ideal().Evolve(bell);
    Simulator trial;
    trial = ideal;
    EXPECT_EQ(trial.GetSimulatorIdentifier(), backend);
    EXPECT_EQ(trial().GetNumQubits(), 2U);
    const PauliOperator xx{false, {{{0}, 'X'}, {{1}, 'X'}}};
    const PauliOperator zz{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
    EXPECT_NEAR(trial().PeekPauliExpectation(xx), 1, ROUNDING_TOLERANCE);
    EXPECT_NEAR(trial().PeekPauliExpectation(zz), 1, ROUNDING_TOLERANCE);
    ideal().Z({0});
    EXPECT_NEAR(ideal().PeekPauliExpectation(xx), -1, ROUNDING_TOLERANCE);
    EXPECT_NEAR(trial().PeekPauliExpectation(xx), 1, ROUNDING_TOLERANCE);
    trial().X({1});
    EXPECT_NEAR(trial().PeekPauliExpectation(zz), -1, ROUNDING_TOLERANCE);
    EXPECT_NEAR(ideal().PeekPauliExpectation(zz), 1, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief A default-constructed Simulator has no backend, and accessing the backend throws std::logic_error.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, DefaultConstructedHasNoBackend) {
  Simulator empty;
  EXPECT_FALSE(empty.HasBackend());
  EXPECT_THROW(empty(), std::logic_error);
}

////////////////////////////////////////////////////////////
/// @brief Copy assignment gives a default-constructed Simulator the source's backend and qubit count.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CopyAssignPopulatesDefaultConstructed) {
  Simulator ideal("StabilizerState", 2);
  Simulator trial;
  trial = ideal;
  EXPECT_TRUE(trial.HasBackend());
  EXPECT_EQ(trial.GetSimulatorIdentifier(), "StabilizerState");
  EXPECT_EQ(trial().GetNumQubits(), ideal().GetNumQubits());
}

////////////////////////////////////////////////////////////
/// @brief A copy of an empty Simulator has no backend, and accessing it throws std::logic_error.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CopyFromEmptySimulatorStaysEmpty) {
  Simulator empty;
  Simulator copy(empty);
  EXPECT_FALSE(copy.HasBackend());
  EXPECT_THROW(copy(), std::logic_error);
}

////////////////////////////////////////////////////////////
/// @brief Moving a Simulator transfers its backend and leaves the source without one.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MovedFromHasNoBackend) {
  Simulator source("StabilizerState", 2);
  Simulator moved(std::move(source));
  EXPECT_TRUE(moved.HasBackend());
  EXPECT_FALSE(source.HasBackend());
  EXPECT_THROW(source(), std::logic_error);
}

////////////////////////////////////////////////////////////
/// @brief An unknown simulator identifier is rejected with std::invalid_argument.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorInvalidIdentifier) {
  EXPECT_THROW(Simulator("QuestBackend", 2), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief StabilizerState constructs registers of one through five qubits with the requested width.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, StabilizerConstructionAcceptsOneThroughFiveQubits) {
  for (std::size_t numQubits = 1; numQubits <= 5; ++numQubits) {
    const StabilizerState state(numQubits);
    EXPECT_EQ(state.GetNumQubits(), numQubits);
  }
}

////////////////////////////////////////////////////////////
/// @brief Serializes the global sign and sorted coordinate/axis terms.
///
/// @param p Pauli operator to serialize.
/// @return Signed canonical Pauli comparison string.
////////////////////////////////////////////////////////////
static std::string TestSimulatorSerializePauliOperator(const PauliOperator& p) {
  std::ostringstream oss;
  oss << (p.first ? '-' : '+');
  std::vector<std::pair<std::string, char>> entries;
  entries.reserve(p.second.size());
  for (const auto& [coord, ch] : p.second) {
    std::ostringstream key;
    key << '(';
    for (std::size_t i = 0; i < coord.size(); ++i) {
      if (i != 0) {
        key << ',';
      }
      key << coord[i];
    }
    key << ')';
    entries.emplace_back(key.str(), ch);
  }
  std::sort(entries.begin(), entries.end());
  for (const auto& [k, ch] : entries) {
    oss << k << ch;
  }
  return oss.str();
}

////////////////////////////////////////////////////////////
/// @brief Canonicalizes generator strings without discarding multiplicities.
///
/// @param gens Pauli generator list.
/// @return Multiset of serialized Pauli generators.
////////////////////////////////////////////////////////////
static std::multiset<std::string> TestSimulatorToMultiset(const std::vector<PauliOperator>& gens) {
  std::multiset<std::string> out;
  for (const auto& g : gens) {
    out.insert(TestSimulatorSerializePauliOperator(g));
  }
  return out;
}

////////////////////////////////////////////////////////////
/// @brief Creates an empty stabilizer state and registers consecutive coordinates.
///
/// @param numQubits Number of qubits in the test register.
/// @param rng Random engine passed to the stabilizer state.
/// @return All-zero state with the requested coordinate mapping.
////////////////////////////////////////////////////////////
static StabilizerState TestSimulatorMakeRegisteredState(std::size_t numQubits, std::mt19937& rng) {
  StabilizerState state(0, rng);
  for (std::size_t i = 0; i < numQubits; ++i) {
    state.AddQubits({QubitCoordinates{static_cast<std::uint16_t>(i)}});
  }
  return state;
}

////////////////////////////////////////////////////////////
/// @brief RGHZ3 on three qubits produces the GHZ generators XXX, ZIZ and IZZ.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, Rghz3MatchesManualGhzGenerators) {
  std::mt19937 rng;
  rng.seed(12345);
  StabilizerState state = TestSimulatorMakeRegisteredState(3, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("RGHZ3", {0, 1, 2}, meas);

  const auto& gens = state.GetStabilizerGenerators();
  ASSERT_EQ(gens.size(), 3u);
  PauliOperator xxx{false, {{{0}, 'X'}, {{1}, 'X'}, {{2}, 'X'}}};
  PauliOperator ziz{false, {{{0}, 'Z'}, {{2}, 'Z'}}};
  PauliOperator izz{false, {{{1}, 'Z'}, {{2}, 'Z'}}};
  EXPECT_EQ(TestSimulatorToMultiset(gens), TestSimulatorToMultiset({xxx, ziz, izz}));
}

////////////////////////////////////////////////////////////
/// @brief Grouped GHZ reset prepares two independent three-qubit GHZ states.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, Rghz3TwoGroupsHaveIndependentGhzCorrelations) {
  std::mt19937 rng;
  rng.seed(99);
  StabilizerState state = TestSimulatorMakeRegisteredState(6, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_NO_THROW(state.ApplyOperation("RGHZ3", {0, 1, 2, 3, 4, 5}, meas));
  EXPECT_EQ(state.GetStabilizerGenerators().size(), 6u);
  for (const std::uint16_t first : {0, 3}) {
    const std::uint16_t second = first + 1;
    const std::uint16_t third = first + 2;
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{first}, 'X'}, {{second}, 'X'}, {{third}, 'X'}}}), 1);
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{first}, 'Z'}, {{second}, 'Z'}}}), 1);
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{second}, 'Z'}, {{third}, 'Z'}}}), 1);
  }
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}, {{3}, 'Z'}}}), 0);
}

////////////////////////////////////////////////////////////
/// @brief RGHZ3 rejects a qubit list whose length is not a multiple of three.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, Rghz3BadGroupingThrows) {
  StabilizerState state(3);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_THROW(state.ApplyOperation("RGHZ3", {0, 1}, meas), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The one-qubit template of label V gives the same stabilizer generators as the direct V gate.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, OneQubitTemplateMatchesDirectV) {
  std::mt19937 rng;
  rng.seed(7);
  StabilizerState viaTemplate = TestSimulatorMakeRegisteredState(1, rng);
  StabilizerState direct = TestSimulatorMakeRegisteredState(1, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  viaTemplate.ApplyTemplatedOperation(GetStabilizerChannelCircuitLayouts(1).at("V"), 1, {0}, meas);
  direct.V({0});
  EXPECT_EQ(
      TestSimulatorToMultiset(viaTemplate.GetStabilizerGenerators()),
      TestSimulatorToMultiset(direct.GetStabilizerGenerators()));
}

////////////////////////////////////////////////////////////
/// @brief ApplyOperation runs the two-qubit stabilizer-channel label RIX, which resets the second qubit to |+> and
///        leaves the first qubit unchanged.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, TwoQubitStabilizerLabelViaApplyOperation) {
  std::mt19937 rng;
  rng.seed(11);
  StabilizerState state = TestSimulatorMakeRegisteredState(2, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("X", {0, 1}, meas);
  state.ApplyOperation("RIX", {0, 1}, meas);
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1);
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{1}, 'X'}}}), 1);
}

////////////////////////////////////////////////////////////
/// @brief A four-qubit RIX call acts on the pairs (0, 1) and (2, 3): it resets each second qubit to |+> and leaves
///        each first qubit unchanged.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, TwoQubitStabilizerLabelTwoGroups) {
  std::mt19937 rng;
  rng.seed(13);
  StabilizerState state = TestSimulatorMakeRegisteredState(4, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("X", {0, 1, 2, 3}, meas);
  state.ApplyOperation("RIX", {0, 1, 2, 3}, meas);
  for (const std::uint16_t first : {0, 2}) {
    const std::uint16_t second = first + 1;
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{first}, 'Z'}}}), -1);
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{second}, 'X'}}}), 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief ApplyOperation rejects an unknown operation name with std::invalid_argument.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, UnknownOperationThrows) {
  StabilizerState state(2);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_THROW(state.ApplyOperation("NotARealGate", {0}, meas), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief ApplyOperation dispatches H and CNOT by name: from |00> they prepare the Bell state with XX and ZZ
///        expectations one and a single-qubit Z expectation of zero.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, GateDispatchPreparesBellState) {
  std::mt19937 rng;
  rng.seed(17);
  StabilizerState state = TestSimulatorMakeRegisteredState(2, rng);
  std::unordered_map<std::uint64_t, std::int8_t> measurementRegister;
  state.ApplyOperation("H", {0}, measurementRegister);
  state.ApplyOperation("CNOT", {0, 1}, measurementRegister);
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}, {{1}, 'X'}}}), 1);
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'Z'}}}), 1);
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 0);
  EXPECT_TRUE(measurementRegister.empty());
}

////////////////////////////////////////////////////////////
/// @brief Selective postselection preserves probabilities, resets, and unselected randomness.
////////////////////////////////////////////////////////////
TEST(SimulatorPostselection, SelectiveChecksPreserveConditionalProbabilitiesAcrossBackends) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator state(backend, 3);
    state().Evolve({CircuitLayout{{{"H", {{0}, {1}, {2}}}}}});
    state().BeginPostselectedMeasurements({{{0}, 1}, {{1}, -1}});
    state().Evolve({CircuitLayout{{{"MZ", {{0}, {1}}}}}});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 0.25);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0, ROUNDING_TOLERANCE);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{1}, 'Z'}}}), -1.0, ROUNDING_TOLERANCE);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{2}, 'X'}}}), 1.0, ROUNDING_TOLERANCE);

    Simulator bell(backend, 2);
    bell().Evolve({CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}}});
    bell().BeginPostselectedMeasurements({{{0}, 1}, {{1}, 1}});
    bell().Evolve({CircuitLayout{{{"MZ", {{0}, {1}}}}}});
    EXPECT_DOUBLE_EQ(bell().EndPostselectedMeasurements(), 0.5);

    Simulator reset(backend, 1);
    reset().Evolve({CircuitLayout{{{"H", {{0}}}}}});
    reset().BeginPostselectedMeasurements({{{0}, -1}});
    reset().Evolve({CircuitLayout{{{"RZ", {{0}}}}}});
    EXPECT_DOUBLE_EQ(reset().EndPostselectedMeasurements(), 1.0);
    EXPECT_NEAR(reset().PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0, ROUNDING_TOLERANCE);
    reset().BeginPostselectedMeasurements({{{0}, -1}});
    reset().Evolve({CircuitLayout{{{"MZ", {{0}}}}}});
    EXPECT_DOUBLE_EQ(reset().EndPostselectedMeasurements(), 0.0);
    EXPECT_NEAR(reset().PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0, ROUNDING_TOLERANCE);

    bool sawPlus = false;
    bool sawMinus = false;
    for (std::uint64_t seed = 1; seed <= 64; ++seed) {
      Simulator random(backend, 1);
      random.ReseedMeasurementRNG(seed);
      random().Evolve({CircuitLayout{{{"H", {{0}}}}}});
      random().BeginPostselectedMeasurements({{{7}, 1}});
      random().Evolve({CircuitLayout{{{"MZ", {{0}}}}}});
      EXPECT_DOUBLE_EQ(random().EndPostselectedMeasurements(), 1.0);
      const auto outcome = random().GetMeasurementRegister().rbegin()->second.at({0});
      sawPlus |= (outcome > 0);
      sawMinus |= (outcome < 0);
    }
    EXPECT_TRUE(sawPlus);
    EXPECT_TRUE(sawMinus);
  }
}

////////////////////////////////////////////////////////////
/// @brief Passing measurement branches affect later gates, and session misuse is rejected.
////////////////////////////////////////////////////////////
TEST(SimulatorPostselection, ConditionsBeforeLaterGatesAndKeepsSessionsSeparate) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator state(backend, 2);
    state().Evolve({CircuitLayout{{{"H", {{0}}}}}});
    EXPECT_THROW(state().EndPostselectedMeasurements(), std::logic_error);
    EXPECT_THROW(state().BeginPostselectedMeasurements({{{0}, 0}}), std::invalid_argument);
    state().BeginPostselectedMeasurements({{{0}, -1}});
    EXPECT_THROW(state().BeginConditionedMeasurements(), std::logic_error);
    EXPECT_THROW(state().BeginPostselectedMeasurements({}), std::logic_error);
    state().Evolve({CircuitLayout{{{"MZ", {{0}}}}, {{"CNOT", {{0}, {1}}}}}});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 0.5);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{1}, 'Z'}}}), -1.0, ROUNDING_TOLERANCE);
    state().BeginConditionedMeasurements();
    EXPECT_THROW(state().BeginPostselectedMeasurements({}), std::logic_error);
    EXPECT_TRUE(state().EndConditionedMeasurements().empty());
    state().BeginPostselectedMeasurements({});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks coordinate registration reuses allocated qubits and preserves their state.
////////////////////////////////////////////////////////////
TEST(SimulatorAllocation, RegisteringCoordinatesUsesExistingCapacity) {
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator state(backend, 3);
    state().AddQubits(QubitSet{{0}, {1}, {2}});
    EXPECT_EQ(state().GetNumQubits(), 3U);
    EXPECT_EQ(state().GetRegisteredQubits().size(), 3U);
    state().ApplyInstructionCycle({{"X", {{0}}}});
    state().AddQubits(QubitSet{{0}, {1}, {2}});
    EXPECT_EQ(state().GetNumQubits(), 3U);
    state().AddQubits(QubitSet{{3}});
    EXPECT_EQ(state().GetNumQubits(), 4U);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks one new coordinate grows a full register by exactly one qubit on every backend.
///
/// The ten-qubit register is large enough that proportional growth would add more than one qubit. The assertions
/// check the new register size, that existing IDs keep their order with the new coordinate last, and that the new
/// qubit received the X gate that introduced it.
////////////////////////////////////////////////////////////
TEST(SimulatorAllocation, NewCoordinateGrowsFullRegisterByOneQubit) {
  constexpr std::uint16_t FULL_REGISTER_QUBITS = 10;
  std::vector<QubitCoordinates> coordinates;
  for (std::uint16_t q = 0; q < FULL_REGISTER_QUBITS; ++q) {
    coordinates.push_back(QubitCoordinates{q});
  }
  const QubitCoordinates added{FULL_REGISTER_QUBITS};
  std::vector<QubitCoordinates> expected = coordinates;
  expected.push_back(added);
  for (const std::string backend : {"StateVector", "DensityMatrix", "StabilizerState", "FrameFactoredStateVector"}) {
    SCOPED_TRACE(backend);
    Simulator state(backend, FULL_REGISTER_QUBITS);
    state().RegisterQubits(coordinates);
    state().ApplyInstructionCycle({{"X", {added}}});
    EXPECT_EQ(state().GetNumQubits(), FULL_REGISTER_QUBITS + 1U);
    EXPECT_EQ(state().GetRegisteredQubits(), expected);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{added, 'Z'}}}), -1.0, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @class TestSimulatorRepetitionWidthProbe
/// @brief Exposes the allocated register width of a prepared repetition-code state.
////////////////////////////////////////////////////////////
class TestSimulatorRepetitionWidthProbe : public RepetitionCode {
  public:
    using RepetitionCode::RepetitionCode;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the simulator width retained for an ideal logical preparation.
    ///
    /// @param init Logical preparation identifying the cached ideal state.
    /// @return Allocated physical-qubit count.
    ////////////////////////////////////////////////////////////
    std::uint64_t PreparedWidth(const PauliEigenstate& init) const {
      return encodedIdealInitalizationStates.at(init)().GetNumQubits();
    }
};

////////////////////////////////////////////////////////////
/// @brief Checks repetition preparation allocates only the declared data and ancilla qubits.
////////////////////////////////////////////////////////////
TEST(SimulatorAllocation, RepetitionAllocatesOnlyDataAndAncillaQubits) {
  for (const std::size_t distance : {3U, 5U}) {
    TestSimulatorRepetitionWidthProbe encoding("Z|" + std::to_string(distance));
    Noise noise("Depolarizing[CodeCapacity]", {0.001, 0.001, 1});
    const PauliEigenstate init{{{0}, {'Z', true}}};
    encoding.Initialize(
        {{"one", {{{"I", {{0}}}}}}},
        {{init, {{{false, {{{0}, 'Z'}}}, "one"}}}},
        noise,
        false,
        false,
        "StabilizerState");
    std::cout << "repetition distance=" << distance << " declared=" << encoding.GetEncodedQubitCount()
              << " allocated=" << encoding.PreparedWidth(init) << '\n';
    EXPECT_EQ(encoding.PreparedWidth(init), 2 * distance - 1);
  }
}
