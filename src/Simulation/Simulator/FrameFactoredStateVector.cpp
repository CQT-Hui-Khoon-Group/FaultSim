////////////////////////////////////////////////////////////
/// @file FrameFactoredStateVector.cpp
/// @brief Online Clifford coordinates and coherent active-space channel evolution.
///
/// Implements frame updates, stable measurement reductions, and bounded in-place
/// kernels for the active vector. Internal coordinate changes preserve the physical
/// state and leave the logical circuit and noise schedule unchanged.
///
/// @par Approach and references
/// Based on the frame-factorization approach described by Bradley A. Chase and
/// Farrokh Labib in "Clifft: Fast Exact Simulation of Near-Clifford Quantum Circuits"
/// (2026), and the accompanying Clifft implementation. This backend adapts the
/// approach to FaultSim's online evolution, intermediate state inspection, and
/// localized Kraus-noise interface independently of Clifft's compiled sampler.
///
/// - Paper: https://arxiv.org/abs/2604.27058
/// - Reference implementation: https://github.com/unitaryfoundation/clifft
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FrameFactoredStateVector.hpp"

#include <Simulation/Noise/Noise.hpp>

#include <array>
#include <bit>
#include <cmath>

////////////////////////////////////////////////////////////
/// @brief Contributions summed in one ordinary block before StableSum merges it with compensation.
////////////////////////////////////////////////////////////
static constexpr unsigned FRAME_FACTORED_SUM_BLOCK_LENGTH = 64;

////////////////////////////////////////////////////////////
/// @brief Capacity padding factor passed to Stim when the frame tableau grows.
////////////////////////////////////////////////////////////
static constexpr double FRAME_FACTORED_TABLEAU_GROWTH_FACTOR = 1.25;

////////////////////////////////////////////////////////////
/// @brief Largest number of Pauli terms in one Kraus branch that the bounded tile kernel evaluates.
////////////////////////////////////////////////////////////
static constexpr std::size_t FRAME_FACTORED_TILE_MAX_TERMS = 16;

////////////////////////////////////////////////////////////
/// @brief Largest rank of a branch's active X masks that the bounded tile kernel evaluates.
////////////////////////////////////////////////////////////
static constexpr std::size_t FRAME_FACTORED_TILE_MAX_RANK = 4;

////////////////////////////////////////////////////////////
/// @brief Largest number of amplitudes in one tile, two to the power FRAME_FACTORED_TILE_MAX_RANK.
////////////////////////////////////////////////////////////
static constexpr std::size_t FRAME_FACTORED_TILE_MAX_SIZE = std::size_t{1} << FRAME_FACTORED_TILE_MAX_RANK;

////////////////////////////////////////////////////////////
/// @brief Entries in the per-call table of Z parities of low amplitude indices, reused across aligned chunks.
////////////////////////////////////////////////////////////
static constexpr std::size_t FRAME_FACTORED_PARITY_TABLE_SIZE = 256;

////////////////////////////////////////////////////////////
/// @brief Machine-epsilon multiple of the diagonal mass below which a two-term branch probability is recomputed
///        as a positive norm.
////////////////////////////////////////////////////////////
static constexpr double FRAME_FACTORED_PAIR_CANCELLATION_EPSILONS = 64.0;

////////////////////////////////////////////////////////////
/// @brief Machine-epsilon multiple of a probability plan's absolute product sum that bounds its cancellation error.
////////////////////////////////////////////////////////////
static constexpr double FRAME_FACTORED_PLAN_CANCELLATION_EPSILONS = 128.0;

////////////////////////////////////////////////////////////
/// @brief Random bits drawn for each uniform channel-sampling value, the width of a double's significand.
////////////////////////////////////////////////////////////
static constexpr std::size_t FRAME_FACTORED_DRAW_BITS = 53;

////////////////////////////////////////////////////////////
/// @brief 64-bit golden-ratio constant (2^64 divided by the golden ratio) that spreads each value mixed into a
///        probability plan's hash.
////////////////////////////////////////////////////////////
static constexpr std::uint64_t FRAME_FACTORED_PLAN_HASH_GOLDEN_RATIO = 0x9e3779b97f4a7c15ULL;

void StableSum::Add(const double value) {
  block += value;
  if (++count == FRAME_FACTORED_SUM_BLOCK_LENGTH) {
    Flush();
  }
}

double StableSum::Value() const {
  auto copy = *this;
  copy.Flush();
  return copy.sum + copy.correction;
}

void StableSum::Flush() {
  const double total = sum + block;
  correction += ((std::abs(sum) >= std::abs(block)) ? (sum - total) + block : (block - total) + sum);
  sum = total;
  block = 0.0;
  count = 0;
}

FrameFactoredStateVector::FrameFactoredStateVector(const std::uint64_t numQubits, std::mt19937 rng)
    : inverseFrame(Tableau::identity(numQubits)), rng(std::move(rng)) {
}

FrameFactoredStateVector::FrameFactoredStateVector(const FrameFactoredStateVector& other)
    : SimulatorBase(other),
      inverseFrame(other.inverseFrame),
      activeQubits(other.activeQubits),
      amplitudes(other.amplitudes),
      rng(other.rng) {
}

FrameFactoredStateVector& FrameFactoredStateVector::operator=(const FrameFactoredStateVector& other) {
  if (this != &other) {
    SimulatorBase::operator=(other);
    inverseFrame = other.inverseFrame;
    activeQubits = other.activeQubits;
    amplitudes = other.amplitudes;
    rng = other.rng;
    scratch.clear();
    probabilityPlans.clear();
  }
  return *this;
}

std::unique_ptr<SimulatorBase> FrameFactoredStateVector::Clone() const {
  return std::make_unique<FrameFactoredStateVector>(*this);
}

void FrameFactoredStateVector::ReseedMeasurementRNG(const std::optional<std::uint64_t> seed) {
  ReseedRandomEngine(rng, seed);
}

std::uint64_t FrameFactoredStateVector::GetNumQubits() const {
  return inverseFrame.num_qubits;
}
std::size_t FrameFactoredStateVector::GetNumActiveQubits() const {
  return activeQubits;
}

void FrameFactoredStateVector::CheckTarget(const std::uint64_t qubit) const {
  if (qubit >= GetNumQubits()) {
    throw std::out_of_range("FrameFactoredStateVector: unallocated target");
  }
}

void FrameFactoredStateVector::AddQubits(const std::uint64_t additionalQubits) {
  if (additionalQubits > std::numeric_limits<std::size_t>::max() - GetNumQubits()) {
    throw std::overflow_error("FrameFactoredStateVector: register size overflow");
  }
  inverseFrame.expand(GetNumQubits() + additionalQubits, FRAME_FACTORED_TABLEAU_GROWTH_FACTOR);
}

void FrameFactoredStateVector::H(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    CheckTarget(q);
    inverseFrame.prepend_H_XZ(q);
  }
}
void FrameFactoredStateVector::S(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    CheckTarget(q);
    inverseFrame.prepend_SQRT_Z_DAG(q);
  }
}
void FrameFactoredStateVector::X(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    CheckTarget(q);
    inverseFrame.prepend_X(q);
  }
}
void FrameFactoredStateVector::Y(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    CheckTarget(q);
    inverseFrame.prepend_Y(q);
  }
}
void FrameFactoredStateVector::Z(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    CheckTarget(q);
    inverseFrame.prepend_Z(q);
  }
}
void FrameFactoredStateVector::CNOT(const std::vector<std::uint64_t>& pairs) {
  if (pairs.size() % 2) {
    throw std::invalid_argument("FrameFactoredStateVector::CNOT: incomplete pair");
  }
  for (std::size_t i = 0; i < pairs.size(); i += 2) {
    CheckTarget(pairs[i]);
    CheckTarget(pairs[i + 1]);
    if (pairs[i] == pairs[i + 1]) {
      throw std::invalid_argument("FrameFactoredStateVector::CNOT: identical targets");
    }
    inverseFrame.prepend_ZCX(pairs[i], pairs[i + 1]);
  }
}

void FrameFactoredStateVector::ChangeCoordinates(
    const char gate,
    const std::size_t first,
    const std::size_t second,
    std::vector<Pauli>& paulis) {
  // Only one or two output bits of each generator change. Updating columns
  // directly avoids transposing all four N-by-N tableau quadrants per gate.
  const std::size_t firstByte = first >> 3;
  const std::size_t secondByte = second >> 3;
  const std::uint8_t aMask = std::uint8_t{1} << (first & 7);
  const std::uint8_t bMask = std::uint8_t{1} << (second & 7);
  // Byte access is alias-safe and avoids constructing an out-of-line bit_ref
  // for every single-bit read/write in this hot O(N) transformation.
  const auto Conjugate = [=](std::uint8_t* xs, std::uint8_t* zs) -> bool {
    const bool x = xs[firstByte] & aMask;
    const bool z = zs[firstByte] & aMask;
    if (gate == 'H') {
      if (x != z) {
        xs[firstByte] ^= aMask;
        zs[firstByte] ^= aMask;
      }
      return x && z;
    } else if (gate == 'S' || gate == 'D') {
      if (x) {
        zs[firstByte] ^= aMask;
      }
      return x && ((gate == 'S') ? z : !z);
    } else if (gate == 'X') {
      return z;
    } else if (gate == 'W') {
      const bool xx = xs[secondByte] & bMask;
      const bool zz = zs[secondByte] & bMask;
      if (x != xx) {
        xs[firstByte] ^= aMask;
        xs[secondByte] ^= bMask;
      }
      if (z != zz) {
        zs[firstByte] ^= aMask;
        zs[secondByte] ^= bMask;
      }
      return false;
    } else if (gate == 'C') {
      const bool xx = xs[secondByte] & bMask;
      const bool zz = zs[secondByte] & bMask;
      if (x) {
        xs[secondByte] ^= bMask;
      }
      if (zz) {
        zs[firstByte] ^= aMask;
      }
      return x && zz && (xx ^ z ^ true);
    } else {
      throw std::logic_error("FrameFactoredStateVector: invalid coordinate gate");
    }
  };
  for (std::size_t q = 0; q < GetNumQubits(); ++q) {
    if (Conjugate(inverseFrame.xs.xt[q].u8, inverseFrame.xs.zt[q].u8)) {
      inverseFrame.xs.signs.u8[q >> 3] ^= std::uint8_t{1} << (q & 7);
    }
    if (Conjugate(inverseFrame.zs.xt[q].u8, inverseFrame.zs.zt[q].u8)) {
      inverseFrame.zs.signs.u8[q >> 3] ^= std::uint8_t{1} << (q & 7);
    }
  }
  for (auto& p : paulis) {
    p.sign ^= Conjugate(p.xs.u8, p.zs.u8);
  }
  // Dormant-only controlled-NOT (CNOT) gates and swaps preserve |0>; no amplitude operation is needed.
  if (first >= activeQubits && (gate != 'W' || second >= activeQubits)) {
    return;
  }
  const std::size_t a = std::size_t{1} << first;
  const std::size_t b = ((gate == 'C' || gate == 'W') ? std::size_t{1} << second : 0);
  for (std::size_t i = 0; i < amplitudes.size(); ++i) {
    if (gate == 'H' && !(i & a)) {
      const auto u = amplitudes[i];
      const auto v = amplitudes[i | a];
      amplitudes[i] = (u + v) * std::sqrt(0.5);
      amplitudes[i | a] = (u - v) * std::sqrt(0.5);
    } else if ((gate == 'S' || gate == 'D') && (i & a)) {
      amplitudes[i] *= std::complex<double>{0, (gate == 'S') ? 1.0 : -1.0};
    } else if (gate == 'X' && !(i & a)) {
      std::swap(amplitudes[i], amplitudes[i | a]);
    } else if (gate == 'C' && (i & a) && !(i & b)) {
      std::swap(amplitudes[i], amplitudes[i | b]);
    } else if (gate == 'W' && !(i & a) && (i & b)) {
      std::swap(amplitudes[i], amplitudes[i ^ a ^ b]);
    }
  }
}

void FrameFactoredStateVector::Promote(std::vector<Pauli>& paulis) {
  auto targetSize = amplitudes.size();
  for (std::size_t term = 0; term < paulis.size(); ++term) {
    std::size_t pivot = activeQubits;
    while (pivot < GetNumQubits() && !std::as_const(paulis[term]).xs[pivot]) {
      ++pivot;
    }
    if (pivot == GetNumQubits()) {
      continue;
    }
    if (activeQubits + 1 >= std::numeric_limits<std::size_t>::digits || targetSize > amplitudes.max_size() / 2) {
      throw std::length_error("FrameFactoredStateVector: active vector capacity exceeded");
    }
    if (pivot != activeQubits) {
      ChangeCoordinates('W', pivot, activeQubits, paulis);
    }
    for (std::size_t q = activeQubits + 1; q < GetNumQubits(); ++q) {
      if (std::as_const(paulis[term]).xs[q]) {
        ChangeCoordinates('C', activeQubits, q, paulis);
      }
    }
    targetSize *= 2;
    ++activeQubits;
  }
  // Every coordinate operation above acts only on axes that are still zero.
  // Materialize all required axes together, avoiding intermediate allocations
  // when one coherent operator introduces several independent directions.
  amplitudes.resize(targetSize, 0.0);
}

double FrameFactoredStateVector::Expectation(const Pauli& pauli) const {
  for (std::size_t q = activeQubits; q < GetNumQubits(); ++q) {
    if (pauli.xs[q]) {
      return 0.0;
    }
  }
  std::size_t x = 0;
  std::size_t z = 0;
  for (std::size_t q = 0; q < activeQubits; ++q) {
    if (pauli.xs[q]) {
      x |= std::size_t{1} << q;
    }
    if (pauli.zs[q]) {
      z |= std::size_t{1} << q;
    }
  }
  const auto phase = PAULI_PHASES[std::popcount(x & z) & 3] * (pauli.sign ? -1.0 : 1.0);
  if (x == 0) {
    StableSum result;
    for (std::size_t i = 0; i < amplitudes.size(); ++i) {
      const double weight = std::norm(amplitudes[i]);
      result.Add((std::popcount(i & z) & 1) ? -weight : weight);
    }
    return phase.real() * result.Value();
  }
  // Hermiticity makes paired contributions complex conjugates. Evaluate each
  // pair once, using only the real or imaginary component selected by P.
  const auto pivot = std::size_t{1} << std::countr_zero(x);
  const auto Accumulate = [&]<bool imaginary>() {
    StableSum result;
    for (std::size_t block = 0; block < amplitudes.size(); block += 2 * pivot) {
      for (std::size_t i = block; i < block + pivot; ++i) {
        const auto& u = amplitudes[i];
        const auto& v = amplitudes[i ^ x];
        const double value =
            (imaginary ? v.real() * u.imag() - v.imag() * u.real() : v.real() * u.real() + v.imag() * u.imag());
        result.Add((std::popcount(i & z) & 1) ? -value : value);
      }
    }
    return result.Value();
  };
  return (phase.imag() == 0) ? 2.0 * phase.real() * Accumulate.template operator()<false>()
                             : -2.0 * phase.imag() * Accumulate.template operator()<true>();
}

double FrameFactoredStateVector::PeekPauliExpectation(const PauliOperator& pauli) const {
  // Registering a previously unseen coordinate follows the existing direct-backend contract.
  auto& self = *const_cast<FrameFactoredStateVector*>(this);
  for (const auto& [coordinate, letter] : pauli.second) {
    if (letter != 'I') {
      self.GetQubitID(coordinate);
    }
  }
  Pauli physical(GetNumQubits());
  for (const auto& [coordinate, letter] : pauli.second) {
    if (letter == 'I') {
      continue;
    }
    if (letter != 'X' && letter != 'Y' && letter != 'Z') {
      throw std::invalid_argument("FrameFactoredStateVector: invalid Pauli letter");
    }
    const auto q = qubitCoordinateToID.at(coordinate);
    physical.xs[q] = (letter != 'Z');
    physical.zs[q] = (letter != 'X');
  }
  return Expectation(inverseFrame(physical));
}

std::vector<std::int8_t> FrameFactoredStateVector::MZ(const std::vector<std::uint64_t>& qubits) {
  std::vector<std::int8_t> results;
  results.reserve(qubits.size());
  for (const auto target : qubits) {
    CheckTarget(target);
    Pauli pauli(inverseFrame.zs[target]);
    const double expectation = Expectation(pauli);
    const double plus = (1.0 + expectation) * 0.5;
    const double minus = (1.0 - expectation) * 0.5;
    const auto control = PrepareMeasurement(plus, minus, target);
    std::int8_t outcome = 1;
    if (control.forcedMeasurementEigenvalue) {
      outcome = *control.forcedMeasurementEigenvalue;
    } else if (plus <= MEASUREMENT_BRANCH_TOLERANCE) {
      outcome = -1;
    } else if (minus > MEASUREMENT_BRANCH_TOLERANCE) {
      outcome = (std::bernoulli_distribution(std::clamp(minus, 0.0, 1.0))(rng) ? -1 : 1);
    }
    ProjectPauli(std::move(pauli), outcome);
    results.push_back(CompleteMeasurement(control, outcome, plus, minus, target));
  }
  return results;
}

void FrameFactoredStateVector::ProjectPauli(Pauli pauli, const std::int8_t outcome) {
  std::vector<Pauli> paulis;
  paulis.push_back(std::move(pauli));
  Promote(paulis);
  std::size_t pivot = activeQubits;
  for (std::size_t q = 0; q < activeQubits; ++q) {
    if (paulis.front().xs[q] || paulis.front().zs[q]) {
      pivot = q;
    }
    if (paulis.front().xs[q]) {
      if (paulis.front().zs[q]) {
        ChangeCoordinates('D', q, 0, paulis);
      }
      ChangeCoordinates('H', q, 0, paulis);
    }
  }
  if (pivot != activeQubits) {
    for (std::size_t q = 0; q < activeQubits; ++q) {
      if (q != pivot && paulis.front().zs[q]) {
        ChangeCoordinates('C', q, pivot, paulis);
      }
    }
    const auto last = activeQubits - 1;
    if (pivot != last) {
      ChangeCoordinates('W', pivot, last, paulis);
    }
    const bool one = (outcome < 0) ^ paulis.front().sign;
    const std::size_t half = amplitudes.size() / 2;
    // Normalize the surviving amplitudes by their actual mass. Using (1 +/-
    // expectation)/2 here amplifies reduction error when conditioning on a
    // small branch, even if the sampling probability was accurate enough.
    StableSum mass;
    for (std::size_t i = 0; i < half; ++i) {
      mass.Add(std::norm(amplitudes[i + (one ? half : 0)]));
    }
    const double probability = mass.Value();
    if (!(probability > 0) || !std::isfinite(probability)) {
      throw std::runtime_error("FrameFactoredStateVector: impossible measurement branch");
    }
    const double scale = 1.0 / std::sqrt(probability);
    for (std::size_t i = 0; i < half; ++i) {
      amplitudes[i] = amplitudes[i + (one ? half : 0)] * scale;
    }
    amplitudes.resize(half);
    --activeQubits;
    if (one) {
      ChangeCoordinates('X', last, 0, paulis);
    }
  }
}

double FrameFactoredStateVector::ApplySum(
    const std::vector<Pauli>& paulis,
    const std::vector<std::complex<double>>& coefficients,
    const std::size_t begin,
    const std::size_t end,
    const bool write) {
  // A mapped m-qubit operator has at most 2m independent X masks. Enumerate
  // their disjoint exclusive-OR (XOR) orbits, gathering each orbit before any in-place writes.
  // Probability evaluation uses the same positive norm without modifying state.
  if (end - begin <= FRAME_FACTORED_TILE_MAX_TERMS) {
    std::array<std::size_t, FRAME_FACTORED_TILE_MAX_TERMS> xs{};
    std::array<std::size_t, FRAME_FACTORED_TILE_MAX_TERMS> zs{};
    std::array<std::size_t, FRAME_FACTORED_TILE_MAX_TERMS> shifts{};
    std::array<std::size_t, FRAME_FACTORED_TILE_MAX_SIZE> offsets{};
    std::array<std::complex<double>, FRAME_FACTORED_TILE_MAX_TERMS> cs{};
    std::array<std::complex<double>, FRAME_FACTORED_TILE_MAX_SIZE> input{};
    std::array<std::complex<double>, FRAME_FACTORED_TILE_MAX_SIZE> output{};
    std::array<std::size_t, std::numeric_limits<std::size_t>::digits> basis{};
    std::size_t rank = 0;
    std::size_t pivots = 0;
    for (std::size_t t = begin; t < end; ++t) {
      const auto k = t - begin;
      for (std::size_t q = 0; q < activeQubits; ++q) {
        if (paulis[t].xs[q]) {
          xs[k] |= std::size_t{1} << q;
        }
        if (paulis[t].zs[q]) {
          zs[k] |= std::size_t{1} << q;
        }
      }
      cs[k] = coefficients[t] * PAULI_PHASES[std::popcount(xs[k] & zs[k]) & 3] * (paulis[t].sign ? -1.0 : 1.0);
      auto mask = xs[k];
      while (mask) {
        const auto pivot = std::countr_zero(mask);
        if (basis[pivot]) {
          mask ^= basis[pivot];
        } else {
          basis[pivot] = mask;
          pivots |= std::size_t{1} << pivot;
          ++rank;
          break;
        }
      }
    }
    if (rank <= FRAME_FACTORED_TILE_MAX_RANK) {
      std::size_t count = 1;
      for (const auto mask : basis) {
        if (!mask) {
          continue;
        }
        for (std::size_t i = 0; i < count; ++i) {
          offsets[count + i] = offsets[i] ^ mask;
        }
        count *= 2;
      }
      std::array<std::array<std::complex<double>, FRAME_FACTORED_TILE_MAX_TERMS>, FRAME_FACTORED_TILE_MAX_SIZE>
          weights{};
      std::array<std::array<std::size_t, FRAME_FACTORED_TILE_MAX_TERMS>, FRAME_FACTORED_TILE_MAX_SIZE> sources{};
      for (std::size_t t = 0; t < end - begin; ++t) {
        while (offsets[shifts[t]] != xs[t]) {
          ++shifts[t];
        }
        for (std::size_t i = 0; i < count; ++i) {
          sources[i][t] = i ^ shifts[t];
          weights[i][t] = ((std::popcount(offsets[sources[i][t]] & zs[t]) & 1) ? -cs[t] : cs[t]);
        }
      }
      const auto freeMask = (amplitudes.size() - 1) & ~pivots;
      const auto Apply = [&]<bool real, std::size_t tileSize, std::size_t fixedTerms>() {
        const auto termCount = (fixedTerms ? fixedTerms : end - begin);
        StableSum norm;
        for (std::size_t base = 0;; base = (base - freeMask) & freeMask) {
          for (std::size_t i = 0; i < tileSize; ++i) {
            input[i] = amplitudes[base ^ offsets[i]];
          }
          std::array<double, FRAME_FACTORED_TILE_MAX_TERMS> signs{};
          for (std::size_t t = 0; t < termCount; ++t) {
            signs[t] = ((std::popcount(base & zs[t]) & 1) ? -1.0 : 1.0);
          }
          // Output-major accumulation retains each output's term order while
          // avoiding repeated scatter updates and complex multiply helpers.
          for (std::size_t i = 0; i < tileSize; ++i) {
            double re = 0.0;
            double im = 0.0;
            for (std::size_t t = 0; t < termCount; ++t) {
              const auto value = input[sources[i][t]];
              const double a = signs[t] * weights[i][t].real();
              if constexpr (real) {
                re += value.real() * a;
                im += value.imag() * a;
              } else {
                const double b = signs[t] * weights[i][t].imag();
                re += value.real() * a - value.imag() * b;
                im += value.real() * b + value.imag() * a;
              }
            }
            output[i] = {re, im};
          }
          for (std::size_t i = 0; i < tileSize; ++i) {
            norm.Add(std::norm(output[i]));
            if (write) {
              amplitudes[base ^ offsets[i]] = output[i];
            }
          }
          if (base == freeMask) {
            break;
          }
        }
        return norm.Value();
      };
      const bool real =
          std::all_of(cs.begin(), cs.begin() + (end - begin), [](const auto value) { return value.imag() == 0.0; });
      const auto Dispatch = [&]<bool real, std::size_t fixedTerms>() {
        switch (rank) {
          case 0:
            return Apply.template operator()<real, 1, fixedTerms>();
          case 1:
            return Apply.template operator()<real, 2, fixedTerms>();
          case 2:
            return Apply.template operator()<real, 4, fixedTerms>();
          case 3:
            return Apply.template operator()<real, 8, fixedTerms>();
          default:
            return Apply.template operator()<real, FRAME_FACTORED_TILE_MAX_SIZE, fixedTerms>();
        }
      };
      if (end - begin == 4) {
        return real ? Dispatch.template operator()<true, 4>() : Dispatch.template operator()<false, 4>();
      }
      return real ? Dispatch.template operator()<true, 0>() : Dispatch.template operator()<false, 0>();
    }
  }
  // Higher-arity expansions may exceed the bounded tile budget. Keep the
  // general coherent fallback; one- and two-term sums always fit above.
  scratch.assign(amplitudes.size(), 0.0);
  for (std::size_t t = begin; t < end; ++t) {
    std::size_t x = 0;
    std::size_t z = 0;
    for (std::size_t q = 0; q < activeQubits; ++q) {
      if (paulis[t].xs[q]) {
        x |= std::size_t{1} << q;
      }
      if (paulis[t].zs[q]) {
        z |= std::size_t{1} << q;
      }
    }
    const auto coefficient = coefficients[t] * PAULI_PHASES[std::popcount(x & z) & 3] * (paulis[t].sign ? -1.0 : 1.0);
    if (coefficient.imag() == 0.0) {
      const double scale = coefficient.real();
      for (std::size_t i = 0; i < amplitudes.size(); ++i) {
        scratch[i ^ x] += amplitudes[i] * ((std::popcount(i & z) & 1) ? -scale : scale);
      }
    } else {
      for (std::size_t i = 0; i < amplitudes.size(); ++i) {
        scratch[i ^ x] += amplitudes[i] * ((std::popcount(i & z) & 1) ? -coefficient : coefficient);
      }
    }
  }
  StableSum norm;
  for (const auto value : scratch) {
    norm.Add(std::norm(value));
  }
  if (write) {
    amplitudes.swap(scratch);
  }
  return norm.Value();
}

double FrameFactoredStateVector::ApplyPauliPair(
    const Pauli& pauli,
    const std::complex<double> identityCoefficient,
    const std::complex<double> pauliCoefficient) {
  std::size_t x = 0;
  std::size_t z = 0;
  for (std::size_t q = 0; q < activeQubits; ++q) {
    if (pauli.xs[q]) {
      x |= std::size_t{1} << q;
    }
    if (pauli.zs[q]) {
      z |= std::size_t{1} << q;
    }
  }
  const auto coefficient = pauliCoefficient * PAULI_PHASES[std::popcount(x & z) & 3] * (pauli.sign ? -1.0 : 1.0);
  // Aligned power-of-two chunks separate high-bit parity from a reusable
  // low-bit table, without changing pair order or stable norm accumulation.
  std::array<bool, FRAME_FACTORED_PARITY_TABLE_SIZE> parity{};
  const auto period = std::min(parity.size(), amplitudes.size());
  for (std::size_t k = 0; k < period; ++k) {
    parity[k] = std::popcount(k & z) & 1;
  }
  const auto Apply = [&]<bool imaginary>(const auto a, const auto b) {
    StableSum norm;
    if (x == 0) {
      const auto plus = [&] {
        if constexpr (imaginary) {
          return std::complex<double>{a, b};
        } else {
          return a + b;
        }
      }();
      const auto minus = [&] {
        if constexpr (imaginary) {
          return std::complex<double>{a, -b};
        } else {
          return a - b;
        }
      }();
      for (std::size_t base = 0; base < amplitudes.size(); base += period) {
        const bool high = std::popcount(base & z) & 1;
        for (std::size_t k = 0; k < period; ++k) {
          const auto i = base + k;
          amplitudes[i] *= ((high ^ parity[k]) ? minus : plus);
          norm.Add(std::norm(amplitudes[i]));
        }
      }
    } else {
      const auto pivot = std::size_t{1} << std::countr_zero(x);
      const bool flip = std::popcount(x & z) & 1;
      for (std::size_t block = 0; block < amplitudes.size(); block += 2 * pivot) {
        // Bits below pivot are absent from x, so both pair streams are
        // contiguous within this block despite arbitrary higher flip bits.
        const auto partner = block ^ x;
        const auto count = std::min(period, pivot);
        for (std::size_t start = 0; start < pivot; start += count) {
          const bool high = std::popcount((block + start) & z) & 1;
          for (std::size_t k = 0; k < count; ++k) {
            const auto offset = start + k;
            const auto i = block + offset;
            const auto j = partner + offset;
            const auto u = amplitudes[i];
            const auto v = amplitudes[j];
            const auto signedB = ((high ^ parity[k]) ? -b : b);
            if constexpr (imaginary) {
              const auto firstB = (flip ? -signedB : signedB);
              amplitudes[i] = {a * u.real() - firstB * v.imag(), a * u.imag() + firstB * v.real()};
              amplitudes[j] = {a * v.real() - signedB * u.imag(), a * v.imag() + signedB * u.real()};
            } else {
              amplitudes[i] = a * u + (flip ? -signedB : signedB) * v;
              amplitudes[j] = a * v + signedB * u;
            }
            norm.Add(std::norm(amplitudes[i]) + std::norm(amplitudes[j]));
          }
        }
      }
    }
    return norm.Value();
  };
  if (identityCoefficient.imag() == 0 && coefficient.imag() == 0) {
    return Apply.template operator()<false>(identityCoefficient.real(), coefficient.real());
  }
  if (identityCoefficient.imag() == 0 && coefficient.real() == 0) {
    return Apply.template operator()<true>(identityCoefficient.real(), coefficient.imag());
  }
  return Apply.template operator()<false>(identityCoefficient, coefficient);
}

double FrameFactoredStateVector::ChannelProbability(
    const std::vector<Pauli>& paulis,
    const std::vector<std::complex<double>>& coefficients,
    const std::size_t begin,
    const std::size_t end,
    const bool positiveOnly) {
  if (!positiveOnly && end - begin <= 2) {
    double diagonal = 0.0;
    for (std::size_t t = begin; t < end; ++t) {
      diagonal += std::norm(coefficients[t]);
    }
    if (end - begin < 2) {
      return diagonal;
    }
    Pauli product(paulis[begin]);
    const auto phase = product.ref().inplace_right_mul_returning_log_i_scalar(paulis[begin + 1]);
    // K^dagger K has only an identity and a Pauli cross term. Dormant flips
    // contribute zero through Expectation, without constructing either branch.
    const double cross = 2.0 * (std::conj(coefficients[begin]) * coefficients[begin + 1] * PAULI_PHASES[phase]).real();
    const double probability = diagonal + cross * Expectation(product);
    // Near destructive cancellation, use the positive norm computation below
    // to preserve small, nonzero branches when the operands are close.
    if (probability > FRAME_FACTORED_PAIR_CANCELLATION_EPSILONS * std::numeric_limits<double>::epsilon() * diagonal) {
      return probability;
    }
  }
  // Different dormant X masks lead to orthogonal computational-basis states.
  // Sum amplitudes within each sector before taking norms, preserving interference
  // without allocating amplitudes for sectors of branches that will not be sampled.
  std::vector<bool> used(end - begin, false);
  std::vector<Pauli> sector;
  std::vector<std::complex<double>> weights;
  StableSum probability;
  for (std::size_t first = begin; first < end; ++first) {
    if (used[first - begin]) {
      continue;
    }
    sector.clear();
    weights.clear();
    for (std::size_t term = first; term < end; ++term) {
      if (used[term - begin]) {
        continue;
      }
      bool same = true;
      unsigned dormantYs = 0;
      for (std::size_t q = activeQubits; q < GetNumQubits(); ++q) {
        if (paulis[first].xs[q] != paulis[term].xs[q]) {
          same = false;
          break;
        }
        dormantYs += (paulis[term].xs[q] && paulis[term].zs[q]);
      }
      if (!same) {
        continue;
      }
      used[term - begin] = true;
      sector.push_back(paulis[term]);
      weights.push_back(coefficients[term] * PAULI_PHASES[dormantYs & 3]);
    }
    probability.Add(ApplySum(sector, weights, 0, sector.size()));
  }
  return probability.Value();
}

FrameFactoredStateVector::Pauli FrameFactoredStateVector::MapPauli(
    const KrausPauliTerm& term,
    const std::vector<std::uint64_t>& targets) const {
  Pauli mapped(GetNumQubits());
  auto mappedRef = static_cast<stim::PauliStringRef<stim::MAX_BITWORD_WIDTH>>(mapped);
  unsigned phase = std::popcount(term.x & term.z);
  for (std::size_t q = 0; q < targets.size(); ++q) {
    const auto bit = std::size_t{1} << (targets.size() - 1 - q);
    if (term.x & bit) {
      phase += mappedRef.inplace_right_mul_returning_log_i_scalar(inverseFrame.xs[targets[q]]);
    }
    if (term.z & bit) {
      phase += mappedRef.inplace_right_mul_returning_log_i_scalar(inverseFrame.zs[targets[q]]);
    }
  }
  if (phase & 1) {
    throw std::logic_error("FrameFactoredStateVector: non-Hermitian Pauli image");
  }
  mapped.sign = bool(phase & 2);
  return mapped;
}

const FrameFactoredStateVector::ChannelPlan* FrameFactoredStateVector::GetProbabilityPlan(
    const KrausPauliExpansion& expansion,
    const std::size_t arity) {
  // The local Hermitian basis uses sixteen slots for up to two targets.
  if (arity > 2) {
    return nullptr;
  }
  std::size_t hash = arity;
  const auto Mix = [&](const std::size_t value) {
    hash ^= value + FRAME_FACTORED_PLAN_HASH_GOLDEN_RATIO + (hash << 6) + (hash >> 2);
  };
  for (const auto& branch : expansion) {
    Mix(branch.terms.size());
    for (const auto& term : branch.terms) {
      Mix(term.x);
      Mix(term.z);
      Mix(std::bit_cast<std::uint64_t>(term.coefficient.real()));
      Mix(std::bit_cast<std::uint64_t>(term.coefficient.imag()));
    }
  }
  for (auto it = probabilityPlans.rbegin(); it != probabilityPlans.rend(); ++it) {
    if (it->hash != hash || it->arity != arity || it->key.size() != expansion.size()) {
      continue;
    }
    bool equal = true;
    for (std::size_t j = 0; equal && j < expansion.size(); ++j) {
      const auto& a = it->key[j];
      const auto& b = expansion[j].terms;
      equal = (a.size() == b.size());
      for (std::size_t t = 0; equal && t < a.size(); ++t) {
        equal = (a[t].x == b[t].x && a[t].z == b[t].z && a[t].coefficient == b[t].coefficient);
      }
    }
    if (equal) {
      return &*it;
    }
  }
  ChannelPlan plan;
  plan.hash = hash;
  plan.arity = arity;
  for (const auto& branch : expansion) {
    plan.key.push_back(branch.terms);
    ProbabilityPlan effect;
    std::array<StableSum, 16> sums;
    StableSum scale;
    for (std::size_t i = 0; i < branch.terms.size(); ++i) {
      const auto& a = branch.terms[i];
      sums[0].Add(std::norm(a.coefficient));
      scale.Add(std::norm(a.coefficient));
      for (std::size_t j = i + 1; j < branch.terms.size(); ++j) {
        const auto& b = branch.terms[j];
        const auto x = a.x ^ b.x;
        const auto z = a.z ^ b.z;
        const unsigned phase = std::popcount(a.x & a.z) + std::popcount(b.x & b.z) + 2 * std::popcount(a.z & b.x) + 4 -
            std::popcount(x & z);
        const auto product = std::conj(a.coefficient) * b.coefficient;
        sums[x | (z << arity)].Add(2.0 * (product * PAULI_PHASES[phase & 3]).real());
        scale.Add(2.0 * std::abs(product));
      }
    }
    effect.scale = scale.Value();
    const auto mask = (std::size_t{1} << arity) - 1;
    for (std::size_t index = 0; index < (std::size_t{1} << (2 * arity)); ++index) {
      const double coefficient = sums[index].Value();
      if (coefficient != 0.0) {
        effect.terms.push_back({index & mask, index >> arity, coefficient});
      }
    }
    plan.branches.push_back(std::move(effect));
  }
  probabilityPlans.push_back(std::move(plan));
  return &probabilityPlans.back();
}

double FrameFactoredStateVector::EvaluateProbability(
    const ProbabilityPlan& plan,
    const std::vector<std::uint64_t>& targets,
    std::array<double, 16>& moments,
    std::uint16_t& validMoments) const {
  // Only this branch's missing moments are evaluated. A later branch can reuse
  // them, but ApplyChannel discards this workspace before any state mutation.
  std::array<std::optional<Pauli>, 16> mapped;
  std::array<std::size_t, 16> xs{};
  std::array<std::size_t, 16> zs{};
  std::array<std::size_t, 16> indices{};
  std::array<std::complex<double>, 16> signs{};
  std::size_t count = 0;
  for (const auto& term : plan.terms) {
    const auto index = term.x | (term.z << targets.size());
    if (validMoments & (std::uint16_t{1} << index)) {
      continue;
    }
    auto pauli = MapPauli(term, targets);
    bool dormantFlip = false;
    for (std::size_t q = activeQubits; q < GetNumQubits(); ++q) {
      dormantFlip |= bool(pauli.xs[q]);
    }
    if (dormantFlip) {
      moments[index] = 0.0;
      validMoments |= std::uint16_t{1} << index;
      continue;
    }
    for (std::size_t q = 0; q < activeQubits; ++q) {
      if (pauli.xs[q]) {
        xs[count] |= std::size_t{1} << q;
      }
      if (pauli.zs[q]) {
        zs[count] |= std::size_t{1} << q;
      }
    }
    signs[count] = PAULI_PHASES[std::popcount(xs[count] & zs[count]) & 3] * (pauli.sign ? -1.0 : 1.0);
    indices[count] = index;
    mapped[count++] = std::move(pauli);
  }
  std::array<bool, 16> done{};
  for (std::size_t first = 0; first < count; ++first) {
    if (done[first]) {
      continue;
    }
    std::array<std::size_t, 16> group{};
    std::size_t size = 0;
    for (std::size_t next = first; next < count; ++next) {
      if (xs[next] == xs[first]) {
        group[size++] = next;
        done[next] = true;
      }
    }
    if (size == 1) {
      moments[indices[first]] = Expectation(*mapped[first]);
      validMoments |= std::uint16_t{1} << indices[first];
      continue;
    }
    const auto Evaluate = [&]<std::size_t fixedSize>() {
      // Common two/four-moment batches expose independent accumulators to the
      // compiler without changing the contribution order within each moment.
      const auto batchSize = (fixedSize ? fixedSize : size);
      std::array<StableSum, fixedSize ? fixedSize : 16> sums;
      const auto x = xs[first];
      if (x == 0) {
        for (std::size_t i = 0; i < amplitudes.size(); ++i) {
          const double weight = std::norm(amplitudes[i]);
          for (std::size_t k = 0; k < batchSize; ++k) {
            sums[k].Add((std::popcount(i & zs[group[k]]) & 1) ? -weight : weight);
          }
        }
      } else {
        const auto pivot = std::size_t{1} << std::countr_zero(x);
        for (std::size_t block = 0; block < amplitudes.size(); block += 2 * pivot) {
          for (std::size_t i = block; i < block + pivot; ++i) {
            const auto& u = amplitudes[i];
            const auto& v = amplitudes[i ^ x];
            const double real = v.real() * u.real() + v.imag() * u.imag();
            const double imaginary = v.real() * u.imag() - v.imag() * u.real();
            for (std::size_t k = 0; k < batchSize; ++k) {
              const auto member = group[k];
              const double value = ((signs[member].imag() == 0.0) ? real : imaginary);
              sums[k].Add((std::popcount(i & zs[member]) & 1) ? -value : value);
            }
          }
        }
      }
      for (std::size_t k = 0; k < batchSize; ++k) {
        const auto member = group[k];
        const auto sign = signs[member];
        const double scale = ((x == 0) ? sign.real() : (sign.imag() == 0.0) ? 2.0 * sign.real() : -2.0 * sign.imag());
        moments[indices[member]] = scale * sums[k].Value();
        validMoments |= std::uint16_t{1} << indices[member];
      }
    };
    if (size == 2) {
      Evaluate.template operator()<2>();
    } else if (size == 4) {
      Evaluate.template operator()<4>();
    } else {
      Evaluate.template operator()<0>();
    }
  }
  StableSum probability;
  for (const auto& term : plan.terms) {
    probability.Add(term.coefficient.real() * moments[term.x | (term.z << targets.size())]);
  }
  return probability.Value();
}

void FrameFactoredStateVector::ApplyPhysicalPauli(
    const KrausPauliTerm& term,
    const std::vector<std::uint64_t>& targets) {
  for (std::size_t q = 0; q < targets.size(); ++q) {
    const auto bit = std::size_t{1} << (targets.size() - 1 - q);
    if ((term.x & bit) && (term.z & bit)) {
      Y({targets[q]});
    } else if (term.x & bit) {
      X({targets[q]});
    } else if (term.z & bit) {
      Z({targets[q]});
    }
  }
}

void FrameFactoredStateVector::ApplyChannel(
    const KrausPauliExpansion& expansion,
    const std::vector<std::uint64_t>& targets) {
  const bool pauliChannel =
      std::all_of(expansion.begin(), expansion.end(), [](const auto& branch) { return branch.terms.size() <= 1; });
  const bool cliffordChannel = std::all_of(expansion.begin(), expansion.end(), [](const auto& branch) {
    return branch.terms.empty() || !branch.inverseCliffordImages.empty();
  });
  if (pauliChannel || cliffordChannel) {
    double draw = ((expansion.size() == 1) ? 0.0 : std::generate_canonical<double, FRAME_FACTORED_DRAW_BITS>(rng));
    double total = 0.0;
    std::optional<std::size_t> selected;
    std::optional<std::size_t> lastPositive;
    for (std::size_t j = 0; j < expansion.size(); ++j) {
      const auto& branch = expansion[j];
      const double probability =
          (branch.terms.empty()
               ? 0.0
               : (pauliChannel ? std::norm(branch.terms.front().coefficient) : branch.cliffordProbability));
      total += probability;
      if (probability == 0) {
        continue;
      }
      lastPositive = j;
      if (draw < probability) {
        selected = j;
        break;
      }
      draw -= probability;
    }
    if (!selected) {
      if (!lastPositive || std::abs(total - 1.0) > SIMULATOR_KRAUS_PROBABILITY_TOLERANCE ||
          draw > SIMULATOR_KRAUS_PROBABILITY_TOLERANCE) {
        throw std::runtime_error("FrameFactoredStateVector: incomplete Clifford channel probabilities");
      }
      selected = lastPositive;
    }
    const auto& branch = expansion[*selected];
    if (branch.terms.size() == 1) {
      ApplyPhysicalPauli(branch.terms.front(), targets);
    } else {
      Tableau local = Tableau::identity(targets.size());
      for (std::size_t generator = 0; generator < 2 * targets.size(); ++generator) {
        const auto& image = branch.inverseCliffordImages.at(generator);
        Pauli mapped(targets.size());
        mapped.sign = (image.coefficient.real() < 0);
        for (std::size_t q = 0; q < targets.size(); ++q) {
          const auto bit = std::size_t{1} << (targets.size() - 1 - q);
          mapped.xs[q] = bool(image.x & bit);
          mapped.zs[q] = bool(image.z & bit);
        }
        if (generator & 1) {
          local.zs[generator / 2] = mapped;
        } else {
          local.xs[generator / 2] = mapped;
        }
      }
      inverseFrame.inplace_scatter_prepend(local, std::vector<std::size_t>(targets.begin(), targets.end()));
    }
    return;
  }
  std::vector<Pauli> paulis;
  std::vector<std::complex<double>> coefficients;
  std::vector<std::size_t> boundaries{0};
  for (const auto& branch : expansion) {
    for (const auto& term : branch.terms) {
      paulis.push_back(MapPauli(term, targets));
      coefficients.push_back(term.coefficient);
    }
    boundaries.push_back(paulis.size());
  }
  double draw = ((expansion.size() == 1) ? 0.0 : std::generate_canonical<double, FRAME_FACTORED_DRAW_BITS>(rng));
  const double originalDraw = draw;
  const auto* plan =
      ((expansion.size() > 1 &&
        std::any_of(expansion.begin(), expansion.end(), [](const auto& branch) { return branch.terms.size() > 2; }))
           ? GetProbabilityPlan(expansion, targets.size())
           : nullptr);
  double uncertainty = 0.0;
  std::array<double, 16> moments{};
  std::uint16_t validMoments = 0;
  double total = 0.0;
  double lastProbability = 0.0;
  std::size_t lastPositive = 0;
  std::optional<std::size_t> selected;
  for (std::size_t j = 0; j < expansion.size(); ++j) {
    double probability;
    if (plan && expansion[j].terms.size() > 2 && plan->branches[j].terms.size() <= expansion[j].terms.size()) {
      const auto& effect = plan->branches[j];
      const double guard =
          FRAME_FACTORED_PLAN_CANCELLATION_EPSILONS * std::numeric_limits<double>::epsilon() * effect.scale;
      probability = EvaluateProbability(effect, targets, moments, validMoments);
      uncertainty += guard;
      if (!std::isfinite(probability) || probability <= guard || probability > 1.0 + guard) {
        probability = ChannelProbability(paulis, coefficients, boundaries[j], boundaries[j + 1], true);
      }
    } else {
      probability =
          ((expansion.size() == 1) ? 1.0 : ChannelProbability(paulis, coefficients, boundaries[j], boundaries[j + 1]));
    }
    if (uncertainty > 0 && std::abs(draw - probability) <= uncertainty) {
      // Recompute the cumulative sampling boundary from positive norms without
      // consuming another random draw. This is uncommon but matters near ties.
      StableSum preceding;
      for (std::size_t k = 0; k < j; ++k) {
        preceding.Add(ChannelProbability(paulis, coefficients, boundaries[k], boundaries[k + 1], true));
      }
      total = preceding.Value();
      draw = originalDraw - total;
      probability = ChannelProbability(paulis, coefficients, boundaries[j], boundaries[j + 1], true);
      uncertainty = 0.0;
    }
    total += probability;
    if (!std::isfinite(probability) || probability < 0 || total > 1.0 + SIMULATOR_KRAUS_PROBABILITY_TOLERANCE) {
      throw std::runtime_error("FrameFactoredStateVector: invalid Kraus probability");
    }
    if (probability == 0) {
      continue;
    }
    lastPositive = j;
    lastProbability = probability;
    if (draw < probability) {
      selected = j;
      break;
    }
    draw -= probability;
  }
  if (!selected) {
    if (lastProbability == 0 || std::abs(total - 1.0) > SIMULATOR_KRAUS_PROBABILITY_TOLERANCE ||
        draw > SIMULATOR_KRAUS_PROBABILITY_TOLERANCE) {
      throw std::runtime_error("FrameFactoredStateVector: incomplete Kraus probabilities");
    }
    selected = lastPositive;
  }
  const auto begin = boundaries[*selected];
  const auto end = boundaries[*selected + 1];
  if (end - begin == 1) {
    // A Pauli branch of an otherwise general channel still changes only the
    // physical frame. Its scalar cancels on normalization, up to global phase.
    ApplyPhysicalPauli(expansion[*selected].terms.front(), targets);
    return;
  }
  if (begin != 0 || end != paulis.size()) {
    paulis = std::vector<Pauli>(paulis.begin() + begin, paulis.begin() + end);
    coefficients = std::vector<std::complex<double>>(coefficients.begin() + begin, coefficients.begin() + end);
  }
  const bool factored = (paulis.size() > 1);
  if (factored) {
    // K = P0 sum_j a_j P0 Pj. Keep the common physical Pauli in the
    // Clifford frame; only relative flips require active amplitudes.
    for (std::size_t j = 1; j < paulis.size(); ++j) {
      Pauli product(paulis.front());
      const auto phase = product.ref().inplace_right_mul_returning_log_i_scalar(paulis[j]);
      coefficients[j] *= PAULI_PHASES[phase];
      paulis[j] = std::move(product);
    }
    paulis[0] = Pauli(GetNumQubits());
  }
  Promote(paulis);
  const double probability =
      ((paulis.size() == 2) ? ApplyPauliPair(paulis[1], coefficients[0], coefficients[1])
                            : ApplySum(paulis, coefficients, 0, paulis.size(), true));
  if (!(probability > 0) || !std::isfinite(probability)) {
    throw std::runtime_error("FrameFactoredStateVector: selected zero-probability Kraus branch");
  }
  const double scale = 1.0 / std::sqrt(probability);
  for (auto& value : amplitudes) {
    value *= scale;
  }
  if (factored) {
    ApplyPhysicalPauli(expansion[*selected].terms.front(), targets);
  }
  ContractChannelOutput(expansion[*selected], targets);
}

void FrameFactoredStateVector::ContractChannelOutput(
    const KrausPauliOperator& branch,
    const std::vector<std::uint64_t>& targets) {
  if (!branch.outputStabilizer) {
    return;
  }
  const auto& stabilizer = *branch.outputStabilizer;
  Pauli physical(GetNumQubits());
  physical.sign = (stabilizer.coefficient.real() < 0);
  for (std::size_t q = 0; q < targets.size(); ++q) {
    const auto bit = std::size_t{1} << (targets.size() - 1 - q);
    physical.xs[targets[q]] = bool(stabilizer.x & bit);
    physical.zs[targets[q]] = bool(stabilizer.z & bit);
  }
  // K K^dagger certifies this constraint without a tolerance-based inference.
  // It adds no measurement record and consumes no extra random draw.
  ProjectPauli(inverseFrame(physical), 1);
}

void FrameFactoredStateVector::ApplyLocalizedChannels(
    const Noise& noise,
    const double strength,
    const std::vector<std::size_t>& indices) {
  for (const auto index : indices) {
    const auto resolved = ResolveLocalizedChannel(noise, strength, index);
    ApplyChannel(
        *resolved.channel->GetKrausPauliExpansion(resolved.infidelity, resolved.targets.size()), resolved.targets);
  }
}

void FrameFactoredStateVector::Evolve(
    const PreparedCircuit& circuit,
    const SampledFaultConfiguration& faults,
    const Noise& noise) {
  (void)faults;
  ValidatePreparedCircuit(circuit);
  if (executionRecord) {
    RecordExecution(circuit, nullptr, &noise, noisyCycleIndex);
  }
  const double strength = std::get<0>(noise.localization().GetNoiseParameter());
  for (std::size_t i = 0; i < PreparedCircuitDepth(circuit); ++i) {
    const auto& [before, after] = noise.localization().GetEncodedLocalizedScheduleIndices(noisyCycleIndex);
    ApplyLocalizedChannels(noise, strength, before);
    ApplyPreparedCycle(circuit, i);
    ApplyLocalizedChannels(noise, strength, after);
    ++cycleIndex;
    ++noisyCycleIndex;
  }
}

void FrameFactoredStateVector::Evolve(
    const CircuitLayout& circuit,
    const SampledFaultConfiguration& faults,
    const Noise& noise) {
  Evolve(*PrepareCircuit(circuit), faults, noise);
}

void FrameFactoredStateVector::Evolve(
    const std::vector<CircuitLayout>& circuits,
    const SampledFaultConfiguration& faults,
    const Noise& noise) {
  Evolve(*PrepareCircuit(circuits), faults, noise);
}
