////////////////////////////////////////////////////////////
/// @file OutcomeAnalysis.cpp
/// @brief Packed affine arithmetic and rank-based conditional probabilities.
///
/// Represents measurement outcomes as affine expressions over fair binary
/// variables and solves their constraints by binary elimination. This computes
/// acceptance and conditional observable probabilities without enumerating branches.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////
#include "OutcomeAnalysis.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

AffineBit AffineBit::Variable(std::size_t index) {
  AffineBit result;
  result.coefficients.resize(index / 64 + 1);
  result.coefficients[index / 64] = std::uint64_t{1} << (index % 64);
  return result;
}

AffineBit& AffineBit::operator^=(const AffineBit& other) {
  constant ^= other.constant;
  coefficients.resize(std::max(coefficients.size(), other.coefficients.size()));
  for (std::size_t i = 0; i < other.coefficients.size(); ++i) {
    coefficients[i] ^= other.coefficients[i];
  }
  while (!coefficients.empty() && coefficients.back() == 0) {
    coefficients.pop_back();
  }
  return *this;
}

std::optional<std::size_t> AffineBit::Pivot() const {
  for (std::size_t i = coefficients.size(); i > 0; --i) {
    if (coefficients[i - 1]) {
      return (i - 1) * 64 + 63 - std::countl_zero(coefficients[i - 1]);
    }
  }
  return std::nullopt;
}

void BinaryConstraints::Require(AffineBit expression, bool requiredValue) {
  expression.constant ^= requiredValue;
  while (const auto pivot = expression.Pivot()) {
    const auto found = rows.find(*pivot);
    if (found == rows.end()) {
      rows.emplace(*pivot, std::move(expression));
      return;
    }
    expression ^= found->second;
  }
  consistent &= (!expression.constant);
}

double BinaryConstraints::ProbabilityGiven(const BinaryConstraints& subset) const {
  if (!subset.IsConsistent() || Rank() < subset.Rank()) {
    throw std::logic_error("Conditional probability requires a consistent subset system.");
  }
  if (!IsConsistent()) {
    return 0.0;
  }
  const auto difference = Rank() - subset.Rank();
  if (difference > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    return 0.0;
  }
  return std::ldexp(1.0, -static_cast<int>(difference));
}

AffineBit OutcomeAnalysis::Anticommutes(std::size_t target, char basis) const {
  if (basis == 'X') {
    return z.at(target);
  }
  if (basis == 'Z') {
    return x.at(target);
  }
  if (basis == 'Y') {
    return x.at(target) ^ z.at(target);
  }
  throw std::invalid_argument("Symbolic measurement requires a Pauli basis.");
}

const AffineBit& OutcomeAnalysis::Latest(std::size_t target) const {
  if (!latest.at(target)) {
    throw std::logic_error("Missing symbolic measurement occurrence.");
  }
  return outcomes.at(*latest[target]);
}

////////////////////////////////////////////////////////////
/// @brief Combines affine parity expressions by symmetric difference.
////////////////////////////////////////////////////////////
AffineBit operator^(AffineBit left, const AffineBit& right) {
  return left ^= right;
}

bool BinaryConstraints::IsConsistent() const {
  return consistent;
}

std::size_t BinaryConstraints::Rank() const {
  return rows.size();
}

OutcomeAnalysis::OutcomeAnalysis(std::size_t qubits) {
  Resize(qubits);
}

void OutcomeAnalysis::Resize(std::size_t qubits) {
  x.resize(qubits);
  z.resize(qubits);
  latest.resize(qubits);
}

AffineBit OutcomeAnalysis::NewVariable() {
  return AffineBit::Variable(variables++);
}
