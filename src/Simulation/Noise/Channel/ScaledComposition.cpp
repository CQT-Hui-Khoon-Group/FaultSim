////////////////////////////////////////////////////////////
/// @file ScaledComposition.cpp
/// @brief Implements scaled composition and reference-infidelity calibration.
///
/// Combines ordered child channels at independently weighted reference
/// infidelities and exposes the result as one channel. The scalar strength is the
/// reference child infidelity; reported infidelity describes the composite map.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ScaledComposition.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "ChannelCalculations.hpp"

bool ScaledCompositionIsFinite(double value) {
  ////////////////////////////////////////////////////////////
  /// @brief IEEE-754 binary64 exponent-bit mask; all bits set denotes infinity or NaN.
  ////////////////////////////////////////////////////////////
  constexpr std::uint64_t exponentMask = 0x7ff0000000000000ULL;
  return (std::bit_cast<std::uint64_t>(value) & exponentMask) != exponentMask;
}

std::vector<std::string> ScaledComposition::SplitTerms(const std::string& args) {
  std::vector<std::string> terms;
  std::string term;
  int depth = 0;
  for (char c : RemoveWhitespace(args)) {
    if (c == '(') {
      ++depth;
    }
    if (c == ')' && --depth < 0) {
      throw std::invalid_argument("ScaledComposition: unmatched parenthesis.");
    }
    if (c == '|' && depth == 0) {
      terms.push_back(term);
      term.clear();
    } else {
      term += c;
    }
  }
  if (depth != 0) {
    throw std::invalid_argument("ScaledComposition: unmatched parenthesis.");
  }
  terms.push_back(term);
  return terms;
}

std::string ScaledComposition::NormalizeArgumentFormat(const std::string& args) {
  auto terms = SplitTerms(args);
  bool average = (terms.front() == "AVG");
  const bool explicitWorst = (terms.front() == "WRST");
  if (average || explicitWorst) {
    terms.erase(terms.begin());
  }
  if (terms.size() < 4 || terms.size() % 2 != 0) {
    throw std::invalid_argument("ScaledComposition: expected at least two multiplier/channel pairs.");
  }
  std::string result = (average ? "AVG|" : (explicitWorst ? "WRST|" : ""));
  bool positive = false;
  for (std::size_t i = 0; i < terms.size(); i += 2) {
    double weight = 0;
    const auto [end, error] = std::from_chars(terms[i].data(), terms[i].data() + terms[i].size(), weight);
    if (error != std::errc{} || end != terms[i].data() + terms[i].size() || !ScaledCompositionIsFinite(weight) ||
        weight < 0) {
      throw std::invalid_argument("ScaledComposition: multipliers must be finite and nonnegative.");
    }
    positive |= (weight > 0);
    const auto child = Channel::ConstructChannelIdentifier(terms[i + 1]);
    const auto [type, unused] = ParseParameterizedIdentifier(child);
    if (std::find(CHANNEL_SUBMODULES.begin(), CHANNEL_SUBMODULES.end(), type) == CHANNEL_SUBMODULES.end()) {
      throw std::invalid_argument("ScaledComposition: unknown child channel.");
    }
    char buffer[64];
    auto formatted = std::to_chars(buffer, buffer + sizeof(buffer), (weight == 0) ? 0.0 : weight);
    if (i != 0) {
      result += '|';
    }
    result.append(buffer, formatted.ptr);
    result += '|' + child;
  }
  if (!positive) {
    throw std::invalid_argument("ScaledComposition: at least one multiplier must be positive.");
  }
  return result;
}

std::string ScaledComposition::WithMetric(const std::string& args, const std::string& metric) {
  const auto terms = SplitTerms(args);
  if (terms.front() == "AVG" || terms.front() == "WRST") {
    return NormalizeArgumentFormat(args);
  }
  return NormalizeArgumentFormat(((metric == "ChannelInfidelity(AVG)") ? "AVG|" : "") + args);
}

ScaledComposition::ScaledComposition(
    const std::string& args,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& metric)
    : ChannelBase(ConstructParameterizedIdentifier("ScaledComposition", WithMetric(args, metric)), noiseRange) {
  auto terms = SplitTerms(WithMetric(args, metric));
  averageChildren = (terms.front() == "AVG");
  if (averageChildren || terms.front() == "WRST") {
    terms.erase(terms.begin());
  }
  for (std::size_t i = 0; i < terms.size(); i += 2) {
    components.emplace_back(Channel(terms[i + 1], noiseRange), std::stod(terms[i]));
  }
}

std::unique_ptr<ChannelBase> ScaledComposition::Clone() const {
  return std::make_unique<ScaledComposition>(*this);
}

bool ScaledComposition::IsUnitary() const {
  return std::all_of(components.begin(), components.end(), [](const auto& part) {
    return part.second == 0 || part.first().IsUnitary();
  });
}

Eigen::MatrixXd ScaledComposition::ComposePTM(
    const std::vector<std::pair<Channel, double>>& channels,
    std::size_t numQubits) {
  if (numQubits != 1 && numQubits != 2) {
    throw std::invalid_argument("ScaledComposition: expected one or two qubits.");
  }
  const Eigen::Index dimension = Eigen::Index{1} << (2 * numQubits);
  Eigen::MatrixXd result = Eigen::MatrixXd::Identity(dimension, dimension);
  for (const auto& [channel, infidelity] : channels) {
    result = (channel().GetPauliTransferMatrix(infidelity, numQubits) * result).eval();
  }
  return result;
}

Eigen::MatrixXd ScaledComposition::BuildPTM(double s, std::size_t numQubits) const {
  if (!ScaledCompositionIsFinite(s) || s < 0 || (numQubits != 1 && numQubits != 2)) {
    throw std::invalid_argument("ScaledComposition: invalid reference infidelity or arity.");
  }
  const Eigen::Index dimension = Eigen::Index{1} << (2 * numQubits);
  Eigen::MatrixXd result = Eigen::MatrixXd::Identity(dimension, dimension);
  for (const auto& [child, weight] : components) {
    if (weight == 0 || s == 0) {
      continue;
    }
    const double target = s * weight;
    if (!ScaledCompositionIsFinite(target) || target > 1) {
      throw std::invalid_argument("ScaledComposition: weighted child infidelity is outside [0,1].");
    }
    Eigen::MatrixXd next;
    if (averageChildren) {
      const double strength = child().ComputeChannelStrengthAtTargetAverageInfidelity(target, numQubits);
      next = ComputePauliTransferMatrix(child().GenerateKrausOperators(strength, numQubits));
    } else {
      next = child().GetPauliTransferMatrix(target, numQubits);
    }
    result = (next * result).eval();
  }
  return result;
}

std::vector<Eigen::MatrixXcd> ScaledComposition::GenerateKrausOperators(double s, std::size_t numQubits) const {
  return ConstructKrausFromChoi(ConstructChoiFromPTM(BuildPTM(s, numQubits)));
}

double ScaledComposition::GetMaximumStrength(std::size_t numQubits) const {
  if (numQubits != 1 && numQubits != 2) {
    throw std::invalid_argument("ScaledComposition: expected one or two qubits.");
  }
  if (maximumStrengths.contains(numQubits)) {
    return maximumStrengths.at(numQubits);
  }
  double bound = std::numeric_limits<double>::max();
  for (const auto& [child, weight] : components) {
    (void)child;
    if (weight > 0) {
      bound = std::min(bound, 1.0 / weight);
    }
  }
  // Restrict inverse/region construction to the initial numerically increasing
  // branch for both metrics. The strength coordinate is channel infidelity.
  double previousWrst = 0;
  double previousAverage = 0;
  double endpoint = 0;
  for (int i = 1; i <= 64; ++i) {
    const double s = bound * i / 64.0;
    try {
      const auto kraus = GenerateKrausOperators(s, numQubits);
      const double wrst = CalculateChannelInfidelity(kraus);
      const double average = CalculateAverageChannelInfidelity(kraus);
      if (wrst <= previousWrst + 1e-12 || average <= previousAverage + 1e-12) {
        break;
      }
      previousWrst = wrst;
      previousAverage = average;
      endpoint = s;
    } catch (const std::exception&) {
      break;
    }
  }
  if (endpoint == 0) {
    // A small physical domain can end before the first coarse probe.
    double probe = bound / 128.0;
    for (int i = 0; i < 40 && endpoint == 0; ++i, probe *= 0.5) {
      try {
        if (CalculateChannelInfidelity(GenerateKrausOperators(probe, numQubits)) > 1e-12) {
          endpoint = probe;
        }
      } catch (const std::exception&) {
      }
    }
  }
  if (endpoint == 0) {
    throw std::runtime_error("ScaledComposition: no nonconstant invertible strength branch.");
  }
  maximumStrengths[numQubits] = endpoint;
  return endpoint;
}

double ScaledComposition::ResolveChannelInfidelity(double s, std::size_t numQubits, const std::string& physicalMetric)
    const {
  const bool average = (physicalMetric == "ChannelInfidelity(AVG)");
  if (physicalMetric != "ChannelInfidelity" && physicalMetric != "ChannelInfidelity(WRST)" && !average) {
    throw std::invalid_argument("ScaledComposition: unsupported physical metric.");
  }
  if (average != averageChildren) {
    throw std::invalid_argument("ScaledComposition: reference metric differs from its configured child metric.");
  }
  if (!ScaledCompositionIsFinite(s) || s < 0) {
    throw std::invalid_argument("ScaledComposition: reference infidelity must be finite and nonnegative.");
  }
  if (s == 0) {
    return 0;
  }
  const auto inputLane = QuantizeDouble(s);
  const auto& resolved = cachedResolvedChannelInfidelities[physicalMetric][numQubits];
  if (resolved.contains(inputLane)) {
    return resolved.at(inputLane);
  }
  if (s > GetMaximumStrength(numQubits)) {
    throw std::invalid_argument("ScaledComposition: reference infidelity is outside its initial invertible branch.");
  }
  auto kraus = GenerateKrausOperators(s, numQubits);
  const double achieved = CalculateChannelInfidelity(kraus);
  const auto lane = QuantizeDouble(achieved);
  const auto found = cachedChannelStrengths[numQubits].find(lane);
  if (found != cachedChannelStrengths[numQubits].end() && std::abs(found->second - s) > std::max(1e-9, s * 2e-3)) {
    throw std::runtime_error("ScaledComposition: ambiguous composite infidelity on the requested strength branch.");
  }
  cachedChannelStrengths[numQubits][lane] = s;
  cachedKrausOperators[numQubits][lane] = std::move(kraus);
  cachedResolvedChannelInfidelities[physicalMetric][numQubits][inputLane] = achieved;
  return achieved;
}
