////////////////////////////////////////////////////////////
/// @file BellPair.cpp
/// @brief Bell-state preparation; readout uses the encoding-owned paths.
///
/// Implements BellPair argument validation, the H/CNOT body with optional noisy preparation and analysis cycles, and
/// the state preparation and measurement (SPAM) queries. Running the circuit stays with CircuitBase.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "BellPair.hpp"

std::pair<bool, bool> BellPair::GetBoundaryNoise(const std::string& args, const Noise& noise) {
  const auto [target, readout] = SplitStringFirstDelimiter(args, '|');
  bool noisyInit = false;
  bool noisyReadout = false;
  for (std::uint64_t q = 0; q < 2; ++q) {
    const auto qubit = EncodeFlatQubitIndex(q);
    const bool positive = ((q == 0) ? target.back() == '+' : target.starts_with("Phi"));
    const auto& reset = INITIALIZATION_OPERATIONS.at(positive ? "+Z" : "-Z");
    const std::string measurement = "M" + std::string(1, readout.empty() ? 'Z' : readout.front());
    noisyInit |= noise.localization().IsNoisyOperation({0, reset, {qubit}}, "Logical");
    noisyReadout |= noise.localization().IsNoisyOperation({3, measurement, {qubit}}, "Logical");
  }
  return {noisyInit, noisyReadout};
}

BellPair::BellPair(
    const std::string& identifier,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& encodingScheme,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    bool quickSimulation,
    NoisePlacement noisePlacement,
    double decompositionApproximationTolerance)
    : CircuitBase(
          ConstructParameterizedIdentifier(
              "BellPair",
              NormalizeArgumentFormat(ParseParameterizedIdentifier(identifier).second)),
          noiseScheme,
          noiseRange,
          physicalMetric,
          encodingScheme,
          decoderNames,
          quickSimulation,
          noisePlacement,
          decompositionApproximationTolerance) {
  const auto args = ParseParameterizedIdentifier(circuitIdentifier).second;
  const auto [target, readout] = SplitStringFirstDelimiter(args, '|');
  const auto q0 = EncodeFlatQubitIndex(0);
  const auto q1 = EncodeFlatQubitIndex(1);
  const bool plus0 = (target.back() == '+'), plus1 = target.starts_with("Phi");
  const PauliEigenstate initialization{{q0, {'Z', plus0}}, {q1, {'Z', plus1}}};
  PauliOperator observable{false, {}};
  if (!readout.empty()) {
    const char axis = readout.front();
    // YY = -XX*ZZ on the Bell basis; the sign selects target-projector success.
    observable.first = ((axis == 'X') ? !plus0 : (axis == 'Z') ? !plus1 : plus0 == plus1);
    observable.second = {{q0, axis}, {q1, axis}};
  }
  CircuitLayout body{{{"H", {q0}}}, {{"CNOT", {q0, q1}}}};
  const auto [noisyInit, noisyReadout] = GetBoundaryNoise(args, noise);
  if (noisyReadout) {
    if (readout.empty()) {
      const auto inverse = ConstructInverseCircuit(body);
      body.insert(body.end(), inverse.begin(), inverse.end());
    }
    body.push_back({{"M" + std::string(1, readout.empty() ? 'Z' : readout.front()), {q0, q1}}});
  }
  if (noisyInit) {
    InstructionCycle preparation;
    preparation[INITIALIZATION_OPERATIONS.at(plus0 ? "+Z" : "-Z")].push_back(q0);
    preparation[INITIALIZATION_OPERATIONS.at(plus1 ? "+Z" : "-Z")].push_back(q1);
    body.insert(body.begin(), std::move(preparation));
  }
  Setup(
      {{circuitIdentifier, std::move(body)}},
      {{initialization, {{observable, circuitIdentifier}}}},
      noisyInit,
      noisyReadout,
      simulatorIdentifier,
      2);
}

std::string BellPair::NormalizeArgumentFormat(const std::string& args) {
  if (args.empty()) {
    return "Phi+";
  }
  const auto [target, readout] = SplitStringFirstDelimiter(args, '|');
  if ((target != "Phi+" && target != "Phi-" && target != "Psi+" && target != "Psi-") ||
      (args.find('|') != std::string::npos && readout != "XX" && readout != "YY" && readout != "ZZ")) {
    throw std::invalid_argument(
        "BellPair: expected Phi+/Phi-/Psi+/Psi- with optional |XX, |YY or |ZZ; omit the readout for fidelity: " + args);
  }
  return target + (readout.empty() ? "" : "|" + readout);
}

std::vector<std::string> BellPair::GetComponentCircuitConfigurations(const std::string& args) {
  return {ConstructParameterizedIdentifier("BellPair", NormalizeArgumentFormat(args))};
}

std::pair<std::size_t, std::size_t> BellPair::GetLogicalQubitAndGateCount(const std::string& args) {
  NormalizeArgumentFormat(args);
  return {2, 2};
}

bool BellPair::HasSPAMErrors(const std::string& args, Noise& noise) {
  const auto [initialization, readout] = GetBoundaryNoise(NormalizeArgumentFormat(args), noise);
  return initialization || readout;
}

std::unique_ptr<CircuitBase> BellPair::Clone() const {
  return std::make_unique<BellPair>(*this);
}
