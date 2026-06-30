////////////////////////////////////////////////////////////
/// @file test_encoding_random_ideal_observable.cpp
/// @brief Pairwise ideal observable checks for random logical circuits across encodings.
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/CircuitBase.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";
constexpr const char* SIMULATOR_IDENTIFIER = "StabilizerState";
constexpr const char* NO_FAULT_NOISE_SCHEME = "Depolarizing[CodeCapacity]";
constexpr int RANDOM_CIRCUIT_DEPTH = 4;
constexpr double EXPECTATION_TOLERANCE = 1e-9;

class IdealExpectationProbeCircuit : public CircuitBase {
 public:
  using CircuitBase::CircuitBase;

  std::unique_ptr<CircuitBase> Clone() const override {
    return std::make_unique<IdealExpectationProbeCircuit>(*this);
  }
};

CircuitLayout GenerateSeededRandomCliffordCircuit(
    int numQubits,
    int depth,
    std::uint32_t seed) {
  if (numQubits < 1 || depth < 1) {
    throw std::invalid_argument("GenerateSeededRandomCliffordCircuit: invalid circuit shape");
  }

  std::mt19937 rng(seed);
  std::bernoulli_distribution chooseCnot(0.35);
  std::bernoulli_distribution chooseH(0.5);
  std::bernoulli_distribution controlCoin(0.5);

  CircuitLayout layout;
  layout.reserve(static_cast<std::size_t>(depth));
  bool emittedCnot = false;

  for (int cycleIndex = 0; cycleIndex < depth; ++cycleIndex) {
    InstructionCycle cycle;
    std::vector<int> qubitOrder(static_cast<std::size_t>(numQubits));
    std::iota(qubitOrder.begin(), qubitOrder.end(), 0);
    std::shuffle(qubitOrder.begin(), qubitOrder.end(), rng);

    std::vector<bool> occupied(static_cast<std::size_t>(numQubits), false);
    for (const int qubit : qubitOrder) {
      if (occupied[static_cast<std::size_t>(qubit)]) {
        continue;
      }

      if (numQubits > 1 && chooseCnot(rng)) {
        std::vector<int> candidates;
        candidates.reserve(static_cast<std::size_t>(numQubits - 1));
        for (int other = 0; other < numQubits; ++other) {
          if (other != qubit && !occupied[static_cast<std::size_t>(other)]) {
            candidates.push_back(other);
          }
        }
        if (!candidates.empty()) {
          std::uniform_int_distribution<std::size_t> partnerPick(0, candidates.size() - 1);
          const int partner = candidates[partnerPick(rng)];
          const bool qubitIsControl = controlCoin(rng);
          cycle["CNOT"].push_back(EncodeFlatQubitIndex(qubitIsControl ? qubit : partner));
          cycle["CNOT"].push_back(EncodeFlatQubitIndex(qubitIsControl ? partner : qubit));
          occupied[static_cast<std::size_t>(qubit)] = true;
          occupied[static_cast<std::size_t>(partner)] = true;
          emittedCnot = true;
          continue;
        }
      }

      cycle[chooseH(rng) ? "H" : "I"].push_back(EncodeFlatQubitIndex(qubit));
      occupied[static_cast<std::size_t>(qubit)] = true;
    }
    layout.push_back(std::move(cycle));
  }

  if (numQubits > 1 && !emittedCnot) {
    layout.front().clear();
    layout.front()["CNOT"] = {EncodeFlatQubitIndex(0), EncodeFlatQubitIndex(1)};
    for (int qubit = 2; qubit < numQubits; ++qubit) {
      layout.front()["I"].push_back(EncodeFlatQubitIndex(qubit));
    }
  }

  return layout;
}

PauliEigenstate MakePlusZInitialization(int numQubits) {
  PauliEigenstate initialization;
  for (int qubit = 0; qubit < numQubits; ++qubit) {
    initialization[EncodeFlatQubitIndex(qubit)] = {'Z', true};
  }
  return initialization;
}

PauliOperator GenerateSeededPauliProjector(
    int numQubits,
    std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::bernoulli_distribution signCoin(0.5);
  std::uniform_int_distribution<int> basisPick(0, 1);

  PauliOperator observable{signCoin(rng), {}};
  for (int qubit = 0; qubit < numQubits; ++qubit) {
    observable.second[EncodeFlatQubitIndex(qubit)] = basisPick(rng) == 0 ? 'X' : 'Z';
  }
  return observable;
}

std::string CircuitIdFor(
    const std::string& pairName,
    int numQubits) {
  return pairName + "_RandomN" + std::to_string(numQubits);
}

double ComputeIdealObservableExpectation(
    const std::string& circuitId,
    const CircuitLayout& logicalCircuit,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    const std::string& encodingScheme) {
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, logicalCircuit}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs = {
          {initialization, {{observable, circuitId}}}};

  IdealExpectationProbeCircuit probe(
      circuitId,
      NO_FAULT_NOISE_SCHEME,
      std::tuple<double, double, int>{0.0, 0.0, 1},
      DEFAULT_PHYSICAL_METRIC,
      encodingScheme,
      {NATIVE_DECODER_IDENTIFIER},
      SIMULATOR_IDENTIFIER,
      true);
  probe.Setup(
      circuitLayouts,
      initializationObservableConfigs,
      false,
      false,
      SIMULATOR_IDENTIFIER);

  const auto& idealExpectations = probe.GetIdealCircuitObservableExpectation();
  const auto expectationIt = idealExpectations.find(circuitId);
  if (expectationIt == idealExpectations.end()) {
    throw std::runtime_error("missing ideal expectation for circuit: " + circuitId);
  }
  return expectationIt->second;
}

void ExpectEncodingMatchesNoneForSeededRandomCircuits(
    const std::string& pairName,
    const std::vector<std::string>& encodingSchemes,
    std::uint32_t baseSeed) {
  for (int numQubits = 2; numQubits <= 4; ++numQubits) {
    const std::string circuitId = CircuitIdFor(pairName, numQubits);
    const CircuitLayout logicalCircuit = GenerateSeededRandomCliffordCircuit(
        numQubits,
        RANDOM_CIRCUIT_DEPTH,
        baseSeed + static_cast<std::uint32_t>(numQubits));
    const PauliEigenstate initialization = MakePlusZInitialization(numQubits);
    const PauliOperator observable = GenerateSeededPauliProjector(
        numQubits,
        baseSeed + 100U + static_cast<std::uint32_t>(numQubits));

    const double noneExpectation = ComputeIdealObservableExpectation(
        circuitId,
        logicalCircuit,
        initialization,
        observable,
        "None");

    for (const std::string& encodingScheme : encodingSchemes) {
      SCOPED_TRACE(
          "pair=" + pairName + ", encoding=" + encodingScheme +
          ", numQubits=" + std::to_string(numQubits));
      const double encodedExpectation = ComputeIdealObservableExpectation(
          circuitId,
          logicalCircuit,
          initialization,
          observable,
          encodingScheme);
      EXPECT_NEAR(encodedExpectation, noneExpectation, EXPECTATION_TOLERANCE);
    }
  }
}

}  // namespace

TEST(RandomCircuitIdealObservable, RotatedSurfaceCodeMatchesNoneAtDistances357) {
  ExpectEncodingMatchesNoneForSeededRandomCircuits(
      "SurfaceCodeVsNone",
      {"RotatedSurfaceCode(3)", "RotatedSurfaceCode(5)", "RotatedSurfaceCode(7)"},
      3100U);
}

TEST(RandomCircuitIdealObservable, SteaneCodeMatchesNone) {
  ExpectEncodingMatchesNoneForSeededRandomCircuits(
      "SteaneCodeVsNone",
      {"SteaneCode"},
      4100U);
}

TEST(RandomCircuitIdealObservable, CliNRMatchesNoneAtOverheads246) {
  ExpectEncodingMatchesNoneForSeededRandomCircuits(
      "CliNRVsNone",
      {"CliNR(2.0|1)", "CliNR(4.0|1)", "CliNR(6.0|1)"},
      5100U);
}
