////////////////////////////////////////////////////////////
/// @file test_encoding_random_ideal_observable.cpp
/// @brief Pairwise ideal observable checks for random logical circuits across encodings.
///
/// Runs the same random logical circuits with different encodings and compares
/// ideal observable results. Shared circuit inputs separate encoding/readout
/// disagreements from differences in random circuit generation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/CircuitBase.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Backend used by this validation fixture.
////////////////////////////////////////////////////////////
constexpr const char* SIMULATOR_IDENTIFIER = "StabilizerState";

////////////////////////////////////////////////////////////
/// @brief Code-capacity depolarizing scheme used for ideal checks.
////////////////////////////////////////////////////////////
constexpr const char* NO_FAULT_NOISE_SCHEME = "Depolarizing[CodeCapacity]";

////////////////////////////////////////////////////////////
/// @brief Number of cycles in generated comparison circuits.
////////////////////////////////////////////////////////////
constexpr std::size_t RANDOM_CIRCUIT_DEPTH = 4;

////////////////////////////////////////////////////////////
/// @brief Probability that a free qubit of a generated cycle starts a CNOT with another free qubit.
////////////////////////////////////////////////////////////
constexpr double CNOT_PROBABILITY = 0.35;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for expectation comparisons.
////////////////////////////////////////////////////////////
constexpr double EXPECTATION_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @class TestEncodingRandomIdealObservableIdealExpectationProbeCircuit
/// @brief Minimal circuit subclass exposing ideal-observable calculations to tests.
////////////////////////////////////////////////////////////
class TestEncodingRandomIdealObservableIdealExpectationProbeCircuit : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherits circuit construction for the ideal-expectation probe.
    ///
    /// @copydetails CircuitBase::CircuitBase
    ////////////////////////////////////////////////////////////
    using CircuitBase::CircuitBase;

    ////////////////////////////////////////////////////////////
    /// @brief Copies this probe through its base-class ownership interface.
    ///
    /// @return Independent heap-allocated copy of the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override {
      return std::make_unique<TestEncodingRandomIdealObservableIdealExpectationProbeCircuit>(*this);
    }
};

////////////////////////////////////////////////////////////
/// @brief Generates a seeded H/I/CNOT workload for ideal-observable comparisons.
///
/// Draws only through DrawUnitInterval() and DrawIndex() on std::mt19937_64, with a Fisher-Yates qubit order, so a
/// seed gives the same circuit with every standard library.
///
/// @param numQubits Number of qubits in the test register.
/// @param depth Number of circuit cycles.
/// @param seed Seed for this generated test case.
/// @return Clifford layout; rejects zero width or depth.
/// @throws std::invalid_argument If @p numQubits or @p depth is zero.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingRandomIdealObservableGenerateSeededRandomCliffordCircuit(
    std::size_t numQubits,
    std::size_t depth,
    std::uint32_t seed) {
  if (numQubits == 0 || depth == 0) {
    throw std::invalid_argument("GenerateSeededRandomCliffordCircuit: invalid circuit shape");
  }

  std::mt19937_64 rng(seed);
  const std::size_t qubitCount = numQubits;
  const std::size_t circuitDepth = depth;

  CircuitLayout layout;
  layout.reserve(circuitDepth);
  bool emittedCnot = false;

  for (std::size_t cycleIndex = 0; cycleIndex < circuitDepth; ++cycleIndex) {
    InstructionCycle cycle;
    std::vector<std::size_t> qubitOrder(qubitCount);
    std::iota(qubitOrder.begin(), qubitOrder.end(), std::size_t{0});
    for (std::size_t remaining = qubitCount; remaining > 1; --remaining) {
      std::swap(qubitOrder[remaining - 1], qubitOrder[DrawIndex(rng, remaining)]);
    }

    std::vector<bool> occupied(qubitCount, false);
    for (const std::size_t qubit : qubitOrder) {
      if (occupied[qubit]) {
        continue;
      }

      if (qubitCount > 1 && DrawUnitInterval(rng) < CNOT_PROBABILITY) {
        std::vector<std::size_t> candidates;
        candidates.reserve(qubitCount - 1U);
        for (std::size_t other = 0; other < qubitCount; ++other) {
          if (other != qubit && !occupied[other]) {
            candidates.push_back(other);
          }
        }
        if (!candidates.empty()) {
          const std::size_t partner = candidates[DrawIndex(rng, candidates.size())];
          const bool qubitIsControl = (DrawIndex(rng, 2) == 1);
          cycle["CNOT"].push_back(EncodeFlatQubitIndex(qubitIsControl ? qubit : partner));
          cycle["CNOT"].push_back(EncodeFlatQubitIndex(qubitIsControl ? partner : qubit));
          occupied[qubit] = true;
          occupied[partner] = true;
          emittedCnot = true;
          continue;
        }
      }

      cycle[(DrawIndex(rng, 2) == 1) ? "H" : "I"].push_back(EncodeFlatQubitIndex(qubit));
      occupied[qubit] = true;
    }
    layout.push_back(std::move(cycle));
  }

  if (qubitCount > 1 && !emittedCnot) {
    layout.front().clear();
    layout.front()["CNOT"] = {EncodeFlatQubitIndex(0), EncodeFlatQubitIndex(1)};
    for (std::size_t qubit = 2; qubit < qubitCount; ++qubit) {
      layout.front()["I"].push_back(EncodeFlatQubitIndex(qubit));
    }
  }

  return layout;
}

////////////////////////////////////////////////////////////
/// @brief Explicitly prepares each logical qubit in +Z.
///
/// @param numQubits Number of qubits in the test register.
/// @return Register-wide initialization map.
////////////////////////////////////////////////////////////
static PauliEigenstate TestEncodingRandomIdealObservableMakePlusZInitialization(std::size_t numQubits) {
  PauliEigenstate initialization;
  for (std::size_t qubit = 0; qubit < numQubits; ++qubit) {
    initialization[EncodeFlatQubitIndex(qubit)] = {'Z', true};
  }
  return initialization;
}

////////////////////////////////////////////////////////////
/// @brief Samples a signed full-support X/Z Pauli projector label with DrawIndex() on std::mt19937_64.
///
/// @param numQubits Number of qubits in the test register.
/// @param seed Seed for this generated test case.
/// @return Seeded Pauli observable.
////////////////////////////////////////////////////////////
static PauliOperator TestEncodingRandomIdealObservableGenerateSeededPauliProjector(
    std::size_t numQubits,
    std::uint32_t seed) {
  std::mt19937_64 rng(seed);
  PauliOperator observable{(DrawIndex(rng, 2) == 1), {}};
  for (std::size_t qubit = 0; qubit < numQubits; ++qubit) {
    observable.second[EncodeFlatQubitIndex(qubit)] = ((DrawIndex(rng, 2) == 0) ? 'X' : 'Z');
  }
  return observable;
}

////////////////////////////////////////////////////////////
/// @brief Combines a test-pair label and register width into a circuit identifier.
///
/// @param pairName Label identifying the compared test family.
/// @param numQubits Number of qubits in the test register.
/// @return Identifier unique to the pair and width.
////////////////////////////////////////////////////////////
static std::string TestEncodingRandomIdealObservableCircuitIdFor(const std::string& pairName, std::size_t numQubits) {
  return pairName + "_RandomN" + std::to_string(numQubits);
}

////////////////////////////////////////////////////////////
/// @brief Initializes a probe circuit and reads its ideal observable expectation.
///
/// @param circuitId Circuit identifier.
/// @param logicalCircuit Logical instruction layout.
/// @param initialization Logical preparation map.
/// @param observable Signed logical Pauli observable.
/// @param encodingScheme Encoding identifier.
/// @return Ideal expectation for the selected encoding and logical circuit.
/// @throws std::runtime_error If no ideal expectation is stored for @p circuitId.
////////////////////////////////////////////////////////////
static double TestEncodingRandomIdealObservableComputeIdealObservableExpectation(
    const std::string& circuitId,
    const CircuitLayout& logicalCircuit,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    const std::string& encodingScheme) {
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, logicalCircuit}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitId}}}};

  TestEncodingRandomIdealObservableIdealExpectationProbeCircuit probe(
      circuitId,
      NO_FAULT_NOISE_SCHEME,
      std::tuple<double, double, std::size_t>{0.0, 0.0, 1},
      DEFAULT_PHYSICAL_METRIC,
      encodingScheme,
      {},  // Ideal-expectation probe; no recovery is performed.
      true);
  probe.Setup(circuitLayouts, initializationObservableConfigs, false, false, SIMULATOR_IDENTIFIER);

  const auto& idealExpectations = probe.GetIdealCircuitObservableExpectation();
  const auto expectationIt = idealExpectations.find(circuitId);
  if (expectationIt == idealExpectations.end()) {
    throw std::runtime_error("missing ideal expectation for circuit: " + circuitId);
  }
  return expectationIt->second;
}

////////////////////////////////////////////////////////////
/// @brief Compares ideal observable expectations against direct encoding on seeded small circuits.
///
/// @param pairName Label identifying the compared test family.
/// @param encodingSchemes Encoding identifiers compared against the direct baseline.
/// @param baseSeed Base seed for the circuit/observable cases.
////////////////////////////////////////////////////////////
static void TestEncodingRandomIdealObservableExpectEncodingMatchesNoneForSeededRandomCircuits(
    const std::string& pairName,
    const std::vector<std::string>& encodingSchemes,
    std::uint32_t baseSeed) {
  for (std::size_t numQubits = 2; numQubits <= 4; ++numQubits) {
    const std::string circuitId = TestEncodingRandomIdealObservableCircuitIdFor(pairName, numQubits);
    const CircuitLayout logicalCircuit = TestEncodingRandomIdealObservableGenerateSeededRandomCliffordCircuit(
        numQubits, RANDOM_CIRCUIT_DEPTH, baseSeed + numQubits);
    const PauliEigenstate initialization = TestEncodingRandomIdealObservableMakePlusZInitialization(numQubits);
    const PauliOperator observable =
        TestEncodingRandomIdealObservableGenerateSeededPauliProjector(numQubits, baseSeed + 100U + numQubits);

    const double noneExpectation = TestEncodingRandomIdealObservableComputeIdealObservableExpectation(
        circuitId, logicalCircuit, initialization, observable, "None");

    for (const std::string& encodingScheme : encodingSchemes) {
      SCOPED_TRACE("pair=" + pairName + ", encoding=" + encodingScheme + ", numQubits=" + std::to_string(numQubits));
      const double encodedExpectation = TestEncodingRandomIdealObservableComputeIdealObservableExpectation(
          circuitId, logicalCircuit, initialization, observable, encodingScheme);
      EXPECT_NEAR(encodedExpectation, noneExpectation, EXPECTATION_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Compares surface-code and direct ideal expectations at distances 3, 5, and 7.
////////////////////////////////////////////////////////////
TEST(RandomCircuitIdealObservable, RotatedSurfaceCodeMatchesNoneAtDistances357) {
  TestEncodingRandomIdealObservableExpectEncodingMatchesNoneForSeededRandomCircuits(
      "SurfaceCodeVsNone", {"RotatedSurfaceCode(3)", "RotatedSurfaceCode(5)", "RotatedSurfaceCode(7)"}, 3100U);
}

////////////////////////////////////////////////////////////
/// @brief Verifies Steane code matches none.
////////////////////////////////////////////////////////////
TEST(RandomCircuitIdealObservable, SteaneCodeMatchesNone) {
  TestEncodingRandomIdealObservableExpectEncodingMatchesNoneForSeededRandomCircuits(
      "SteaneCodeVsNone", {"SteaneCode"}, 4100U);
}

////////////////////////////////////////////////////////////
/// @brief Compares Clifford Noise Reduction (CliNR) and direct ideal expectations for the three supplied identifiers.
////////////////////////////////////////////////////////////
TEST(RandomCircuitIdealObservable, CliNRMatchesNoneAtSubcircuitCounts246) {
  TestEncodingRandomIdealObservableExpectEncodingMatchesNoneForSeededRandomCircuits(
      "CliNRVsNone", {"CliNR(2.0|1)", "CliNR(4.0|1)", "CliNR(6.0|1)"}, 5100U);
}
