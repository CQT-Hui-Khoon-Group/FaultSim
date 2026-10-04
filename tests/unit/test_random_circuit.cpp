////////////////////////////////////////////////////////////
/// @file test_random_circuit.cpp
/// @brief Tests for Random Clifford circuit generation in FaultSim
///
/// This test file checks the Random circuit generator API, including:
/// - Parsing and normalization utilities (ParseAttributes, NormalizeArgumentFormat)
/// - Component extraction and attribute extraction helpers
/// - Random circuit generation strategies (Uniform, Brickwork)
/// - Aggregation utilities for collating component results
/// - Constructor and Clone member behaviors
/// - Native Unitary generation, with no optional runtime dependency
///
/// Tests favor black-box behavior via public interfaces and avoid modifying source files.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <stabilizer_test_helpers.hpp>
#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <test_paths.hpp>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Reads a positive integer from the environment, or returns a default.
///
/// Parses base-10; ignores invalid or non-positive values and falls back to `defaultValue`.
///
/// @param name Environment variable name (null-terminated).
/// @param defaultValue Value used when the variable is unset, empty, or not a positive integer.
/// @return Parsed positive integer, or `defaultValue`.
////////////////////////////////////////////////////////////
static std::uint64_t TestRandomCircuitStressParamFromEnv(const char* name, std::uint64_t defaultValue) {
  if (const char* s = std::getenv(name)) {
    const std::string valueText = s;
    try {
      return ParsePositiveUInt64(valueText, name);
    } catch (const std::exception&) {
    }
  }
  return defaultValue;
}

////////////////////////////////////////////////////////////
/// @brief Asserts every qubit index in `layout` lies in `[0, numQubits)`.
///
/// Uses `DecodeFlatQubitIndex` on each target coordinate list; fails the test if any index
/// is out of range.
///
/// @param layout Circuit layout to scan gate-by-gate.
/// @param numQubits Exclusive upper bound on valid flat qubit indices.
////////////////////////////////////////////////////////////
static void TestRandomCircuitExpectLayoutQubitIndicesInRange(const CircuitLayout& layout, std::uint64_t numQubits) {
  for (const auto& cycle : layout) {
    for (const auto& [op, qubits] : cycle) {
      (void)op;
      for (const auto& qc : qubits) {
        ASSERT_FALSE(qc.empty());
        const std::uint64_t flat = DecodeFlatQubitIndex(qc);
        EXPECT_LT(flat, numQubits);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Validate ParseAttributes on valid Uniform/Brickwork forms
////////////////////////////////////////////////////////////
TEST(RandomCircuit, ParseAttributes_Valid) {
  // Uniform|N|D|cid|nn
  {
    auto attrs = Random::ParseAttributes("Uniform|5|3|17|1");
    // Check presence of expected keys
    std::set<std::string> keys;
    for (auto& kv : attrs)
      keys.insert(kv.first);
    EXPECT_TRUE(keys.count("Type"));
    EXPECT_TRUE(keys.count("QubitCount"));
    EXPECT_TRUE(keys.count("Depth"));
    EXPECT_TRUE(keys.count("CircuitID"));
    EXPECT_TRUE(keys.count("NearestNeighbor"));
  }
  // Brickwork|N|D|cid
  {
    auto attrs = Random::ParseAttributes("Brickwork|4|8|21");
    std::set<std::string> keys;
    for (auto& kv : attrs)
      keys.insert(kv.first);
    EXPECT_TRUE(keys.count("Type"));
    EXPECT_TRUE(keys.count("QubitCount"));
    EXPECT_TRUE(keys.count("Depth"));
    EXPECT_TRUE(keys.count("CircuitID"));
  }
}

////////////////////////////////////////////////////////////
/// @brief ParseAttributes error handling for malformed configs
////////////////////////////////////////////////////////////
TEST(RandomCircuit, ParseAttributes_Invalid) {
  // Unknown type
  EXPECT_THROW({ (void)Random::ParseAttributes("Unknown|5|3|7"); }, std::invalid_argument);
  // Missing fields
  EXPECT_THROW({ (void)Random::ParseAttributes("Uniform|5"); }, std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Normalization accepts the supplied standard forms without throwing.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, NormalizeArgumentFormat_AcceptsStandardForms) {
  // These strings already follow the documented compact specs
  EXPECT_NO_THROW({ (void)Random::NormalizeArgumentFormat("Uniform|5|3|17|1"); });
  EXPECT_NO_THROW({ (void)Random::NormalizeArgumentFormat("Brickwork|4|8|21"); });
  EXPECT_NO_THROW({ (void)Random::NormalizeArgumentFormat("Unitary|3|42"); });
}

////////////////////////////////////////////////////////////
/// @brief Component circuit extraction for id ranges
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GetComponentCircuitConfigurations_Range) {
  // Brickwork with id range 10:12 should yield 3 component configs
  auto comps = Random::GetComponentCircuitConfigurations("Brickwork|5|6|10:12");
  ASSERT_EQ(comps.size(), 3);
  EXPECT_EQ(comps[0], "Random(Brickwork|5|6|10)");
  EXPECT_EQ(comps[1], "Random(Brickwork|5|6|11)");
  EXPECT_EQ(comps[2], "Random(Brickwork|5|6|12)");
}

////////////////////////////////////////////////////////////
/// @brief Attribute extraction for sweep factors (qubits, depth)
////////////////////////////////////////////////////////////
TEST(RandomCircuit, ExtractAttribute_QubitsAndDepth) {
  // Expect numeric extraction; identifier-without-attribute is implementation-specific
  auto [idNoQ, q] = Random::ExtractAttribute("Uniform|7|9|3|1", "QubitCount");
  EXPECT_EQ(q, 7);
  EXPECT_FALSE(idNoQ.empty());

  auto [idNoD, d] = Random::ExtractAttribute("Brickwork|5|11|2", "Depth");
  EXPECT_EQ(d, 11);
  EXPECT_FALSE(idNoD.empty());
}

////////////////////////////////////////////////////////////
/// @brief Aggregation utility (AVG) over component results
////////////////////////////////////////////////////////////
TEST(RandomCircuit, AggregateData_Average) {
  // Two components with aligned x-grids
  std::unordered_map<std::string, std::vector<std::vector<double>>> components;
  components["Brickwork|3|2|7"] = {{0.0, 0.1}, {1.0, 0.3}};  // [x, y]
  components["Brickwork|3|2|8"] = {{0.0, 0.1}, {1.0, 0.5}};

  auto agg = Random::AggregateData("Random(AVG)", components);
  ASSERT_EQ(agg.size(), 2);
  EXPECT_DOUBLE_EQ(agg[0][0], 0.0);
  EXPECT_DOUBLE_EQ(agg[0][1], 0.1);
  EXPECT_DOUBLE_EQ(agg[1][0], 1.0);
  EXPECT_DOUBLE_EQ(agg[1][1], 0.4);  // average of 0.3 and 0.5
}

////////////////////////////////////////////////////////////
/// @brief Aggregation combines estimator and finite-ensemble variance and rebuilds CIs.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, AggregateData_PropagatesVarianceAndConfidenceIntervals) {
  const double zScore = NormalDistributionQuantile(95.0);
  std::unordered_map<std::string, std::vector<std::vector<double>>> components;
  components["Brickwork|3|2|7"] = {{0.0}, {0.2}, {0.0004}, {0.2 - zScore * 0.02}, {0.2 + zScore * 0.02}};
  components["Brickwork|3|2|8"] = {{0.0}, {0.4}, {0.0009}, {0.4 - zScore * 0.03}, {0.4 + zScore * 0.03}};

  const auto agg = Random::AggregateData("Random(AVG)", components, std::tuple<int, int, int>{2, 3, 4}, 95.0);

  const double expectedMean = 0.3;
  const double withinVariance = 0.25 * (0.0004 + 0.0009);
  const double observedComponentVariance = 0.02;
  const double averageEstimatorVariance = 0.5 * (0.0004 + 0.0009);
  const double betweenMeanVariance = 0.5 * (observedComponentVariance - averageEstimatorVariance);
  const double expectedVariance = withinVariance + betweenMeanVariance;
  const double expectedHalfCI = zScore * std::sqrt(expectedVariance);

  ASSERT_EQ(agg.size(), 5u);
  ASSERT_EQ(agg[0].size(), 1u);
  EXPECT_DOUBLE_EQ(agg[1][0], expectedMean);
  EXPECT_DOUBLE_EQ(agg[2][0], expectedVariance);
  EXPECT_NEAR(agg[3][0], expectedMean - expectedHalfCI, 1e-12);
  EXPECT_NEAR(agg[4][0], expectedMean + expectedHalfCI, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Equal component means retain only within-estimator variance and asymmetric CI sides.
///
/// With two equal weights, variances and squared CI offsets scale by 1/4.
/// Equal means contribute no between-instance dispersion.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, AggregateDataEqualMeansPreservesAsymmetricUncertainty) {
  const std::unordered_map<std::string, std::vector<std::vector<double>>> components = {
      {"Brickwork|3|2|7", {{0.001}, {0.4}, {0.0004}, {0.39}, {0.43}}},
      {"Brickwork|3|2|8", {{0.001}, {0.4}, {0.0009}, {0.38}, {0.44}}}};
  const auto aggregated = Random::AggregateData("Random(AVG)", components, {2, 3, 4}, 95.0);
  ASSERT_EQ(aggregated.size(), 5u);
  for (const auto& row : aggregated) {
    ASSERT_EQ(row.size(), 1u);
  }
  EXPECT_DOUBLE_EQ(aggregated[0][0], 0.001);
  EXPECT_DOUBLE_EQ(aggregated[1][0], 0.4);
  EXPECT_NEAR(aggregated[2][0], (0.0004 + 0.0009) / 4.0, 1e-15);
  EXPECT_NEAR(aggregated[3][0], 0.4 - std::sqrt(0.01 * 0.01 + 0.02 * 0.02) / 2.0, 1e-12);
  EXPECT_NEAR(aggregated[4][0], 0.4 + std::sqrt(0.03 * 0.03 + 0.04 * 0.04) / 2.0, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Uniform layers cover each qubit once, with valid gates and ring-neighbor CNOTs.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GenerateRandomUniformCliffordCircuit_Structure) {
  int N = 5, D = 6;
  bool nn = true;
  auto layout = Random::GenerateRandomUniformCliffordCircuit(N, D, nn);
  const std::size_t expectedDepth = D;
  ASSERT_EQ(layout.size(), expectedDepth);
  for (const auto& cycle : layout) {
    std::set<std::uint64_t> used;
    for (const auto& [op, qubits] : cycle) {
      ASSERT_TRUE(op == "CNOT" || SQ_CLIFFORD_OPERATIONS.contains(op));
      if (op == "CNOT") {
        ASSERT_EQ(qubits.size() % 2, 0u);
      }
      for (std::size_t i = 0; i < qubits.size(); ++i) {
        ASSERT_FALSE(qubits[i].empty());
        const std::uint64_t q = DecodeFlatQubitIndex(qubits[i]);
        EXPECT_LT(q, N);
        EXPECT_TRUE(used.insert(q).second) << "Qubit used multiple times in a single cycle";
        if (op == "CNOT" && i % 2 == 0) {
          ASSERT_FALSE(qubits[i + 1].empty());
          const std::uint64_t q2 = DecodeFlatQubitIndex(qubits[i + 1]);
          EXPECT_TRUE((q + 1) % N == q2 || (q2 + 1) % N == q);
        }
      }
    }
    EXPECT_EQ(used.size(), N);
  }
}

////////////////////////////////////////////////////////////
/// @brief Brickwork generation preserves depth and alternates the two ring-CNOT matchings.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GenerateBrickworkCliffordCircuit_HasRequestedDepthAndValidTargets) {
  int N = 4, D = 6;
  auto layout = Random::GenerateBrickworkCliffordCircuit(N, D);
  const std::size_t expectedDepth = D;
  ASSERT_EQ(layout.size(), expectedDepth);
  // Basic sanity: each cycle has at least one operation, qubit indices in range
  for (const auto& cycle : layout) {
    ASSERT_FALSE(cycle.empty());
    for (const auto& [op, qubits] : cycle) {
      for (const auto& qc : qubits) {
        ASSERT_FALSE(qc.empty());
        EXPECT_GE(qc[0], 0);
        EXPECT_LT(qc[0], N);
      }
    }
  }
  EXPECT_EQ(layout[1], (InstructionCycle{{"CNOT", {{0}, {1}, {2}, {3}}}}));
  EXPECT_EQ(layout[3], (InstructionCycle{{"CNOT", {{1}, {2}, {3}, {0}}}}));
  EXPECT_EQ(layout[5], layout[1]);
}

////////////////////////////////////////////////////////////
/// @brief GetRandomCircuit from parsed attributes (Uniform/Brickwork)
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GetRandomCircuit_FromAttributes) {
  // Uniform
  {
    auto attrs = Random::ParseAttributes("Uniform|3|4|17|1");
    auto [layout, nq, depth] = Random::GetRandomCircuit(attrs);
    EXPECT_EQ(nq, 3);
    EXPECT_EQ(depth, 4);
    EXPECT_FALSE(layout.empty());
  }
  // Brickwork
  {
    auto attrs = Random::ParseAttributes("Brickwork|3|5|21");
    auto [layout, nq, depth] = Random::GetRandomCircuit(attrs);
    EXPECT_EQ(nq, 3);
    EXPECT_EQ(depth, 5);
    EXPECT_FALSE(layout.empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify logical qubit and gate count uses generated circuit body.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, LogicalQubitAndGateCountUsesGeneratedCircuitBody) {
  const std::string randomConfig = "Brickwork|3|5|92002";
  const auto [layout, numQubits, depth] = Random::GetRandomCircuit(Random::ParseAttributes(randomConfig));
  (void)depth;

  EXPECT_EQ(
      Random::GetLogicalQubitAndGateCount(randomConfig),
      (std::pair<std::size_t, std::size_t>{numQubits, CountCircuitGates(layout)}));
  EXPECT_EQ(
      Circuit::GetLogicalQubitAndGateCount("Random(" + randomConfig + ")"),
      (std::pair<std::size_t, std::size_t>{numQubits, CountCircuitGates(layout)}));
}

////////////////////////////////////////////////////////////
/// @brief Random circuit files are experiment-defining and survive reset-cache.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GetRandomCircuit_ResetCachePreservesRandomCacheDir) {
  std::filesystem::create_directories(GetRandomCircuitDir());
  const auto staleFile = GetRandomCircuitDir() / "stale_random_cache.bin";
  {
    std::ofstream f(staleFile, std::ios::binary);
    f << "stale";
  }
  ASSERT_TRUE(std::filesystem::exists(staleFile));

  const bool priorResetCache = RESET_CACHE;
  RESET_CACHE = true;
  auto attrs = Random::ParseAttributes("Uniform|3|2|12345|1");
  auto [layout, nq, depth] = Random::GetRandomCircuit(attrs);
  RESET_CACHE = priorResetCache;
  (void)layout;
  EXPECT_EQ(nq, 3);
  EXPECT_EQ(depth, 2);
  EXPECT_TRUE(std::filesystem::exists(staleFile));
  std::filesystem::remove(staleFile);
}

////////////////////////////////////////////////////////////
/// @brief Clear-data Random removes the selected generated circuit file before loading.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GetRandomCircuit_ClearDataRandomRegeneratesSelectedFile) {
  const auto priorTargets = CLEAR_DATA_TARGETS;
  auto attrs = Random::ParseAttributes("Uniform|3|2|1|54321");

  std::vector<std::string> filenameFields;
  filenameFields.reserve(attrs.size());
  for (const auto& [name, value] : attrs) {
    (void)(name);
    filenameFields.push_back(value);
  }
  const auto cacheFile = GetRandomCircuitDir() / (JoinStrings(filenameFields, "_") + ".bin");
  std::filesystem::create_directories(cacheFile.parent_path());
  {
    std::ofstream stale(cacheFile, std::ios::binary | std::ios::trunc);
    stale << "not a circuit layout";
  }
  ASSERT_TRUE(std::filesystem::exists(cacheFile));

  CLEAR_DATA_TARGETS.clear();
  CLEAR_DATA_TARGETS.insert("Random");
  CircuitLayout layout;
  std::uint64_t numQubits = 0;
  std::uint64_t depth = 0;
  EXPECT_NO_THROW(std::tie(layout, numQubits, depth) = Random::GetRandomCircuit(attrs));
  EXPECT_EQ(numQubits, 3);
  EXPECT_EQ(depth, 2);
  EXPECT_FALSE(layout.empty());
  EXPECT_TRUE(std::filesystem::exists(cacheFile));

  CLEAR_DATA_TARGETS = priorTargets;
}

////////////////////////////////////////////////////////////
/// @brief Member constructor: instantiate and Clone
////////////////////////////////////////////////////////////
TEST(RandomCircuit, ConstructAndClone) {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  // Use a small Uniform configuration.
  EXPECT_NO_THROW({
    Random rnd(
        "Random(Uniform|3|2|17|1)",
        "Depolarizing",
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        std::vector<std::string>{"Native"},
        "StabilizerState",
        false);
  });

  // Construct a concrete instance to test Clone
  Random rnd(
      "Random(Uniform|3|2|18|0)",
      "Depolarizing",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);
  std::unique_ptr<CircuitBase> copy = rnd.Clone();
  ASSERT_NE(copy, nullptr);
}

////////////////////////////////////////////////////////////
/// @brief GateLevel SPAM adds protocol sites without changing random bodies or ideal benchmarks.
///
/// Checks both pass-through and CliNR construction, including Bell-resource
/// preparation, check-ancilla SPAM, and teleportation readout on blocks A and B.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GateLevelSPAMPreservesIdealBenchmark) {
  const std::string randomArgs = "Brickwork|3|2|920040";
  const std::string circuitIdentifier = "Random(" + randomArgs + ")";
  const auto [body, numQubits, depth] = Random::GetRandomCircuit(Random::ParseAttributes(randomArgs));
  (void)depth;
  const std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-3, 1};
  for (const std::string encodingIdentifier : {"None", "CliNR(1|920041)"}) {
    Random ordinary(
        circuitIdentifier,
        "Depolarizing[GateLevel(1|10)]",
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        encodingIdentifier,
        {"Native"},
        "StabilizerState",
        false);
    Random spam(
        circuitIdentifier,
        "Depolarizing[GateLevel(1|10|SPAM)]",
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        encodingIdentifier,
        {"Native"},
        "StabilizerState",
        false);
    EXPECT_FALSE(Random::HasSPAMErrors(randomArgs, spam.noise));
    EXPECT_FALSE(spam.encoding().HasNoisyInitalization());
    EXPECT_FALSE(spam.encoding().HasNoisyObservables());
    EXPECT_EQ(ordinary.encoding().GetLogicalCircuit(), body);
    EXPECT_EQ(spam.encoding().GetLogicalCircuit(), body);
    const auto& encodedCircuit = spam.encoding().GetEncodedCircuit();
    EXPECT_EQ(encodedCircuit, ordinary.encoding().GetEncodedCircuit());
    EXPECT_EQ(spam.GetIdealCircuitObservableExpectation(), ordinary.GetIdealCircuitObservableExpectation());
    for (const auto& [identifier, expectation] : spam.GetIdealCircuitObservableExpectation()) {
      EXPECT_NEAR(expectation, 1.0, 1e-12) << identifier;
    }

    std::unordered_set<CircuitLocation> expectedSPAMSites;
    std::size_t cycleOffset = 0;
    for (const auto& batch : encodedCircuit) {
      std::size_t batchDepth = 0;
      for (const auto& subcircuit : batch) {
        batchDepth = std::max(batchDepth, subcircuit.size());
        for (std::size_t cycle = 0; cycle < subcircuit.size(); ++cycle) {
          for (const auto& [operation, qubits] : subcircuit[cycle]) {
            if (SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.contains(operation) ||
                SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.contains(operation)) {
              for (const auto& qubit : qubits) {
                expectedSPAMSites.insert({cycleOffset + cycle, operation, {qubit}});
              }
            }
          }
        }
      }
      cycleOffset += batchDepth;
    }
    std::unordered_set<CircuitLocation> actualSPAMSites;
    std::vector<std::pair<CircuitLocation, uint8_t>> ordinarySites;
    for (const auto& site : spam.noise.localization().GetEncodedLocalizedSchedule()) {
      if (expectedSPAMSites.contains(site.first)) {
        actualSPAMSites.insert(site.first);
      } else {
        ordinarySites.push_back(site);
      }
    }
    EXPECT_EQ(actualSPAMSites, expectedSPAMSites);
    EXPECT_EQ(ordinarySites, ordinary.noise.localization().GetEncodedLocalizedSchedule());
    EXPECT_EQ(spam.noise.localization().GetFaultLocationCount(), ordinarySites.size() + expectedSPAMSites.size());

    if (encodingIdentifier == "None") {
      EXPECT_TRUE(expectedSPAMSites.empty());
      ASSERT_EQ(encodedCircuit.size(), 1u);
    } else {
      ASSERT_EQ(encodedCircuit.size(), 4u);
      const std::size_t teleportReadoutCycle = cycleOffset - 1;
      for (const auto& qubit : GetQubitCoordinates(body)) {
        auto blockA = qubit;
        auto blockB = qubit;
        auto blockC = qubit;
        blockA.push_back(0);
        blockB.push_back(1);
        blockC.push_back(2);
        EXPECT_TRUE(actualSPAMSites.contains({0, "RX", {blockB}}));
        EXPECT_TRUE(actualSPAMSites.contains({0, "RZ", {blockC}}));
        EXPECT_TRUE(actualSPAMSites.contains({teleportReadoutCycle, "MZ", {blockA}}));
        EXPECT_TRUE(actualSPAMSites.contains({teleportReadoutCycle, "MZ", {blockB}}));
      }
      std::size_t checkResets = 0;
      std::size_t checkMeasurements = 0;
      for (const auto& location : actualSPAMSites) {
        if (location.qubits == std::vector<QubitCoordinates>{{0}}) {
          checkResets += location.operationType == "RX";
          checkMeasurements += location.operationType == "MZ";
        }
      }
      EXPECT_GT(checkResets, 0u);
      EXPECT_EQ(checkResets, checkMeasurements);
      EXPECT_EQ(actualSPAMSites.size(), 4 * numQubits + checkResets + checkMeasurements);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Native Unitary generation is mandatory; empty identity output is valid.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GenerateRandomCliffordUnitaryCircuit) {
  const auto layout = Random::GenerateRandomCliffordUnitaryCircuit(2, 1, 73);
  TestRandomCircuitExpectLayoutQubitIndicesInRange(layout, 2);
  for (const auto& cycle : layout) {
    for (const auto& [operation, qubits] : cycle) {
      (void)qubits;
      EXPECT_TRUE(operation == "H" || operation == "S" || operation == "CX");
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Random circuits round-trip via inverse Clifford (Uniform/Brickwork/Unitary)
///
/// For each generated random Clifford circuit:
/// - Create a StabilizerState with matching qubit count
/// - Evolve the state forward by the circuit
/// - Construct the inverse circuit and evolve by it
/// - Verify the final state's inner product with the initial equals one.
////////////////////////////////////////////////////////////
TEST(RandomCircuit, CliffordRoundTripWithInverse) {
  // Test matrix: (type, numQubits list, depth list (if relevant))

  ////////////////////////////////////////////////////////////
  /// @brief Circuit family and dimensions for a round-trip test case.
  ////////////////////////////////////////////////////////////
  struct Case {
      ////////////////////////////////////////////////////////////
      /// @brief Random-circuit family: Uniform, Brickwork, or Unitary.
      ////////////////////////////////////////////////////////////
      std::string type;

      ////////////////////////////////////////////////////////////
      /// @brief Register widths exercised for this family.
      ////////////////////////////////////////////////////////////
      std::vector<std::size_t> qubits;

      ////////////////////////////////////////////////////////////
      /// @brief Cycle counts; unused for the Unitary family.
      ////////////////////////////////////////////////////////////
      std::vector<std::size_t> depths;
  };
  std::vector<Case> cases = {
      {"Uniform", {1, 2, 3}, {1, 2, 3}},
      {"Brickwork", {2, 3, 4}, {2, 3, 4}},
      {"Unitary", {1, 2}, {}}  // depth not applicable
  };

  for (const auto& c : cases) {
    for (std::size_t nq : c.qubits) {
      if (c.type == "Unitary") {
        auto layout = Random::GenerateRandomCliffordUnitaryCircuit(nq, 1, 73);
        StabilizerState psi0(nq), psi(nq);
        psi = psi0;
        psi.Evolve(layout);
        auto inv = ConstructInverseCircuit(layout);
        psi.Evolve(inv);
        double ip = GetStabilizerTestOverlap(psi, psi0);
        EXPECT_NEAR(ip, 1.0, 1e-12) << "Unitary round-trip failed for nq=" << nq;

      } else if (c.type == "Uniform") {
        for (std::size_t d : c.depths) {
          for (bool nn : {false, true}) {
            auto layout = Random::GenerateRandomUniformCliffordCircuit(nq, d, nn);
            StabilizerState psi0(nq), psi(nq);
            psi = psi0;
            psi.Evolve(layout);
            auto inv = ConstructInverseCircuit(layout);
            psi.Evolve(inv);
            double ip = GetStabilizerTestOverlap(psi, psi0);
            EXPECT_NEAR(ip, 1.0, 1e-12) << "Uniform round-trip failed for nq=" << nq << ", d=" << d << ", nn=" << nn;
          }
        }
      } else if (c.type == "Brickwork") {
        for (std::size_t d : c.depths) {
          auto layout = Random::GenerateBrickworkCliffordCircuit(nq, d);
          StabilizerState psi0(nq), psi(nq);
          psi = psi0;
          psi.Evolve(layout);
          auto inv = ConstructInverseCircuit(layout);
          psi.Evolve(inv);
          double ip = GetStabilizerTestOverlap(psi, psi0);
          EXPECT_NEAR(ip, 1.0, 1e-12) << "Brickwork round-trip failed for nq=" << nq << ", d=" << d;
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Stress: generate deep layouts on many qubits (Uniform + Brickwork + GetRandomCircuit).
///
/// Defaults (`N=24`, `D=72`) keep CI/runtime reasonable. Override with environment variables:
/// `FAULTSIM_STRESS_RANDOM_N`, `FAULTSIM_STRESS_RANDOM_D` (positive integers) for heavier local runs.
/// Qubit count is clamped to [2, 512] and depth to [1, 100000].
////////////////////////////////////////////////////////////
TEST(RandomCircuit, GenerationStress_DeepManyQubits) {
  std::uint64_t nq = TestRandomCircuitStressParamFromEnv("FAULTSIM_STRESS_RANDOM_N", 24);
  std::uint64_t depth = TestRandomCircuitStressParamFromEnv("FAULTSIM_STRESS_RANDOM_D", 72);
  nq = std::clamp(nq, std::uint64_t{2}, std::uint64_t{512});
  depth = std::clamp(depth, std::uint64_t{1}, std::uint64_t{100000});
  const std::size_t expectedDepth = depth;

  auto uniformNn = Random::GenerateRandomUniformCliffordCircuit(nq, depth, true);
  ASSERT_FALSE(uniformNn.empty());
  EXPECT_LE(uniformNn.size(), expectedDepth);
  TestRandomCircuitExpectLayoutQubitIndicesInRange(uniformNn, nq);

  auto uniformAll = Random::GenerateRandomUniformCliffordCircuit(nq, depth, false);
  ASSERT_FALSE(uniformAll.empty());
  EXPECT_LE(uniformAll.size(), expectedDepth);
  TestRandomCircuitExpectLayoutQubitIndicesInRange(uniformAll, nq);

  auto brick = Random::GenerateBrickworkCliffordCircuit(nq, depth);
  ASSERT_FALSE(brick.empty());
  EXPECT_EQ(brick.size(), expectedDepth);
  TestRandomCircuitExpectLayoutQubitIndicesInRange(brick, nq);

  const std::string spec = "Uniform|" + std::to_string(nq) + "|" + std::to_string(depth) + "|908877|1";
  auto attrs = Random::ParseAttributes(spec);
  auto [viaAttrs, nParsed, dParsed] = Random::GetRandomCircuit(attrs);
  EXPECT_EQ(nParsed, nq);
  EXPECT_EQ(dParsed, depth);
  ASSERT_FALSE(viaAttrs.empty());
  TestRandomCircuitExpectLayoutQubitIndicesInRange(viaAttrs, nq);
}
