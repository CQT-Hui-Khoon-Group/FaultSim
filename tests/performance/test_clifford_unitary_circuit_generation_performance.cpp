////////////////////////////////////////////////////////////
/// @file test_clifford_unitary_circuit_generation_performance.cpp
/// @brief Native generation benchmarks with no timing-based correctness threshold.
///
/// Measures identifier parsing and native Clifford construction over circuit widths.
/// Records timing statistics for comparison. Results are diagnostic artifacts, not
/// machine-dependent pass/fail thresholds.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/CliffordUnitaryCircuitGeneration.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <chrono>
#include <gtest/gtest.h>
#include <iostream>
#include <string>

////////////////////////////////////////////////////////////
/// @brief Records generic identifier parsing throughput across circuit, encoding and noise inputs.
///
/// Checks the parsed values as well as recording elapsed time; there is no
/// hardware-dependent deadline. Malformed-input cases are covered by unit tests.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGenerationPerformance, IdentifierParsing) {
  const std::vector<std::pair<std::string, std::pair<std::string, std::string>>> cases = {
      {"Memory(+X)", {"Memory", "+X"}},
      {"Random(Unitary|2|1)", {"Random", "Unitary|2|1"}},
      {"RotatedSurfaceCode(5)", {"RotatedSurfaceCode", "5"}},
      {"SteaneCode(1|3)", {"SteaneCode", "1|3"}},
      {"None", {"None", ""}},
      {"Depolarizing(X:1|Y:1|Z:1)", {"Depolarizing", "X:1|Y:1|Z:1"}}};
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
    for (const auto& [input, expected] : cases) {
      const auto [name, arguments] = ParseParameterizedIdentifier(input);
      ASSERT_EQ(name, expected.first);
      ASSERT_EQ(arguments, expected.second);
    }
  }
  RecordProperty("parse_count", 1000 * static_cast<int>(cases.size()));
  RecordProperty(
      "seconds", std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()));
}

////////////////////////////////////////////////////////////
/// @brief Measures native Clifford generation at both optimization levels as register size grows.
////////////////////////////////////////////////////////////
TEST(CliffordUnitaryCircuitGenerationPerformance, LargeRegistersBothLevels) {
  for (std::uint64_t n : {128U, 256U, 512U, 1024U}) {
    const auto layers = SampleBravyiMaslovLayers(n, 20260903);
    for (unsigned int level : {0U, 1U}) {
      const auto start = std::chrono::steady_clock::now();
      const auto layout = GenerateCliffordUnitaryCircuit(n, level, 20260903);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const std::string key = "n" + std::to_string(n) + "_level" + std::to_string(level);
      RecordProperty(key + "_seconds", std::to_string(seconds));
      RecordProperty(key + "_gates", std::to_string(CountCircuitGates(layout)));
      RecordProperty(key + "_depth", std::to_string(layout.size()));
      std::cout << key << " seconds=" << seconds << " gates=" << CountCircuitGates(layout) << " depth=" << layout.size()
                << '\n';
      auto operations = ConstructCliffordCircuit(layers);
      OptimizeCliffordCircuit(n, operations, level);
      EXPECT_EQ(layout, AssignExecutionCycles(n, operations));
    }
  }
}
