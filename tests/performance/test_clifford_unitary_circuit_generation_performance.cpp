////////////////////////////////////////////////////////////
/// @file test_clifford_unitary_circuit_generation_performance.cpp
/// @brief Native generation benchmarks with no timing-based correctness threshold.
///
/// Measures native Clifford construction over circuit widths and records timing
/// statistics for comparison. Timing results are diagnostic artifacts, not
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
/// @brief Measure native Clifford generation at both optimization levels as register size grows.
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
