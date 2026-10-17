////////////////////////////////////////////////////////////
/// @file test_quest_kraus_conversion_performance.cpp
/// @brief Profiles QuEST localized-noise evolution overhead.
///
/// Writes timing tables under RESULTS_PATH/CollatedData/Performance/QuestKrausConversion/.
/// Run: ./build/FaultSimTests --gtest_filter='QuestKrausConversionPerformance.*'
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/DensityMatrix.hpp>
#include <Simulation/Simulator/StateVector.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <iomanip>
#include <quest.h>
#include <string>
#include <test_paths.hpp>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Warm up a callable and measure individual executions.
///
/// @param fn Callable being timed.
/// @param warmupIterations Number of untimed warm-up calls.
/// @param sampleIterations Number of timed calls; must be positive.
/// @return Sorted sample at index sampleIterations / 2, in seconds (upper median for an even count).
////////////////////////////////////////////////////////////
static double TestQuestKrausConversionPerformanceMedianSeconds(
    const std::function<void()>& fn,
    std::size_t warmupIterations,
    std::size_t sampleIterations) {
  for (std::size_t i = 0; i < warmupIterations; ++i) {
    fn();
  }
  std::vector<double> samples;
  samples.reserve(sampleIterations);
  for (std::size_t i = 0; i < sampleIterations; ++i) {
    const auto start = std::chrono::high_resolution_clock::now();
    fn();
    const auto end = std::chrono::high_resolution_clock::now();
    samples.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9);
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

////////////////////////////////////////////////////////////
/// @brief Build repeated register-wide Hadamard cycles for the profiling workload.
///
/// @param numQubits Number of qubits in the test register.
/// @param depth Number of circuit cycles.
/// @return Circuit containing depth register-wide Hadamard cycles.
////////////////////////////////////////////////////////////
static CircuitLayout TestQuestKrausConversionPerformanceBuildHadamardCycles(std::size_t numQubits, std::size_t depth) {
  std::vector<QubitCoordinates> reg;
  reg.reserve(numQubits);
  for (std::size_t q = 0; q < numQubits; ++q) {
    reg.push_back({{static_cast<std::uint16_t>(q)}});
  }
  CircuitLayout layout;
  layout.reserve(depth);
  for (std::size_t d = 0; d < depth; ++d) {
    layout.push_back({{"H", reg}});
  }
  return layout;
}

////////////////////////////////////////////////////////////
/// @brief Initialize the direct encoding and localized noise map for the profiling workload.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param simulatorIdentifier Simulator backend identifier.
/// @param numQubits Number of qubits in the test register.
/// @param circuitDepth Number of body cycles.
////////////////////////////////////////////////////////////
static void TestQuestKrausConversionPerformanceInitializeNoneEncodingForProfiling(
    Encoding& encoding,
    Noise& noise,
    const std::string& simulatorIdentifier,
    std::size_t numQubits,
    std::size_t circuitDepth) {
  const std::string circuitId = "Memory(+Z)";
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, std::size_t> circuitInfo;

  circuitLayouts[circuitId] = TestQuestKrausConversionPerformanceBuildHadamardCycles(numQubits, circuitDepth);
  PauliEigenstate init;
  for (std::size_t q = 0; q < numQubits; ++q) {
    init[{static_cast<std::uint16_t>(q)}] = {'Z', true};
  }
  initObs[init] = {{PauliOperator{false, {}}, circuitId}};
  logicalQubits[circuitId] = {};
  for (std::size_t q = 0; q < numQubits; ++q) {
    logicalQubits[circuitId].push_back({{static_cast<std::uint16_t>(q)}});
  }
  circuitInfo[circuitId] = numQubits;

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 0);
}

////////////////////////////////////////////////////////////
/// @brief Compare noisy and gates-only evolution timings and estimate StateVector overhead per localized slot.
////////////////////////////////////////////////////////////
TEST(QuestKrausConversionPerformance, BenchmarkNoisyEvolutionAndEstimatedPerSlotOverhead) {
  ApplyTestPathRedirects();

  constexpr std::size_t warmup = 3;
  constexpr std::size_t integrationSamples = 15;
  constexpr std::size_t numQubitsIntegration = 7;
  constexpr std::size_t circuitDepth = 30;

  const std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-3, 1};
  Noise gateLevelNoise("Unitary(Z)[GateLevel]", noiseRange);
  Encoding encoding("None", "StateVector");
  TestQuestKrausConversionPerformanceInitializeNoneEncodingForProfiling(
      encoding, gateLevelNoise, "StateVector", numQubitsIntegration, circuitDepth);

  const auto& schedule = gateLevelNoise.localization().GetEncodedLocalizedSchedule();
  const std::size_t totalLocalizedApplies = schedule.size();
  const std::size_t scheduleEntriesPerCycle =
      ((circuitDepth > 0) ? (totalLocalizedApplies + circuitDepth - 1) / circuitDepth : totalLocalizedApplies);

  const CircuitLayout body = TestQuestKrausConversionPerformanceBuildHadamardCycles(numQubitsIntegration, circuitDepth);
  const SampledFaultConfiguration emptyFaultConfiguration;

  const double secondsSvEvolveNoise = TestQuestKrausConversionPerformanceMedianSeconds(
      [&]() {
        StateVector state(numQubitsIntegration);
        state.Evolve(body, emptyFaultConfiguration, gateLevelNoise);
      },
      warmup,
      integrationSamples);

  const double secondsSvEvolveGatesOnly = TestQuestKrausConversionPerformanceMedianSeconds(
      [&]() {
        StateVector state(numQubitsIntegration);
        state.Evolve(body);
      },
      warmup,
      integrationSamples);

  const double secondsDmEvolveNoise = TestQuestKrausConversionPerformanceMedianSeconds(
      [&]() {
        DensityMatrix state(numQubitsIntegration);
        state.Evolve(body, emptyFaultConfiguration, gateLevelNoise);
      },
      warmup,
      integrationSamples);

  const double localizedOverheadSv = std::max(0.0, secondsSvEvolveNoise - secondsSvEvolveGatesOnly);
  const double nsPerLocalizedFromEvolveSv =
      ((totalLocalizedApplies > 0) ? (localizedOverheadSv / totalLocalizedApplies) * 1e9 : 0.0);

  const std::filesystem::path outDir = RESULTS_PATH / "CollatedData" / "Performance" / "QuestKrausConversion";
  std::filesystem::create_directories(outDir);
  std::ofstream report(outDir / "KrausConversion_Profile.txt");
  ASSERT_TRUE(report.is_open());
  report << std::scientific << std::setprecision(6);
  report << "# QuEST localized-noise evolution overhead profile\n";
  report << "# integration n=" << numQubitsIntegration << " depth=" << circuitDepth << "\n";
  report << "# schedule_entries_per_cycle=" << scheduleEntriesPerCycle
         << " total_localized_applies=" << totalLocalizedApplies << "\n\n";

  report << "StateVector_Evolve_with_noise_s " << secondsSvEvolveNoise << "\n";
  report << "StateVector_Evolve_gates_only_s " << secondsSvEvolveGatesOnly << "\n";
  report << "StateVector_localized_overhead_per_slot_from_evolve_ns " << nsPerLocalizedFromEvolveSv << "\n";
  report << "DensityMatrix_Evolve_with_noise_s " << secondsDmEvolveNoise << "\n";

  SUCCEED();
}
