////////////////////////////////////////////////////////////
/// @file test_quest_kraus_conversion_performance.cpp
/// @brief Profiles QuEST localized-noise evolution overhead.
///
/// Writes timing tables under RESULTS_PATH/CollatedData/Performance/QuestKrausConversion/.
/// Run: ./build/FaultSimTests --gtest_filter='QuestKrausConversionPerformance.*'
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/DensityMatrix.hpp>
#include <Simulation/Simulator/StateVector.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <test_paths.hpp>

#include <quest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

double MedianSeconds(
    const std::function<void()>& fn,
    int warmupIterations,
    int sampleIterations) {
  for (int i = 0; i < warmupIterations; ++i) {
    fn();
  }
  std::vector<double> samples;
  samples.reserve(sampleIterations);
  for (int i = 0; i < sampleIterations; ++i) {
    const auto start = std::chrono::high_resolution_clock::now();
    fn();
    const auto end = std::chrono::high_resolution_clock::now();
    samples.push_back(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9);
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

CircuitLayout BuildIdentityCycles(
    int numQubits,
    int depth) {
  std::vector<QubitCoordinates> reg;
  reg.reserve(numQubits);
  for (int q = 0; q < numQubits; ++q) {
    reg.push_back({{static_cast<unsigned short>(q)}});
  }
  CircuitLayout layout;
  layout.reserve(depth);
  for (int d = 0; d < depth; ++d) {
    layout.push_back({{"H", reg}});
  }
  return layout;
}

void InitializeNoneEncodingForProfiling(
    Encoding& encoding,
    Noise& noise,
    const std::string& simulatorIdentifier,
    int numQubits,
    int circuitDepth) {
  const std::string circuitId = "Memory(+Z)";
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;

  circuitLayouts[circuitId] = BuildIdentityCycles(numQubits, circuitDepth);
  PauliEigenstate init;
  for (int q = 0; q < numQubits; ++q) {
    init[{static_cast<unsigned short>(q)}] = {'Z', true};
  }
  initObs[init] = {{PauliOperator{false, {}}, circuitId}};
  logicalQubits[circuitId] = {};
  for (int q = 0; q < numQubits; ++q) {
    logicalQubits[circuitId].push_back({{static_cast<unsigned short>(q)}});
  }
  circuitInfo[circuitId] = numQubits;

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 0);
}

}  // namespace

TEST(QuestKrausConversionPerformance, MicroAndIntegrationProfile) {
  ApplyTestPathRedirects();

  constexpr int warmup = 3;
  constexpr int integrationSamples = 15;
  constexpr int numQubitsIntegration = 7;
  constexpr int circuitDepth = 30;

  const std::tuple<double, double, int> noiseRange{1e-3, 1e-3, 1};
  Noise gateLevelNoise("Unitary(Z)[GateLevel]", noiseRange);
  Encoding encoding("None", "StateVector");
  InitializeNoneEncodingForProfiling(
      encoding, gateLevelNoise, "StateVector", numQubitsIntegration, circuitDepth);

  const auto& schedule = gateLevelNoise.localization().GetEncodedLocalizedSchedule();
  const std::size_t totalLocalizedApplies = schedule.size();
  const std::size_t scheduleEntriesPerCycle =
      circuitDepth > 0 ? (totalLocalizedApplies + circuitDepth - 1) / circuitDepth
                       : totalLocalizedApplies;

  const CircuitLayout body =
      BuildIdentityCycles(numQubitsIntegration, circuitDepth);
  const SampledFaultConfiguration emptyFaultConfiguration;

  const double secondsSvEvolveNoise = MedianSeconds(
      [&]() {
        StateVector state(numQubitsIntegration);
        state.Evolve({body}, emptyFaultConfiguration, gateLevelNoise);
      },
      warmup,
      integrationSamples);

  const double secondsSvEvolveGatesOnly = MedianSeconds(
      [&]() {
        StateVector state(numQubitsIntegration);
        state.Evolve({body});
      },
      warmup,
      integrationSamples);

  const double secondsDmEvolveNoise = MedianSeconds(
      [&]() {
        DensityMatrix state(numQubitsIntegration);
        state.Evolve({body}, emptyFaultConfiguration, gateLevelNoise);
      },
      warmup,
      integrationSamples);

  const double localizedOverheadSv =
      std::max(0.0, secondsSvEvolveNoise - secondsSvEvolveGatesOnly);
  const double nsPerLocalizedFromEvolveSv =
      totalLocalizedApplies > 0
          ? (localizedOverheadSv / static_cast<double>(totalLocalizedApplies)) * 1e9
          : 0.0;

  const std::filesystem::path outDir =
      RESULTS_PATH / "CollatedData" / "Performance" / "QuestKrausConversion";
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
  report << "StateVector_localized_overhead_per_slot_from_evolve_ns "
         << nsPerLocalizedFromEvolveSv << "\n";
  report << "DensityMatrix_Evolve_with_noise_s " << secondsDmEvolveNoise << "\n";

  SUCCEED();
}
