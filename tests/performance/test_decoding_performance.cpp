////////////////////////////////////////////////////////////
/// @file test_decoding_performance.cpp
/// @brief Performance benchmark for MWPM decoding on 3D detector lattices.
///
/// Builds graphlike fault-event sets from nearest-neighbor 3D detector lattices,
/// samples about 5% of detectors as defects, and measures average MWPM decode
/// runtime over repeated shots for increasing lattice sizes.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <visualization_test_theme.hpp>

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/Visualization.hpp>
#include <test_paths.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Builds a detector at one 3D lattice coordinate.
///
/// @param x X coordinate.
/// @param y Y coordinate.
/// @param z Z coordinate.
/// @return Detector keyed by the 3D coordinate at measurement cycle 0.
////////////////////////////////////////////////////////////
Detector MakeMWPMLatticeDetector(
    std::uint64_t x,
    std::uint64_t y,
    std::uint64_t z) {
  return Detector{{
      QubitCoordinates{
          static_cast<std::uint16_t>(x),
          static_cast<std::uint16_t>(y),
          static_cast<std::uint16_t>(z)},
      {0}}};
}

////////////////////////////////////////////////////////////
/// @brief Converts a flat 3D lattice node index into a detector.
///
/// @param nodeIndex Flat node index.
/// @param latticeSize Number of sites per dimension.
/// @return Detector corresponding to the flat index.
////////////////////////////////////////////////////////////
Detector MakeMWPMLatticeDetectorFromIndex(
    std::uint64_t nodeIndex,
    std::uint64_t latticeSize) {
  const std::uint64_t x = nodeIndex % latticeSize;
  const std::uint64_t y = (nodeIndex / latticeSize) % latticeSize;
  const std::uint64_t z = nodeIndex / (latticeSize * latticeSize);
  return MakeMWPMLatticeDetector(x, y, z);
}

////////////////////////////////////////////////////////////
/// @brief Builds one graphlike fault event for a detector set.
///
/// @param operationType Circuit operation label used in the location.
/// @param detectors Detectors flipped by the event outcome.
/// @return Fault event with one conditional outcome and no logical flips.
////////////////////////////////////////////////////////////
FaultEvent MakeMWPMLatticeFaultEvent(
    const std::string& operationType,
    const std::vector<Detector>& detectors) {
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, operationType, {detectors.front().begin()->first}};
  faultEvent.outcomes.push_back({0.1, detectors, {}});
  return faultEvent;
}

////////////////////////////////////////////////////////////
/// @brief Creates a nearest-neighbor 3D lattice of fault events.
///
/// Adds edges along the positive x, y, and z directions, plus one-detector
/// boundary outcomes for detectors on the outer surface.
///
/// @param latticeSize Number of detector sites per dimension.
/// @return Fault events used to construct the MWPM graph.
////////////////////////////////////////////////////////////
std::vector<FaultEvent> BuildMWPMLatticeFaultEvents(
    std::uint64_t latticeSize) {
  const std::uint64_t nodeCount = latticeSize * latticeSize * latticeSize;
  std::vector<FaultEvent> faultEvents;
  faultEvents.reserve(3 * nodeCount + 6 * latticeSize * latticeSize);

  for (std::uint64_t x = 0; x < latticeSize; ++x) {
    for (std::uint64_t y = 0; y < latticeSize; ++y) {
      for (std::uint64_t z = 0; z < latticeSize; ++z) {
        const Detector detector = MakeMWPMLatticeDetector(x, y, z);
        if (x + 1 < latticeSize) {
          faultEvents.push_back(MakeMWPMLatticeFaultEvent(
              "LatticeX",
              {detector, MakeMWPMLatticeDetector(x + 1, y, z)}));
        }
        if (y + 1 < latticeSize) {
          faultEvents.push_back(MakeMWPMLatticeFaultEvent(
              "LatticeY",
              {detector, MakeMWPMLatticeDetector(x, y + 1, z)}));
        }
        if (z + 1 < latticeSize) {
          faultEvents.push_back(MakeMWPMLatticeFaultEvent(
              "LatticeZ",
              {detector, MakeMWPMLatticeDetector(x, y, z + 1)}));
        }
        if (x == 0 || y == 0 || z == 0 ||
            x + 1 == latticeSize || y + 1 == latticeSize || z + 1 == latticeSize) {
          faultEvents.push_back(MakeMWPMLatticeFaultEvent("Boundary", {detector}));
        }
      }
    }
  }
  return faultEvents;
}

////////////////////////////////////////////////////////////
/// @brief Samples unique detectors from a lattice.
///
/// @param latticeSize Number of detector sites per dimension.
/// @param detectorCount Number of detectors to sample.
/// @param rng Random-number generator.
/// @return Sampled detector identities.
////////////////////////////////////////////////////////////
std::vector<Detector> SampleMWPMLatticeDefects(
    std::uint64_t latticeSize,
    std::uint64_t detectorCount,
    std::mt19937_64& rng) {
  const std::uint64_t nodeCount = latticeSize * latticeSize * latticeSize;
  std::vector<std::uint64_t> nodeIndices(nodeCount);
  std::iota(nodeIndices.begin(), nodeIndices.end(), 0);
  std::shuffle(nodeIndices.begin(), nodeIndices.end(), rng);

  std::vector<Detector> defects;
  defects.reserve(detectorCount);
  for (std::uint64_t defectIndex = 0; defectIndex < detectorCount; ++defectIndex) {
    defects.push_back(MakeMWPMLatticeDetectorFromIndex(nodeIndices[defectIndex], latticeSize));
  }
  return defects;
}

////////////////////////////////////////////////////////////
/// @brief Benchmark MWPM decode runtime on increasing 3D detector lattices.
///
/// For each lattice size, constructs a full nearest-neighbor 3D graph with
/// surface boundary edges, decodes 100 random shots with about 5% detector
/// activation, writes timing data, and renders a runtime plot.
////////////////////////////////////////////////////////////
TEST(DecodingPerformance, BenchmarkMWPM3DLatticeScaling) {
  ApplyTestPathRedirects();

  const bool verbose =
      (std::getenv("FAULTSIM_TEST_DEBUG") != nullptr) ||
      (std::getenv("FAULTSIM_PERF_VERBOSE") != nullptr);
  const std::vector<std::uint64_t> latticeSizes = {3, 5, 7, 9, 11, 16, 25, 35, 45, 55};
  const std::uint64_t repeatsPerSize = 100;
  const double defectFraction = 0.05;

  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "Performance" / "Decoding";
  std::filesystem::path vizDir = RESULTS_PATH / "Visualizations" / "Performance" / "Decoding";
  std::filesystem::create_directories(dataDir);
  std::filesystem::create_directories(vizDir);

  std::filesystem::path dataFile = dataDir / "MWPM_3D_Lattice_Runtime_Data.txt";
  std::ofstream dataStream(dataFile);
  ASSERT_TRUE(dataStream.is_open()) << "Failed to open benchmark output file: " << dataFile;
  dataStream << "# LatticeSize DetectorCount FaultEventCount DefectsPerDecode MeanDecodeRuntime(s)\n";
  dataStream << std::scientific << std::setprecision(15);

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  std::mt19937_64 rng(0xDEC0DEULL);
  volatile std::size_t sink = 0;

  for (const std::uint64_t latticeSize : latticeSizes) {
    const std::uint64_t detectorCount = latticeSize * latticeSize * latticeSize;
    const long long roundedDefectsPerDecode =
        std::llround(defectFraction * detectorCount);
    const std::uint64_t defectsPerDecode =
        std::max(1LL, roundedDefectsPerDecode);
    const std::vector<FaultEvent> faultEvents = BuildMWPMLatticeFaultEvents(latticeSize);
    Decoding decoding({"MWPM"});
    decoding.Initialize(faultEvents, noise);

    std::vector<double> runtimes;
    runtimes.reserve(repeatsPerSize);
    for (std::uint64_t repeat = 0; repeat < repeatsPerSize; ++repeat) {
      const std::vector<Detector> defects = SampleMWPMLatticeDefects(
          latticeSize,
          defectsPerDecode,
          rng);
      const auto start = std::chrono::high_resolution_clock::now();
      const auto result = decoding.Decode(defects);
      const auto end = std::chrono::high_resolution_clock::now();
      const double runtimeSeconds =
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9;
      runtimes.push_back(runtimeSeconds);
      sink += result.size();
    }

    const double meanRuntime =
        std::accumulate(runtimes.begin(), runtimes.end(), 0.0) / runtimes.size();
    dataStream << latticeSize
               << " " << detectorCount
               << " " << faultEvents.size()
               << " " << defectsPerDecode
               << " " << meanRuntime
               << "\n";
    dataStream.flush();

    if (verbose) {
      std::cout << "MWPM n=" << latticeSize
                << " detectors=" << detectorCount
                << " faults=" << faultEvents.size()
                << " defects=" << defectsPerDecode
                << " mean=" << meanRuntime << " s\n";
    }
  }
  (void)sink;
  dataStream.close();

  std::filesystem::path plotFile = vizDir / "MWPM_Runtime_vs_3D_LatticeSize.png";
  PlotCommandConfig plotConfig;
  plotConfig.darkMode = TEST_PLOT_DARK_MODE;
  plotConfig.plotExtension = "png";
  plotConfig.imageFilename = plotFile.string();
  plotConfig.independentVariable = "3D Lattice Side Length";
  plotConfig.dependentVariable = "Mean Decode Runtime (s)";
  plotConfig.subtitle = "MWPM Decode Runtime for 3D Detector Lattices";
  plotConfig.xLogScale = true;
  plotConfig.yLogScale = true;
  plotConfig.plotFont = "Arial,32";
  plotConfig.plotSize = "3240,1440";
  plotConfig.dataFileInfo.emplace_back(
      dataFile.string(),
      "1:5",
      "MWPM Decode",
      "#1F77B4",
      1);
  EXPECT_NO_THROW(ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig)));
}
