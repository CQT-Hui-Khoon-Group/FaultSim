////////////////////////////////////////////////////////////
/// @file test_encoding_clinr.cpp
/// @brief Tests for the Clifford Noise Reduction (CliNR) encoding scheme in FaultSim
///
/// This test file checks the CliNR encoding scheme integration and behavior, including:
/// - Construction via the public Encoding application programming interface (API) with parameter parsing
/// - Initialization with logical circuit layouts and initialization/observable configurations
/// - Encoding via EncodeCircuits and running via Run under a simple noise model
/// - NormalizeArgumentFormat idempotence
/// - Signed teleport-correction equivalence for batched and individual conjugation
///
/// The tests exercise the public `Encoding` and `CliNR` API, including
/// `CliNR::ReadStabilizersFromFile` / `WriteStabilizersToFile` for the stabilizer cache format.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/CliNR.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <test_paths.hpp>
#include <unordered_map>
#include <unordered_set>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance on aggregated confidence-interval bounds recomputed in closed form.
////////////////////////////////////////////////////////////
static constexpr double AGGREGATED_BOUND_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Largest rise of the mean expectation from the lowest to the highest swept fault count.
////////////////////////////////////////////////////////////
static constexpr double FAULT_SWEEP_FINAL_MEAN_SLACK = 0.05;

////////////////////////////////////////////////////////////
/// @brief Largest least-squares slope of the mean expectation against the fault count.
////////////////////////////////////////////////////////////
static constexpr double FAULT_SWEEP_MAXIMUM_SLOPE = 0.01;

////////////////////////////////////////////////////////////
/// @brief Rejection encodings evaluate shared signed fault proposals on every state and preserve replay.
///
/// A run stops after MaxAttemptsPerTrial attempts, so a state may end a run with rejections only.
////////////////////////////////////////////////////////////
TEST(CliNRSharedProposals, PairedConfigurationsAndSeeds) {
  for (const std::string scheme : {"CliNR(1|1)", "FourTwoTwoCode(1)"}) {
    for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
      SCOPED_TRACE(scheme + " " + backend);
      Encoding encoding(scheme);
      Noise noise("AmplitudeDamping[CircuitLevel(0)]", {0.02, 0.02, 1});
      const CircuitLayout layout = {{{"H", {{0}}}}, {{"S", {{0}}}}};
      const PauliEigenstate a{{{0}, {'Z', true}}}, b{{{0}, {'X', true}}};
      encoding().Initialize(
          {{"Shared", layout}}, {{a, {{{false, {}}, "A"}}}, {b, {{{false, {}}, "B"}}}}, noise, false, false, backend);
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(0.02, 2);
      noise.localization().ConstructNoiseMap(encoding, noise);
      Decoding decoding({"Native"});
      static const std::vector<TrialData> noTrials;
      for (std::size_t run = 0; run < 24; ++run) {
        const auto result = encoding().Run(noise, decoding, backend);
        ASSERT_FALSE(result.proposalSeeds.empty());
        ASSERT_LE(result.proposalSeeds.size(), EncodingBase::GetMaximumAttemptsPerTrial());
        const auto AcceptedFor = [&](const std::string& id) -> const std::vector<TrialData>& {
          const auto decoderIt = result.acceptedTrials.find("NATIVE");
          if (decoderIt == result.acceptedTrials.end() || !decoderIt->second.contains(id)) {
            return noTrials;
          }
          return decoderIt->second.at(id);
        };
        for (const auto& proposal : result.proposalSeeds) {
          ASSERT_EQ(proposal.size(), 2U);
          std::optional<SampledFaultConfiguration> sharedFaults;
          std::optional<double> sharedWeight;
          for (const std::string id : {"A", "B"}) {
            std::size_t matches = 0;
            SampledFaultConfiguration faults;
            for (const auto& trial : AcceptedFor(id)) {
              if (trial.randomSeed != proposal.at(id)) {
                continue;
              }
              ++matches;
              faults = trial.trialFaultConfiguration.at(0);
              if (sharedWeight) {
                EXPECT_DOUBLE_EQ(trial.trialWeight, *sharedWeight);
              }
              sharedWeight = trial.trialWeight;
            }
            if (result.rejectedConfigurations.contains("NATIVE") &&
                result.rejectedConfigurations.at("NATIVE").contains(id)) {
              for (const auto& trial : result.rejectedConfigurations.at("NATIVE").at(id)) {
                if (trial.randomSeed != proposal.at(id)) {
                  continue;
                }
                ++matches;
                faults = trial.faultConfiguration;
              }
            }
            ASSERT_EQ(matches, 1U);
            if (sharedFaults) {
              EXPECT_EQ(faults, *sharedFaults);
            }
            sharedFaults = faults;
          }
        }
        for (const std::string id : {"A", "B"}) {
          const auto& accepted = AcceptedFor(id);
          if (accepted.empty()) {
            EXPECT_EQ(result.proposalSeeds.size(), EncodingBase::GetMaximumAttemptsPerTrial())
                << "a state ends a run unaccepted only after the attempt limit";
            continue;
          }
          const auto trace = encoding().ReplayTrial(id, accepted.back(), noise, decoding, backend);
          EXPECT_TRUE(trace.accepted);
          EXPECT_DOUBLE_EQ(trace.expectations.at("NATIVE"), accepted.back().trialExpectation);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @struct TestEncodingClinrFaultSweepPoint
/// @brief One point on a fault-count versus expectation sweep for CliNR integration plots.
///
/// Stores aggregate statistics over Monte Carlo shots at a fixed injected fault count.
////////////////////////////////////////////////////////////
struct TestEncodingClinrFaultSweepPoint {
    ////////////////////////////////////////////////////////////
    /// @brief Number of faults injected per trial at this sweep coordinate.
    ////////////////////////////////////////////////////////////
    std::size_t faultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Sample mean of the observed expectation over trials.
    ////////////////////////////////////////////////////////////
    double mean = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Unbiased sample variance of the expectation across trials.
    ////////////////////////////////////////////////////////////
    double variance = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Lower error-bar endpoint (mean minus one standard deviation, clamped to `[0,1]`).
    ////////////////////////////////////////////////////////////
    double lower = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Upper error-bar endpoint (mean plus one standard deviation, clamped to `[0,1]`).
    ////////////////////////////////////////////////////////////
    double upper = 0.0;
};

////////////////////////////////////////////////////////////
/// @brief Register-wide identity Clifford body for deterministic +Z native readout tests.
///
/// @param numQubits Number of logical qubit coordinates placed in each identity layer.
/// @param depth Number of identity cycles to emit.
/// @return Circuit body containing @p depth register-wide identity cycles.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingClinrBuildRegisterWideIdentityBody(std::size_t numQubits, std::size_t depth) {
  std::vector<QubitCoordinates> reg;
  reg.reserve(numQubits);
  for (std::size_t i = 0; i < numQubits; ++i) {
    reg.push_back({{static_cast<std::uint16_t>(i)}});
  }
  CircuitLayout layout;
  layout.reserve(depth);
  for (std::size_t d = 0; d < depth; ++d) {
    layout.push_back({{"I", reg}});
  }
  return layout;
}

////////////////////////////////////////////////////////////
/// @brief Runs CliNR and requires an accepted native result for the requested circuit.
///
/// @param enc The initialized encoding wrapper.
/// @param noise The initialized noise model/localization state.
/// @param circuitConfig The circuit configuration key expected in native results.
/// @param simulatorIdentifier Simulator backend used for the shot.
/// @return Accepted trials and rejected configurations from the run.
/// @throws std::runtime_error If the run has no native-decoder result or no result for @p circuitConfig.
////////////////////////////////////////////////////////////
static EncodingRunResult TestEncodingClinrRunSingleCliNRResult(
    Encoding& enc,
    Noise& noise,
    const std::string& circuitConfig,
    const std::string& simulatorIdentifier = "StabilizerState") {
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  EncodingRunResult results = enc().Run(noise, decoding, simulatorIdentifier);
  if (!results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER)) {
    throw std::runtime_error("RunSingleCliNRResult: missing native decoder key");
  }
  const auto& byCircuit = results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
  if (!byCircuit.contains(circuitConfig)) {
    throw std::runtime_error("RunSingleCliNRResult: missing circuit result for config: " + circuitConfig);
  }
  return results;
}

////////////////////////////////////////////////////////////
/// @brief Runs one CliNR shot and returns its accepted expectation.
///
/// @param enc Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param circuitConfig Circuit configuration identifier.
/// @param simulatorIdentifier Simulator backend identifier.
/// @return Runs one CliNR shot and returns its accepted expectation.
////////////////////////////////////////////////////////////
static double TestEncodingClinrRunSingleCliNRShot(
    Encoding& enc,
    Noise& noise,
    const std::string& circuitConfig,
    const std::string& simulatorIdentifier = "StabilizerState") {
  const auto results = TestEncodingClinrRunSingleCliNRResult(enc, noise, circuitConfig, simulatorIdentifier);
  return results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitConfig).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Returns the representative CliNR encoding schemes exercised in these tests.
///
/// The concrete identifiers span several stabilizer-set indices while keeping one subcircuit so
/// integration tests isolate random-set behavior from explicit body splitting.
///
/// @return Static list of CliNR encoding identifiers used by this file.
////////////////////////////////////////////////////////////
static const std::vector<std::string>& CliNREncodingSchemes() {
  static const std::vector<std::string> schemes = {"CliNR(1|1)", "CliNR(1|2)", "CliNR(1|3)"};
  return schemes;
}

////////////////////////////////////////////////////////////
/// @brief Test-local anticommutation check for Pauli operators.
///
/// @param left First Pauli operator.
/// @param right Second Pauli operator.
/// @return True when the two operators overlap on an odd number of anticommuting Pauli pairs.
////////////////////////////////////////////////////////////
static bool TestEncodingClinrTestPaulisHaveOddOverlap(const PauliOperator& left, const PauliOperator& right) {
  int anticommutingPairs = 0;
  for (const auto& [qubit, leftPauli] : left.second) {
    const auto rightIt = right.second.find(qubit);
    if (rightIt == right.second.end()) {
      continue;
    }
    const char rightPauli = rightIt->second;
    if (leftPauli == 'I' || rightPauli == 'I' || leftPauli == rightPauli) {
      continue;
    }
    ++anticommutingPairs;
  }
  return anticommutingPairs % 2 == 1;
}

////////////////////////////////////////////////////////////
/// @brief Aggregates mean, variance, and ±1σ-style error bars for one fault-count bucket.
///
/// Variance uses the unbiased estimator when at least two samples exist; error bars clamp to `[0,1]`.
///
/// @param faultCount Fault-count label stored in the returned struct.
/// @param samples Per-trial expectation values at this fault count (may be empty).
/// @return Populated `FaultSweepPoint`; mean and variance are zero when `samples` is empty.
////////////////////////////////////////////////////////////
static TestEncodingClinrFaultSweepPoint TestEncodingClinrComputeFaultSweepPoint(
    std::size_t faultCount,
    const std::vector<double>& samples) {
  TestEncodingClinrFaultSweepPoint point;
  point.faultCount = faultCount;
  if (samples.empty()) {
    return point;
  }
  for (double value : samples) {
    point.mean += value;
  }
  point.mean /= samples.size();
  if (samples.size() > 1) {
    for (double value : samples) {
      const double delta = value - point.mean;
      point.variance += delta * delta;
    }
    point.variance /= samples.size() - 1;
  }
  const double stddev = std::sqrt(std::max(0.0, point.variance));
  point.lower = std::max(0.0, point.mean - stddev);
  point.upper = std::min(1.0, point.mean + stddev);
  return point;
}

////////////////////////////////////////////////////////////
/// @brief Produces a filesystem-safe directory token from a user-facing encoding or test label.
///
/// Replaces any character that is not alphanumeric, underscore, or hyphen with `_`.
///
/// @param raw Arbitrary label that may contain spaces or punctuation.
/// @return Sanitized string suitable as a single path segment.
////////////////////////////////////////////////////////////
static std::string TestEncodingClinrSanitizePathToken(const std::string& raw) {
  std::string out = raw;
  std::replace_if(
      out.begin(),
      out.end(),
      [](char c) { return !(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-'); },
      '_');
  return out;
}

////////////////////////////////////////////////////////////
/// @brief Deletes all persisted CliNR stabilizer sets for one circuit name beneath GetEncodingsPath().
///
/// The cache uses the logical-circuit name string as its key. Tests
/// that call `Random::GenerateRandomUniformCliffordCircuit` for a fixed name each run
/// would otherwise read stale products from a previous run.
///
/// @param circuitConfigName The `circuitLayouts` key (e.g. `RandomUniformClifford_Noisy`).
////////////////////////////////////////////////////////////
static void TestEncodingClinrRemoveCliNRStabilizerCache(const std::string& circuitConfigName) {
  const std::filesystem::path path = GetEncodingsPath() / "CliNR" / SanitizeFilenameToken(circuitConfigName);
  std::error_code ec;
  (void)std::filesystem::remove_all(path, ec);
}

////////////////////////////////////////////////////////////
/// @brief Writes fault-sweep data and renders it as a Portable Network Graphics (PNG) image under `RESULTS_PATH`.
///
/// Emits tabular data under `Visualizations/TestSweeps/<testName>/<sanitizedEncoding>/` and, when points are
/// non-empty, renders `FaultCount_vs_Expectation.png` with gnuplot.
///
/// @param testName Subdirectory name grouping related sweep plots.
/// @param encodingScheme CliNR encoding identifier; sanitized for the output path.
/// @param points Ordered sweep coordinates with statistics per fault count.
/// @throws std::runtime_error If the data file cannot be opened for write or gnuplot fails.
////////////////////////////////////////////////////////////
static void TestEncodingClinrExportFaultSweepArtifacts(
    const std::string& testName,
    const std::string& encodingScheme,
    const std::vector<TestEncodingClinrFaultSweepPoint>& points) {
  const std::filesystem::path outputDir =
      RESULTS_PATH / "Visualizations" / "TestSweeps" / testName / TestEncodingClinrSanitizePathToken(encodingScheme);
  std::filesystem::create_directories(outputDir);

  const std::filesystem::path dataFile = outputDir / "FaultCount_vs_Expectation.txt";
  std::ofstream stream(dataFile);
  if (!stream.is_open()) {
    throw std::runtime_error("Failed to open sweep output data file: " + dataFile.string());
  }

  stream << "# FaultCount MeanExpectation Variance LowerErrorBar UpperErrorBar\n";
  stream << std::scientific << std::setprecision(15);
  for (const auto& point : points) {
    stream << point.faultCount << " " << point.mean << " " << point.variance << " " << point.lower << " " << point.upper
           << "\n";
  }
  stream.close();

  if (points.empty()) {
    return;
  }

  const std::filesystem::path imageFile = outputDir / "FaultCount_vs_Expectation.png";
  const double xMin = points.front().faultCount;
  const double xMax = points.back().faultCount;
  std::string safeSubtitle = testName + " " + encodingScheme;
  std::replace(safeSubtitle.begin(), safeSubtitle.end(), '\'', '_');

  std::stringstream gnuplotCmd;
  gnuplotCmd << "set terminal pngcairo enhanced font 'Arial,32' size 3240,1440 background rgb '"
             << ThemePlotColor("white", TEST_PLOT_DARK_MODE) << "'\n";
  WriteGnuplotTheme(gnuplotCmd, TEST_PLOT_DARK_MODE);
  gnuplotCmd << "set output '" << imageFile.string() << "'\n";
  gnuplotCmd << "set title " << FormatGnuplotHeading("Expectation Value vs Fault Count\n" + safeSubtitle) << "\n";
  gnuplotCmd << "set xlabel 'Fault Count'\n";
  gnuplotCmd << "set ylabel 'Expectation Value'\n";
  gnuplotCmd << "set format x '%.0f'\n";
  gnuplotCmd << "set format y '%.2f'\n";
  gnuplotCmd << "set xrange [" << xMin << ":" << xMax << "]\n";
  gnuplotCmd << "set yrange [0:1]\n";
  gnuplotCmd << "set grid xtics ytics mxtics mytics lt 1 lw 1 lc rgb '"
             << ThemePlotColor("#B0B0B0", TEST_PLOT_DARK_MODE) << "', lt 1 lw 0.5 lc rgb '"
             << ThemePlotColor("#C0C0C0", TEST_PLOT_DARK_MODE) << "' front\n";
  gnuplotCmd << "set key outside right font 'Arial,20' box lc rgb '" << ThemePlotColor("black", TEST_PLOT_DARK_MODE)
             << "' spacing 1.5 sample 2 textcolor rgb '" << ThemePlotColor("black", TEST_PLOT_DARK_MODE) << "'\n";
  gnuplotCmd << "plot '" << dataFile.string() << "' using 1:2:4:5 with yerrorbars lc rgb '" << COLORS.at(1)
             << "' pt 7 ps 1.2 lw 2 title 'Mean +/- 1 sigma', \\\n";
  gnuplotCmd << "     '" << dataFile.string() << "' using 1:2 with lines lw 2 lc rgb '" << COLORS.at(0)
             << "' title 'Mean expectation'\n";

  ExecuteGnuplotCommand(gnuplotCmd.str());
}

////////////////////////////////////////////////////////////
/// @class CliNREncodingStabilizerFileTest
/// @brief Temporary directory for `CliNR` stabilizer file read/write tests.
////////////////////////////////////////////////////////////
class CliNREncodingStabilizerFileTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimCliNRStabilizerFileTest";
      std::filesystem::remove_all(testDir);
      std::filesystem::create_directories(testDir);
      priorResourcesPath = RESOURCES_PATH;
      RESOURCES_PATH = testDir / "Resources";
      std::filesystem::create_directories(RESOURCES_PATH);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Releases per-test fixtures and restores the saved test environment.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
      RESOURCES_PATH = priorResourcesPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;

    ////////////////////////////////////////////////////////////
    /// @brief Resource root saved for restoration.
    ////////////////////////////////////////////////////////////
    std::filesystem::path priorResourcesPath;
};

////////////////////////////////////////////////////////////
/// @brief Round-trip of an empty stabilizer list through the binary format.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, StabilizerFileRoundTripEmpty) {
  const std::filesystem::path path = testDir / "stabilizers.bin";
  const std::vector<PauliOperator> written;
  CliNR::WriteStabilizersToFile(path, written);
  const std::vector<PauliOperator> read = CliNR::ReadStabilizersFromFile(path);
  EXPECT_EQ(read.size(), 0u);
}

////////////////////////////////////////////////////////////
/// @brief Round-trip preserves `PauliOperator` sign and support map entries.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, StabilizerFileRoundTripNontrivial) {
  PauliOperator a;
  a.first = true;
  a.second[QubitCoordinates{0, 1, 2}] = 'X';
  a.second[QubitCoordinates{3, 0}] = 'Y';

  PauliOperator b;
  b.first = true;
  b.second[QubitCoordinates{7}] = 'Z';

  const std::vector<PauliOperator> original = {a, b};
  const std::filesystem::path path = testDir / "stabilizers.bin";
  CliNR::WriteStabilizersToFile(path, original);
  const std::vector<PauliOperator> read = CliNR::ReadStabilizersFromFile(path);
  ASSERT_EQ(read.size(), original.size());
  EXPECT_EQ(read[0], original[0]);
  EXPECT_EQ(read[1], original[1]);
}

////////////////////////////////////////////////////////////
/// @brief Missing file yields an empty list (not an exception).
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, StabilizerFileReadMissingReturnsEmpty) {
  const std::vector<PauliOperator> read = CliNR::ReadStabilizersFromFile(testDir / "does_not_exist.bin");
  EXPECT_TRUE(read.empty());
}

////////////////////////////////////////////////////////////
/// @brief Truncated payload after a non-zero count is reported as a runtime error.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, StabilizerFileReadTruncatedThrows) {
  const std::filesystem::path path = testDir / "truncated.bin";
  {
    std::ofstream out(path, std::ios::binary);
    uint32_t n = 1;
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
  }
  EXPECT_THROW((void)CliNR::ReadStabilizersFromFile(path), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief A zero record count yields an empty list.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, StabilizerFileReadEmptyCountNoRecords) {
  const std::filesystem::path path = testDir / "count_zero_only.bin";
  {
    std::ofstream out(path, std::ios::binary);
    const uint32_t n = 0u;
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
  }
  const std::vector<PauliOperator> read = CliNR::ReadStabilizersFromFile(path);
  EXPECT_TRUE(read.empty());
}

////////////////////////////////////////////////////////////
/// @brief Clear-cache does not bypass saved CliNR random stabilizers.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, ClearCacheLoadsSavedRandomStabilizers) {
  const std::string encodingScheme = "CliNR(1|1)";
  const std::string circuitId = "CliNRClearCacheSavedStabilizer";
  const std::filesystem::path stabilizerPath = GetEncodingsPath() / "CliNR" / SanitizeFilenameToken(circuitId) /
      "NumSubcircuits_1" / "RandomStabilizerSet_1" / "Subcircuit_0.bin";

  const CircuitLayout circuitLayout = TestEncodingClinrBuildRegisterWideIdentityBody(1, 2);
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, circuitLayout}};
  PauliEigenstate init;
  init[{0}] = {'Z', true};
  CircuitConfigurationMap initObs = {{init, {{PauliOperator{false, {}}, circuitId}}}};

  const bool priorResetCache = RESET_CACHE;
  Noise noise("Depolarizing", {1e-3, 1e-3, 1});
  Encoding initial(encodingScheme);
  initial().Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  const auto savedStabilizers = dynamic_cast<const CliNR&>(initial()).GetPostEntangledRandomStabilizers(0);
  ASSERT_TRUE(std::filesystem::exists(stabilizerPath));
  RESET_CACHE = true;
  Encoding encoding(encodingScheme);
  encoding().Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  RESET_CACHE = priorResetCache;

  const auto& clinr = dynamic_cast<const CliNR&>(encoding());
  EXPECT_EQ(clinr.GetPostEntangledRandomStabilizers(0), savedStabilizers);
}

////////////////////////////////////////////////////////////
/// @brief Cache identity compares every element of the signed basis.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, CircuitBasisMismatchRejectsCachedChecks) {
  const auto path = testDir / "basis.bin";
  const std::vector<PauliOperator> basis = {{false, {{{0, 1}, 'X'}, {{0, 2}, 'X'}}}};
  CliNR::WriteStabilizersToFile(path, basis, basis);
  EXPECT_EQ(CliNR::ReadStabilizersFromFile(path, basis), basis);
  auto changed = basis;
  changed[0].first = true;
  EXPECT_THROW(CliNR::ReadStabilizersFromFile(path, changed), std::runtime_error);
  changed = basis;
  changed[0].second[{0, 2}] = 'Z';
  EXPECT_THROW(CliNR::ReadStabilizersFromFile(path, changed), std::runtime_error);
  CliNR::WriteStabilizersToFile(path, basis);
  EXPECT_TRUE(CliNR::ReadStabilizersFromFile(path, basis).empty());
}

////////////////////////////////////////////////////////////
/// @brief A valid cached set different from the identity-derived one loads unchanged without clear-data, and
///        clear-data CliNR replaces it with the identity-derived set.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, ClearDataCliNRRegeneratesSavedRandomStabilizers) {
  const auto priorTargets = CLEAR_DATA_TARGETS;
  const std::string encodingScheme = "CliNR(1|2)";
  const std::string circuitId = "CliNRClearDataSavedStabilizer";
  const std::filesystem::path stabilizerPath = GetEncodingsPath() / "CliNR" / SanitizeFilenameToken(circuitId) /
      "NumSubcircuits_1" / "RandomStabilizerSet_2" / "Subcircuit_0.bin";

  const CircuitLayout circuitLayout = TestEncodingClinrBuildRegisterWideIdentityBody(4, 2);
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, circuitLayout}};
  const CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {}}, circuitId}}}};
  Noise noise("Depolarizing", {1e-3, 1e-3, 1});
  const auto LoadChecks = [&]() {
    Encoding encoding(encodingScheme);
    encoding().Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
    return dynamic_cast<const CliNR&>(encoding()).GetPostEntangledRandomStabilizers(0);
  };

  CLEAR_DATA_TARGETS.clear();
  const std::vector<PauliOperator> derived = LoadChecks();
  ASSERT_TRUE(std::filesystem::exists(stabilizerPath));
  const std::vector<PauliOperator> records = CliNR::ReadStabilizersFromFile(stabilizerPath);
  ASSERT_GT(records.size(), derived.size());
  const std::vector<PauliOperator> generators(records.begin(), records.end() - derived.size());
  std::vector<PauliOperator> replaced;
  for (const auto& generator : generators) {
    if (replaced.size() < derived.size() && std::find(derived.begin(), derived.end(), generator) == derived.end()) {
      replaced.push_back(generator);
    }
  }
  ASSERT_EQ(replaced.size(), derived.size());
  CliNR::WriteStabilizersToFile(stabilizerPath, replaced, generators);

  EXPECT_EQ(LoadChecks(), replaced);
  EXPECT_EQ(CliNR::ReadStabilizersFromFile(stabilizerPath, generators), replaced);

  CLEAR_DATA_TARGETS.insert("CliNR");
  const std::vector<PauliOperator> cleared = LoadChecks();
  CLEAR_DATA_TARGETS = priorTargets;
  EXPECT_EQ(cleared, derived);
  EXPECT_EQ(CliNR::ReadStabilizersFromFile(stabilizerPath, generators), derived);
}

////////////////////////////////////////////////////////////
/// @brief A cached list with the wrong check count is regenerated under the current layout.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, WrongCachedStabilizerCountRegenerates) {
  const std::string encodingScheme = "CliNR(1|3)";
  const std::string circuitId = "CliNRWrongCachedStabilizerCount";
  const std::filesystem::path stabilizerPath = GetEncodingsPath() / "CliNR" / SanitizeFilenameToken(circuitId) /
      "NumSubcircuits_1" / "RandomStabilizerSet_3" / "Subcircuit_0.bin";

  const std::vector<PauliOperator> wrongCountStabilizers = {
      PauliOperator{false, {{{99, 98}, 'X'}}}, PauliOperator{false, {{{99, 97}, 'Z'}}}};
  CliNR::WriteStabilizersToFile(stabilizerPath, wrongCountStabilizers);

  const CircuitLayout circuitLayout = TestEncodingClinrBuildRegisterWideIdentityBody(1, 2);
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, circuitLayout}};
  const CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{}, circuitId}}}};

  Encoding encoding(encodingScheme);
  Noise noise("Depolarizing", {1e-3, 1e-3, 1});
  encoding().Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");

  const auto& clinr = dynamic_cast<const CliNR&>(encoding());
  EXPECT_EQ(clinr.GetPostEntangledRandomStabilizers(0).size(), 1);
  EXPECT_NE(clinr.GetPostEntangledRandomStabilizers(0), wrongCountStabilizers);
  TestEncodingClinrRemoveCliNRStabilizerCache(circuitId);
}

////////////////////////////////////////////////////////////
/// @brief Tests CliNR construction and identifier parsing
////////////////////////////////////////////////////////////
TEST(CliNREncoding, ConstructionAndIdentifier) {
  // Integral floating-point text is accepted for a concrete subcircuit count.
  EXPECT_NO_THROW({ Encoding enc("CliNR(1.0|1)"); });

  std::string id = Encoding::ConstructEncodingIdentifier("CliNR(1.0)");
  auto [type, args] = ParseParameterizedIdentifier(id);
  EXPECT_EQ(type, "CliNR");
  // The arguments are normalized as "<overhead>|1:<number of stabilizer sets>"; check each part.
  ASSERT_FALSE(args.empty());
  const auto [overheadToken, stabilizerSetToken] = SplitStringFirstDelimiter(args, '|');
  EXPECT_NO_THROW({ (void)ParseFloatingPoint(overheadToken, "CliNR normalized overhead"); });
  EXPECT_EQ(stabilizerSetToken, "1:5");
}

////////////////////////////////////////////////////////////
/// @brief `Encoding("CliNR(...)")` only accepts a single stabilizer index; bare overhead
///        (implicit multi-index sweep) and explicit `|a:b` ranges are rejected at construction.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, ConstructorRejectsParentIdentifiers) {
  EXPECT_THROW(Encoding("CliNR(2.0)"), std::invalid_argument);
  EXPECT_THROW(Encoding("CliNR(2.0|1:5)"), std::invalid_argument);
  EXPECT_NO_THROW({
    Encoding enc("CliNR(2|1)");
    (void)enc;
  });

  Encoding encoding("CliNR(2.0|1)");
  EXPECT_EQ(encoding().GetEncodingIdentifier(), "CliNR(2|1)");
}

////////////////////////////////////////////////////////////
/// @brief CliNR::NormalizeArgumentFormat is idempotent for a concrete identifier.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, NormalizeArgumentFormatIdempotent) {
  const std::string one = CliNR::NormalizeArgumentFormat("2.0|1");
  const std::string two = CliNR::NormalizeArgumentFormat(one);
  EXPECT_EQ(one, two);
  EXPECT_EQ(one.find('|'), one.rfind('|')) << "a concrete t|i identifier should not gain a range";
}

////////////////////////////////////////////////////////////
/// @brief CliNR aggregation averages stabilizer sets within one subcircuit-count group.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, AggregateDataUniformAverage) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  componentResults["CliNR(1|1)"] = {{1.0, 2.0}, {10.0, 20.0}};
  componentResults["CliNR(1|2)"] = {{1.0, 2.0}, {30.0, 40.0}};
  const std::vector<std::vector<double>> out = CliNR::AggregateData("1.0|1:2", "Memory(+Z|+Z)", componentResults);
  ASSERT_EQ(out.size(), 2u);
  ASSERT_EQ(out[0].size(), 2u);
  EXPECT_EQ(out[0], (std::vector<double>{1.0, 2.0}));
  EXPECT_EQ(out[1], (std::vector<double>{20.0, 30.0}));
}

////////////////////////////////////////////////////////////
/// @brief Verifies aggregate data throws when no common x grid.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, AggregateDataThrowsWhenNoCommonXGrid) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  componentResults["CliNR(1|1)"] = {{1.0}, {10.0}};
  componentResults["CliNR(1|2)"] = {{2.0}, {20.0}};

  EXPECT_THROW(CliNR::AggregateData("1.0|1:2", "Memory(+Z|+Z)", componentResults), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies aggregate data rejects incomplete stabilizer set group.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, AggregateDataRejectsIncompleteStabilizerSetGroup) {
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"CliNR(1|1)", {{1e-3}, {0.9}}}};

  EXPECT_THROW(CliNR::AggregateData("1.0|1:2", "Memory(+Z|+Z)", componentResults), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies aggregate data requires intermediate subcircuit groups.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, AggregateDataRequiresIntermediateSubcircuitGroups) {
  const std::string circuitConfig = "Random(Brickwork|2|2|92001)";
  const auto [numLogicalQubits, gateCount] = Circuit::GetLogicalQubitAndGateCount(circuitConfig);
  const double firstPhysicalMetric = 0.5 * CLI_NR_NUMERICALLY_DERIVED_SUBCIRCUIT_SCALE / (numLogicalQubits * gateCount);
  const double thirdPhysicalMetric = 2.5 * CLI_NR_NUMERICALLY_DERIVED_SUBCIRCUIT_SCALE / (numLogicalQubits * gateCount);
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"CliNR(1|1)", {{firstPhysicalMetric, thirdPhysicalMetric}, {0.9, 0.8}}},
      {"CliNR(3|1)", {{firstPhysicalMetric, thirdPhysicalMetric}, {0.7, 0.6}}}};

  EXPECT_THROW(CliNR::AggregateData("1.0|1:1", circuitConfig, componentResults), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief CliNR aggregation can derive component variances from tables that hold only confidence intervals (CIs).
////////////////////////////////////////////////////////////
TEST(CliNREncoding, AggregateDataReconstructsCIFromCIOnlyInputs) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  componentResults["CliNR(1|1)"] = {{0.0}, {0.5}, {0.4}, {0.6}};
  componentResults["CliNR(1|2)"] = {{0.0}, {0.7}, {0.5}, {0.9}};

  const auto out =
      CliNR::AggregateData("1.0|1:2", "Memory(+Z|+Z)", componentResults, std::tuple<int, int, int>{-1, 2, 3}, 95.0);

  const double expectedMean = 0.6;
  const double zScore = NormalDistributionQuantile(95.0);
  const double averageEstimatorVariance = 0.5 * ((0.1 / zScore) * (0.1 / zScore) + (0.2 / zScore) * (0.2 / zScore));
  const double withinVariance = 0.5 * averageEstimatorVariance;
  const double observedComponentVariance = 0.02;
  const double betweenMeanVariance = 0.5 * (observedComponentVariance - averageEstimatorVariance);
  const double expectedHalfCI = zScore * std::sqrt(withinVariance + betweenMeanVariance);
  ASSERT_EQ(out.size(), 4u);
  ASSERT_EQ(out[0].size(), 1u);
  EXPECT_DOUBLE_EQ(out[1][0], expectedMean);
  EXPECT_NEAR(out[2][0], expectedMean - expectedHalfCI, AGGREGATED_BOUND_TOLERANCE);
  EXPECT_NEAR(out[3][0], expectedMean + expectedHalfCI, AGGREGATED_BOUND_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Parent aggregation takes each physical-metric value from the subcircuit count that the parent overhead
/// requires there.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, AggregateDataSelectsNumSubcircuitsPerPhysicalMetricValue) {
  const std::string circuitConfig = "Random(Brickwork|2|2|92001)";
  const auto [numLogicalQubits, gateCount] = Circuit::GetLogicalQubitAndGateCount(circuitConfig);
  ASSERT_GT(gateCount, 0u);
  const double firstPhysicalMetric = 0.5 * CLI_NR_NUMERICALLY_DERIVED_SUBCIRCUIT_SCALE / (numLogicalQubits * gateCount);
  const double secondPhysicalMetric =
      1.5 * CLI_NR_NUMERICALLY_DERIVED_SUBCIRCUIT_SCALE / (numLogicalQubits * gateCount);

  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"CliNR(1|1)", {{firstPhysicalMetric, secondPhysicalMetric}, {0.9, 0.8}}},
      {"CliNR(2|1)", {{firstPhysicalMetric, secondPhysicalMetric}, {0.7, 0.6}}}};
  const auto out = CliNR::AggregateData("1.0|1:1", circuitConfig, componentResults);

  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0], (std::vector<double>{firstPhysicalMetric, secondPhysicalMetric}));
  EXPECT_EQ(out[1], (std::vector<double>{0.9, 0.6}));
}

////////////////////////////////////////////////////////////
/// @brief CliNR rejects ambiguous composite logical-circuit layout maps.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, InitializeRequiresExactlyOneCircuitLayout) {
  Noise noise("Depolarizing", {1e-3, 1e-3, 1});
  Encoding encoding("CliNR(2|1)");
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"First", TestEncodingClinrBuildRegisterWideIdentityBody(1, 1)},
      {"Second", TestEncodingClinrBuildRegisterWideIdentityBody(1, 1)}};
  const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, "First"}}}};

  EXPECT_THROW(encoding().Initialize(circuitLayouts, initObsConfigs, noise, false, false), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Tests CliNR run path for multiple concrete stabilizer sets.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, MultipleCliNRStabilizerSetsIdealCaseAlwaysUnityExpectation) {
  std::vector<std::size_t> qubitCounts = {5, 10, 15, 20};
  for (const auto& qubitCount : qubitCounts) {
    for (const auto& encodingScheme : CliNREncodingSchemes()) {
      SCOPED_TRACE("encodingScheme=" + encodingScheme);

      for (std::size_t shot = 0; shot < 10; ++shot) {
        const std::string circuitConfig = "Random(Uniform|" + std::to_string(qubitCount) + "|" +
            std::to_string(qubitCount * 2) + "|1|" + std::to_string(shot) + ")";
        TestEncodingClinrRemoveCliNRStabilizerCache(circuitConfig);

        std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-3, 1};
        Noise noise("Depolarizing", noiseRange);
        noise.localization().UpdateNoiseParameter(1e-3, 0);

        Encoding enc(encodingScheme);
        const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
            {circuitConfig,
             Random::GenerateRandomUniformCliffordCircuit(
                 qubitCount, qubitCount * 2, true, DeriveSeed(circuitConfig))}};
        const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};

        EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObsConfigs, noise, false, false); });
        EXPECT_NO_THROW({ noise.localization().Initialize(enc, noise); });
        EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

        const auto runResult = TestEncodingClinrRunSingleCliNRResult(enc, noise, circuitConfig);
        const TrialData& trial = runResult.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitConfig).at(0);
        EXPECT_DOUBLE_EQ(trial.trialExpectation, 1.0);
        EXPECT_DOUBLE_EQ(trial.configurationAcceptanceProbability, 1.0);
        EXPECT_TRUE(runResult.rejectedConfigurations.empty());
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Rejected configurations retain identical contents for every observable recipient.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, RejectionsPreserveAllObservableRecipients) {
  Noise noise("Depolarizing", {1e-2, 1e-2, 1});
  noise.localization().UpdateNoiseParameter(1e-2, 2);
  Encoding encoding("CliNR(1|93021)");
  const std::unordered_map<std::string, CircuitLayout> layouts = {
      {"CliNRRejectionRecipients", TestEncodingClinrBuildRegisterWideIdentityBody(3, 2)}};
  const CircuitConfigurationMap observables = {
      {PauliEigenstate{}, {{PauliOperator{}, "First"}, {PauliOperator{}, "Second"}, {PauliOperator{}, "Third"}}}};
  encoding().Initialize(layouts, observables, noise, false, false);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  ASSERT_GT(noise.localization().GetFaultLocationCount(), 2u);

  std::size_t rejectionCount = 0;
  for (std::size_t shot = 0; shot < 64; ++shot) {
    const auto result = TestEncodingClinrRunSingleCliNRResult(encoding, noise, "First");
    const auto& accepted = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
    ASSERT_EQ(accepted.size(), 3u);
    EXPECT_EQ(accepted.at("First").at(0).trialFaultConfiguration, accepted.at("Second").at(0).trialFaultConfiguration);
    EXPECT_EQ(accepted.at("First").at(0).trialFaultConfiguration, accepted.at("Third").at(0).trialFaultConfiguration);
    if (result.rejectedConfigurations.empty()) {
      continue;
    }
    const auto& rejected = result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER);
    ASSERT_EQ(rejected.size(), 3u);
    EXPECT_EQ(rejected.at("First"), rejected.at("Second"));
    EXPECT_EQ(rejected.at("First"), rejected.at("Third"));
    for (const auto& configuration : rejected.at("First")) {
      std::size_t faultCount = 0;
      for (const auto& [cycle, locations] : configuration.faultConfiguration) {
        (void)(cycle);
        EXPECT_EQ(locations.first.first.size(), locations.first.second.size());
        EXPECT_EQ(locations.second.first.size(), locations.second.second.size());
        faultCount += locations.first.first.size() + locations.second.first.size();
      }
      EXPECT_EQ(faultCount, 2u);
      ++rejectionCount;
    }
  }
  EXPECT_GT(rejectionCount, 0u);
}

////////////////////////////////////////////////////////////
/// @brief In a noisy setup, CliNR expectation is not always 1.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, NoisyCaseNotAlwaysUnityExpectation) {
  const std::string circuitConfig = "RandomUniformClifford_Noisy";
  TestEncodingClinrRemoveCliNRStabilizerCache(circuitConfig);
  for (const auto& encodingScheme : CliNREncodingSchemes()) {
    SCOPED_TRACE("encodingScheme=" + encodingScheme);
    std::tuple<double, double, std::size_t> noiseRange{1e-2, 1e-2, 1};
    Noise noise("Depolarizing", noiseRange);
    // Force non-zero fault sampling to exercise error-prone behavior.
    noise.localization().UpdateNoiseParameter(1e-2, 1);

    Encoding enc(encodingScheme);
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {circuitConfig, Random::GenerateRandomUniformCliffordCircuit(5, 12, true, DeriveSeed(circuitConfig))}};
    const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};

    EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObsConfigs, noise, false, false); });
    EXPECT_NO_THROW({ noise.localization().Initialize(enc, noise); });
    EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

    const std::size_t faultLocations = noise.localization().GetFaultLocationCount();
    ASSERT_GT(faultLocations, 0)
        << "No encoded fault locations available for this circuit; cannot force a non-zero fault count.";

    int successfulShots = 0;
    bool sawNonUnityExpectation = false;
    for (std::size_t shot = 0; shot < 100; ++shot) {
      try {
        const double trialExpectation = TestEncodingClinrRunSingleCliNRShot(enc, noise, circuitConfig);
        EXPECT_GE(trialExpectation, 0.0);
        EXPECT_LE(trialExpectation, 1.0);
        successfulShots++;
        if (trialExpectation != 1.0) {
          sawNonUnityExpectation = true;
        }
      } catch (const std::runtime_error&) {
        // This test tolerates runtime errors without classifying their cause.
        continue;
      }
    }

    EXPECT_GT(successfulShots, 0);
    EXPECT_TRUE(sawNonUnityExpectation);
  }
}

////////////////////////////////////////////////////////////
/// @brief Sweeps fault count and ensures runs do not throw across the range.
///
/// Zero-fault shots are always accepted. A shot without an accepted trial must have used every allowed attempt.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, FaultCountSweepNoBreaks) {
  const std::string circuitConfig = "RandomUniformClifford_SweepNoBreaks";
  TestEncodingClinrRemoveCliNRStabilizerCache(circuitConfig);
  for (const auto& encodingScheme : CliNREncodingSchemes()) {
    SCOPED_TRACE("encodingScheme=" + encodingScheme);
    std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-3, 1};
    Noise noise("Depolarizing", noiseRange);

    Encoding enc(encodingScheme);
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {circuitConfig, Random::GenerateRandomUniformCliffordCircuit(5, 12, true, DeriveSeed(circuitConfig))}};
    const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};

    EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObsConfigs, noise, false, false); });
    EXPECT_NO_THROW({ noise.localization().Initialize(enc, noise); });
    EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

    const std::size_t maxFaultCount = noise.localization().GetFaultLocationCount();

    for (std::size_t faultCount = 0; faultCount <= maxFaultCount; ++faultCount) {
      SCOPED_TRACE("faultCount=" + std::to_string(faultCount));
      noise.localization().UpdateNoiseParameter(1e-3, faultCount);
      EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

      for (std::size_t shot = 0; shot < 10; ++shot) {
        SCOPED_TRACE("shot=" + std::to_string(shot));
        Decoding decoding({NATIVE_DECODER_IDENTIFIER});
        EncodingRunResult results;
        EXPECT_NO_THROW({ results = enc().Run(noise, decoding, "StabilizerState"); });
        const auto accepted = results.acceptedTrials.find(NATIVE_DECODER_IDENTIFIER);
        const bool wasAccepted = (accepted != results.acceptedTrials.end() && accepted->second.contains(circuitConfig));
        if (faultCount == 0) {
          EXPECT_TRUE(wasAccepted);
        }
        if (!wasAccepted) {
          const auto rejected = results.rejectedConfigurations.find(NATIVE_DECODER_IDENTIFIER);
          ASSERT_TRUE(rejected != results.rejectedConfigurations.end() && rejected->second.contains(circuitConfig));
          EXPECT_EQ(rejected->second.at(circuitConfig).size(), EncodingBase::GetMaximumAttemptsPerTrial());
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Bounds the final mean and linear slope across a sampled fault-count sweep.
///
/// The identity body is fixed; stabilizer selection and fault samples remain random.
/// These bounds do not require monotonic decay between consecutive fault counts.
////////////////////////////////////////////////////////////
TEST(CliNREncoding, FaultCountSweepBoundsFinalMeanAndFittedSlope) {
  const std::string circuitConfig = "FaultSweep_Gradual_RegisterIdentity";
  TestEncodingClinrRemoveCliNRStabilizerCache(circuitConfig);
  for (const auto& encodingScheme : CliNREncodingSchemes()) {
    SCOPED_TRACE("encodingScheme=" + encodingScheme);
    std::tuple<double, double, std::size_t> noiseRange{2e-3, 2e-3, 1};
    Noise noise("Depolarizing", noiseRange);

    Encoding enc(encodingScheme);
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {circuitConfig, TestEncodingClinrBuildRegisterWideIdentityBody(5, 12)}};
    const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};

    EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObsConfigs, noise, false, false); });
    EXPECT_NO_THROW({ noise.localization().Initialize(enc, noise); });
    EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

    const std::size_t maxFaultCount = noise.localization().GetFaultLocationCount();
    if (maxFaultCount == 0) {
      GTEST_SKIP() << "No non-zero fault count to compare against.";
    }

    constexpr std::size_t numFaultSteps = 10;
    constexpr std::size_t shotsPerFaultCount = 100;

    std::vector<std::size_t> sampledFaultCounts;
    sampledFaultCounts.reserve(numFaultSteps + 10);
    // Always include low-fault regime details (1..10) in addition to coarse sweep points.
    for (std::size_t faultCount = 1; faultCount <= 10; ++faultCount) {
      if (faultCount <= maxFaultCount) {
        sampledFaultCounts.push_back(faultCount);
      }
    }
    for (std::size_t step = 0; step < numFaultSteps; ++step) {
      // 10 approximately even fault-count points from [0, maxFaultCount], clamped by construction.
      const std::size_t faultCount = (step * maxFaultCount + (numFaultSteps - 1) / 2) / (numFaultSteps - 1);
      if (std::find(sampledFaultCounts.begin(), sampledFaultCounts.end(), faultCount) == sampledFaultCounts.end()) {
        sampledFaultCounts.push_back(faultCount);
      }
    }
    std::sort(sampledFaultCounts.begin(), sampledFaultCounts.end());

    std::vector<TestEncodingClinrFaultSweepPoint> sweepPoints;
    sweepPoints.reserve(sampledFaultCounts.size());

    for (std::size_t sampleIndex = 0; sampleIndex < sampledFaultCounts.size(); ++sampleIndex) {
      const std::size_t faultCount = sampledFaultCounts[sampleIndex];
      SCOPED_TRACE("faultCount=" + std::to_string(faultCount));
      noise.localization().UpdateNoiseParameter(2e-3, faultCount);
      EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

      std::vector<double> shotExpectations;
      shotExpectations.reserve(shotsPerFaultCount);
      for (std::size_t shot = 0; shot < shotsPerFaultCount; ++shot) {
        SCOPED_TRACE("shot=" + std::to_string(shot));
        const double expectation = TestEncodingClinrRunSingleCliNRShot(enc, noise, circuitConfig);
        EXPECT_GE(expectation, 0.0);
        EXPECT_LE(expectation, 1.0);
        shotExpectations.push_back(expectation);
      }
      sweepPoints.push_back(TestEncodingClinrComputeFaultSweepPoint(faultCount, shotExpectations));
    }

    ASSERT_FALSE(sweepPoints.empty());
    EXPECT_NO_THROW({
      TestEncodingClinrExportFaultSweepArtifacts(
          "CliNREncoding_FaultCountSweepBoundsFinalMeanAndFittedSlope", encodingScheme, sweepPoints);
    });

    std::vector<double> averageExpectations;
    averageExpectations.reserve(sweepPoints.size());
    for (const auto& point : sweepPoints) {
      averageExpectations.push_back(point.mean);
    }

    const double baseline = averageExpectations.front();
    const double finalValue = averageExpectations.back();
    EXPECT_LE(finalValue, baseline + FAULT_SWEEP_FINAL_MEAN_SLACK);

    double sumX = 0.0;
    double sumY = 0.0;
    double sumXX = 0.0;
    double sumXY = 0.0;
    const double n = averageExpectations.size();
    for (std::size_t sampleIndex = 0; sampleIndex < sampledFaultCounts.size(); ++sampleIndex) {
      const double x = sampledFaultCounts[sampleIndex];
      const double y = averageExpectations[sampleIndex];
      sumX += x;
      sumY += y;
      sumXX += x * x;
      sumXY += x * y;
    }
    const double denom = n * sumXX - sumX * sumX;
    ASSERT_GT(denom, 0.0);
    const double slope = (n * sumXY - sumX * sumY) / denom;
    EXPECT_LE(slope, FAULT_SWEEP_MAXIMUM_SLOPE);
  }
}

////////////////////////////////////////////////////////////
/// @brief CliNR memory tests parameterized by simulator backend.
////////////////////////////////////////////////////////////
class CliNRSimulatorBackendTest : public ::testing::TestWithParam<std::string> {};

////////////////////////////////////////////////////////////
/// @brief Verifies a three-qubit identity memory circuit across simulator backends.
////////////////////////////////////////////////////////////
TEST_P(CliNRSimulatorBackendTest, SmallMemoryCircuitAllBackends) {
  const std::string& simulatorIdentifier = GetParam();
  constexpr std::size_t numQubits = 3;
  const std::string circuitId = "CliNRBackendMemory_n3";
  const std::string encodingScheme = "CliNR(2|1)";
  const std::string noiseScheme = "Unitary(Z)[GateLevel]";

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initObs;

  circuitLayouts[circuitId] = TestEncodingClinrBuildRegisterWideIdentityBody(numQubits, 2);
  PauliEigenstate init;
  for (std::size_t q = 0; q < numQubits; ++q) {
    init[{static_cast<std::uint16_t>(q)}] = {'Z', true};
  }
  initObs[init] = {{PauliOperator{false, {}}, circuitId}};

  TestEncodingClinrRemoveCliNRStabilizerCache(circuitId);

  Encoding encoding(encodingScheme);
  Noise noise(noiseScheme, {1e-3, 1e-3, 1});
  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 0);

  const double expectation = TestEncodingClinrRunSingleCliNRShot(encoding, noise, circuitId, simulatorIdentifier);
  EXPECT_GE(expectation, 0.0);
  EXPECT_LE(expectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Registers all selectable simulator backends for the CliNR contract.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    AllSimulatorBackends,
    CliNRSimulatorBackendTest,
    ::testing::Values("StabilizerState", "StateVector", "DensityMatrix", "FrameFactoredStateVector"));

////////////////////////////////////////////////////////////
/// @brief Serializes sorted coordinate/axis terms while deliberately ignoring the global sign.
///
/// @param pauli Pauli operator to serialize.
/// @return Unsigned canonical Pauli comparison string.
////////////////////////////////////////////////////////////
static std::string TestEncodingClinrSerializePauliOperator(const PauliOperator& pauli) {
  std::ostringstream oss;
  (void)pauli.first;
  std::vector<std::pair<std::string, char>> entries;
  entries.reserve(pauli.second.size());
  for (const auto& [coord, ch] : pauli.second) {
    std::ostringstream key;
    key << '(';
    for (std::size_t j = 0; j < coord.size(); ++j) {
      if (j != 0) {
        key << ',';
      }
      key << coord[j];
    }
    key << ')';
    entries.emplace_back(key.str(), ch);
  }
  std::sort(entries.begin(), entries.end());
  for (const auto& [k, ch] : entries) {
    oss << k << ch;
  }
  return oss.str();
}

////////////////////////////////////////////////////////////
/// @brief Canonicalizes stabilizer generators for order-independent comparison.
///
/// @param state Simulator state to inspect or evolve.
/// @return Multiset of generator strings; this fixture's serializer ignores global signs.
////////////////////////////////////////////////////////////
static std::multiset<std::string> TestEncodingClinrStabilizerGeneratorsMultiset(const StabilizerState& state) {
  std::multiset<std::string> out;
  for (const auto& generator : state.GetStabilizerGenerators()) {
    out.insert(TestEncodingClinrSerializePauliOperator(generator));
  }
  return out;
}

////////////////////////////////////////////////////////////
/// @brief Resets and entangles the resource qubits in blocks 1 and 2.
///
/// @param logicalQubit Logical coordinate.
/// @return Bell-resource preparation for one logical coordinate.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingClinrBuildOneLogicalBellPrep(const QubitCoordinates& logicalQubit) {
  QubitCoordinates block1Qubit = logicalQubit;
  QubitCoordinates block2Qubit = logicalQubit;
  block1Qubit.push_back(1);
  block2Qubit.push_back(2);
  return {
      {{{"RZ", {block1Qubit, block2Qubit}}}},
      {{{"H", {block1Qubit}}}},
      {{{"CNOT", {block1Qubit, block2Qubit}}}},
  };
}

////////////////////////////////////////////////////////////
/// @brief Applies the Bell-basis transform and measures blocks 0 and 1.
///
/// @param logicalQubit Logical coordinate.
/// @return Teleportation measurement circuit without the correction.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingClinrBuildOneLogicalTeleport(const QubitCoordinates& logicalQubit) {
  QubitCoordinates block0Qubit = logicalQubit;
  QubitCoordinates block1Qubit = logicalQubit;
  block0Qubit.push_back(0);
  block1Qubit.push_back(1);
  return {
      {{{"CNOT", {block0Qubit, block1Qubit}}}},
      {{{"H", {block0Qubit}}}},
      {{{"MZ", {block0Qubit, block1Qubit}}}},
  };
}

////////////////////////////////////////////////////////////
/// @brief Applies propagated Z/X corrections for negative block-0/block-1 outcomes.
///
/// @param propagatedPaulis Propagated Z and X correction operators, in that order.
/// @param block0MeasurementOutcome Block-0 measurement eigenvalue (+1 or -1).
/// @param block1MeasurementOutcome Block-1 measurement eigenvalue (+1 or -1).
/// @return One-cycle Pauli correction circuit; global Pauli phases are ignored.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingClinrBuildPropagatedCorrectionCircuit(
    const std::pair<PauliOperator, PauliOperator>& propagatedPaulis,
    std::int8_t block0MeasurementOutcome,
    std::int8_t block1MeasurementOutcome) {
  CircuitLayout correctionCircuit(1);
  if (block0MeasurementOutcome == -1) {
    for (const auto& [coord, pauliLetter] : propagatedPaulis.first.second) {
      correctionCircuit[0][std::string(1, pauliLetter)].push_back(coord);
    }
  }
  if (block1MeasurementOutcome == -1) {
    for (const auto& [coord, pauliLetter] : propagatedPaulis.second.second) {
      correctionCircuit[0][std::string(1, pauliLetter)].push_back(coord);
    }
  }
  if (correctionCircuit[0].empty()) {
    return {};
  }
  return correctionCircuit;
}

////////////////////////////////////////////////////////////
/// @brief Compares unsigned stabilizer generators after propagated and sandwich corrections.
////////////////////////////////////////////////////////////
TEST(CliNRPropagatedCorrection, PropagatedCircuitMatchesUnsignedPauliActionOfThreeStepSandwich) {
  const QubitCoordinates logicalQubit{{0}};
  const QubitCoordinates block2Qubit{{0}, 2};

  const CircuitLayout cliffordBody = {{{"H", {block2Qubit}}}};
  const CircuitLayout inverseClifford = ConstructInverseCircuit(cliffordBody);
  const PauliOperator bareZ{false, {{block2Qubit, 'Z'}}};
  const PauliOperator bareX{false, {{block2Qubit, 'X'}}};
  const PauliOperator zThroughInverse = StabilizerState::ConjugatePauliOperators({bareZ}, inverseClifford, true)[0];
  const PauliOperator xThroughInverse = StabilizerState::ConjugatePauliOperators({bareX}, inverseClifford, true)[0];
  const std::pair<PauliOperator, PauliOperator> propagatedPaulis = {
      StabilizerState::ConjugatePauliOperators({zThroughInverse}, cliffordBody)[0],
      StabilizerState::ConjugatePauliOperators({xThroughInverse}, cliffordBody)[0]};

  StabilizerState referenceState(3);
  referenceState.AddQubits({logicalQubit});
  referenceState.Evolve(TestEncodingClinrBuildOneLogicalBellPrep(logicalQubit));
  referenceState.Evolve(cliffordBody);
  referenceState.Evolve(TestEncodingClinrBuildOneLogicalTeleport(logicalQubit));

  const std::array<std::pair<std::int8_t, std::int8_t>, 3> measurementCases = {{
      {1, 1},
      {-1, 1},
      {-1, -1},
  }};

  for (const auto& [m0, m1] : measurementCases) {
    StabilizerState sandwichState = referenceState;
    const CircuitLayout bareCorrection = {{{"Z", {block2Qubit}}}};
    if (m0 == -1 && m1 == -1) {
      sandwichState.Evolve(inverseClifford);
      const CircuitLayout bareYCorrection = {{{"Y", {block2Qubit}}}};
      sandwichState.Evolve(bareYCorrection);
      sandwichState.Evolve(cliffordBody);
    } else if (m0 == -1) {
      sandwichState.Evolve(inverseClifford);
      sandwichState.Evolve(bareCorrection);
      sandwichState.Evolve(cliffordBody);
    } else if (m1 == -1) {
      sandwichState.Evolve(inverseClifford);
      const CircuitLayout bareXCorrection = {{{"X", {block2Qubit}}}};
      sandwichState.Evolve(bareXCorrection);
      sandwichState.Evolve(cliffordBody);
    }

    StabilizerState propagatedState = referenceState;
    const CircuitLayout propagatedCorrection =
        TestEncodingClinrBuildPropagatedCorrectionCircuit(propagatedPaulis, m0, m1);
    if (!propagatedCorrection.empty()) {
      propagatedState.Evolve(propagatedCorrection);
    }

    EXPECT_EQ(
        TestEncodingClinrStabilizerGeneratorsMultiset(sandwichState),
        TestEncodingClinrStabilizerGeneratorsMultiset(propagatedState))
        << "m0=" << static_cast<int>(m0) << " m1=" << static_cast<int>(m1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Batched block-2 correction conjugation preserves individual signed Z/X outputs and order.
////////////////////////////////////////////////////////////
TEST(CliNRPropagatedCorrection, BatchedConjugationMatchesIndividualSignedCorrections) {
  const QubitCoordinates q0{0, 2};
  const QubitCoordinates q1{1, 2};
  const QubitCoordinates q2{2, 2};
  const CircuitLayout body = {
      {{"H", {q0}}},
      {{"S", {q0}}},
      {{"CX", {q0, q1}}},
      {{"X", {q1}}},
      {{"H", {q1}}},
      {{"CX", {q1, q2}}},
      {{"Z", {q2}}}};
  std::vector<PauliOperator> barePaulis;
  for (const auto& qubit : {q0, q1, q2}) {
    barePaulis.push_back({false, {{qubit, 'Z'}}});
    barePaulis.push_back({false, {{qubit, 'X'}}});
  }
  const auto batched = StabilizerState::ConjugatePauliOperators(barePaulis, body, false);
  ASSERT_EQ(batched.size(), barePaulis.size());
  bool sawNegativeSign = false;
  for (std::size_t index = 0; index < barePaulis.size(); ++index) {
    const auto individual = StabilizerState::ConjugatePauliOperators({barePaulis[index]}, body, false);
    ASSERT_EQ(individual.size(), 1u);
    EXPECT_EQ(batched[index], individual.front());
    sawNegativeSign = (sawNegativeSign || batched[index].first);
  }
  EXPECT_TRUE(sawNegativeSign);
}

////////////////////////////////////////////////////////////
/// @brief Returns subcircuit indices that have encoded random stabilizers after @c EncodeCircuit.
///
/// @param clinr CliNR encoding instance to inspect.
/// @return Consecutive subcircuit indices with stored post-entangling random stabilizers.
////////////////////////////////////////////////////////////
static std::vector<std::size_t> TestEncodingClinrCollectCliNRSubcircuitIndices(const CliNR& clinr) {
  std::vector<std::size_t> indices;
  for (std::size_t subcircuitIndex = 0;; ++subcircuitIndex) {
    try {
      (void)clinr.GetPostEntangledRandomStabilizers(subcircuitIndex);
      indices.push_back(subcircuitIndex);
    } catch (const std::runtime_error&) {
      break;
    }
  }
  return indices;
}

////////////////////////////////////////////////////////////
/// @brief Returns the encoded CliNR body split count for a deterministic circuit.
///
/// @param encodingScheme CliNR encoding identifier to initialize.
/// @param circuitId Circuit-layout key used during encoding initialization.
/// @param circuitLayout Logical circuit body encoded by CliNR.
/// @return Number of encoded CliNR subcircuits produced for @p circuitLayout.
////////////////////////////////////////////////////////////
static std::size_t TestEncodingClinrCountCliNRSubcircuits(
    const std::string& encodingScheme,
    const std::string& circuitId,
    const CircuitLayout& circuitLayout) {
  Noise noise("Depolarizing", {1e-4, 1e-4, 1});
  Encoding encoding(encodingScheme);
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, circuitLayout}};
  const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitId}}}};

  TestEncodingClinrRemoveCliNRStabilizerCache(circuitId);
  encoding().Initialize(circuitLayouts, initObsConfigs, noise, false, false);

  const auto& clinr = dynamic_cast<const CliNR&>(encoding());
  return TestEncodingClinrCollectCliNRSubcircuitIndices(clinr).size();
}

////////////////////////////////////////////////////////////
/// @brief Constructs a sequential active-gate circuit with a known logical gate count.
///
/// @param numQubits Number of logical qubits cycled through as targets.
/// @param gateCount Number of one-qubit H gates to emit.
/// @return Sequential circuit containing exactly @p gateCount active gates.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingClinrBuildSequentialGateCountCircuit(std::size_t numQubits, std::size_t gateCount) {
  CircuitLayout circuitLayout;
  circuitLayout.reserve(gateCount);
  for (std::size_t gateIndex = 0; gateIndex < gateCount; ++gateIndex) {
    const QubitCoordinates qubit = {{static_cast<std::uint16_t>(gateIndex % numQubits)}};
    circuitLayout.push_back({{"H", {qubit}}});
  }
  return circuitLayout;
}

////////////////////////////////////////////////////////////
/// @brief Maps stabilizer-check measurement register entries to @f$\pm 1@f$ signs (index order).
///
/// @param state Simulator whose measurement register contains stabilizer-check outcomes.
/// @param numStabilizers Number of trailing stabilizer measurements to read.
/// @return Sign vector in stabilizer-index order.
/// @throws std::runtime_error If the measurement register is empty, a check-qubit outcome is missing or ambiguous, or
///         the number of signs differs from @p numStabilizers.
////////////////////////////////////////////////////////////
static std::vector<std::int8_t> TestEncodingClinrExtractStabilizerCheckSigns(
    const Simulator& state,
    const std::size_t numStabilizers) {
  const std::size_t stabilizerCount = numStabilizers;
  const QubitCoordinates checkQubit = {0};
  const auto& measurementRegister = state().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    throw std::runtime_error("ExtractStabilizerCheckSigns: empty measurement register");
  }

  std::vector<std::int8_t> signs;
  signs.reserve(stabilizerCount);
  std::size_t stabilizerIndex = numStabilizers;
  for (auto iter = measurementRegister.rbegin(); iter != measurementRegister.rend() && stabilizerIndex > 0; ++iter) {
    --stabilizerIndex;
    const auto outcomeIt = iter->second.find(checkQubit);
    if (outcomeIt == iter->second.end()) {
      throw std::runtime_error("ExtractStabilizerCheckSigns: missing check-qubit outcome");
    }
    const std::int8_t measurementOutcome = outcomeIt->second;
    if (std::abs(measurementOutcome) == 2) {
      throw std::runtime_error("ExtractStabilizerCheckSigns: ambiguous measurement outcome");
    }
    signs.push_back((measurementOutcome < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
  }
  if (signs.size() != stabilizerCount) {
    throw std::runtime_error("ExtractStabilizerCheckSigns: stabilizer outcome count mismatch");
  }
  std::reverse(signs.begin(), signs.end());
  return signs;
}

////////////////////////////////////////////////////////////
/// @brief Pre-check resource state: ideal block 0, bell prep, block-2 Clifford body.
///
/// @param idealBlock0State Source simulator containing the ideal first block.
/// @param bellPrepCircuit Bell-preparation circuit appended to the copied state.
/// @param cliffordCircuit Clifford body appended after Bell preparation.
/// @param encodedQubitCount Number of encoded qubits allocated for the simulator.
/// @param simulatorIdentifier Simulator backend used for the returned state.
/// @return Simulator state after Bell preparation and Clifford evolution.
////////////////////////////////////////////////////////////
static Simulator TestEncodingClinrPreparePreCheckState(
    const Simulator& idealBlock0State,
    const CircuitLayout& bellPrepCircuit,
    const CircuitLayout& cliffordCircuit,
    int encodedQubitCount,
    const std::string& simulatorIdentifier) {
  Simulator state(simulatorIdentifier, encodedQubitCount);
  state = idealBlock0State;
  state().Evolve(bellPrepCircuit);
  state().Evolve(cliffordCircuit);
  return state;
}

////////////////////////////////////////////////////////////
/// @brief Single-cycle layout applying one Pauli on one encoded coordinate.
///
/// @param qubitCoord Encoded coordinate targeted by the Pauli operation.
/// @param pauliLetter Pauli letter used as the operation name.
/// @return One-cycle circuit containing the requested Pauli injection.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingClinrBuildSinglePauliInjectionCircuit(
    const QubitCoordinates& qubitCoord,
    char pauliLetter) {
  return {{{std::string(1, pauliLetter), {qubitCoord}}}};
}

////////////////////////////////////////////////////////////
/// @brief Pauli operator for classical anticommutation checks.
///
/// @param qubitCoord Encoded coordinate assigned in the operator.
/// @param pauliLetter Pauli letter stored at @p qubitCoord.
/// @return Single-site Pauli operator used by helper checks.
////////////////////////////////////////////////////////////
static PauliOperator TestEncodingClinrBuildInjectedPauliOperator(const QubitCoordinates& qubitCoord, char pauliLetter) {
  return PauliOperator{false, {{qubitCoord, pauliLetter}}};
}

////////////////////////////////////////////////////////////
/// @brief Computes the binary symplectic rank of Pauli operators over the two-element Galois field GF(2).
///
/// Operator signs are intentionally ignored because stabilizer independence depends only on
/// the binary X/Z support vectors.
///
/// @param paulis Pauli operators whose support vectors form the matrix rows.
/// @return Rank of the binary symplectic support matrix.
////////////////////////////////////////////////////////////
static std::size_t TestEncodingClinrTestPauliBinaryRank(const std::vector<PauliOperator>& paulis) {
  std::map<QubitCoordinates, std::size_t> qubitIndices;
  for (const auto& pauli : paulis) {
    for (const auto& [qubit, letter] : pauli.second) {
      (void)letter;
      if (!qubitIndices.contains(qubit)) {
        qubitIndices[qubit] = qubitIndices.size();
      }
    }
  }

  const std::size_t numColumns = 2 * qubitIndices.size();
  std::vector<std::vector<bool>> rows(paulis.size(), std::vector<bool>(numColumns, false));
  for (std::size_t row = 0; row < paulis.size(); ++row) {
    for (const auto& [qubit, letter] : paulis[row].second) {
      const std::size_t qubitIndex = qubitIndices.at(qubit);
      rows[row][qubitIndex] = (letter == 'X' || letter == 'Y');
      rows[row][qubitIndices.size() + qubitIndex] = (letter == 'Z' || letter == 'Y');
    }
  }

  std::size_t rank = 0;
  for (std::size_t column = 0; column < numColumns && rank < rows.size(); ++column) {
    auto pivot = std::find_if(rows.begin() + rank, rows.end(), [column](const auto& row) { return row[column]; });
    if (pivot == rows.end()) {
      continue;
    }
    std::iter_swap(rows.begin() + rank, pivot);
    for (std::size_t row = rank + 1; row < rows.size(); ++row) {
      if (!rows[row][column]) {
        continue;
      }
      for (std::size_t remainingColumn = column; remainingColumn < numColumns; ++remainingColumn) {
        rows[row][remainingColumn] = (rows[row][remainingColumn] != rows[rank][remainingColumn]);
      }
    }
    ++rank;
  }
  return rank;
}

////////////////////////////////////////////////////////////
/// @brief Multiplying the two Bell generators produces the correctly signed YY stabilizer.
////////////////////////////////////////////////////////////
TEST(CliNRStabilizerSelection, BellGeneratorProductIsNegativeYY) {
  const QubitCoordinates block1Qubit = {0, 1};
  const QubitCoordinates block2Qubit = {0, 2};
  const PauliOperator xx = {false, {{block1Qubit, 'X'}, {block2Qubit, 'X'}}};
  const PauliOperator zz = {false, {{block1Qubit, 'Z'}, {block2Qubit, 'Z'}}};
  const PauliOperator negativeYY = {true, {{block1Qubit, 'Y'}, {block2Qubit, 'Y'}}};

  EXPECT_EQ(MultiplyPauliOperators(xx, zz), negativeYY);
  EXPECT_EQ(TestEncodingClinrTestPauliBinaryRank({xx, zz}), 2);
  EXPECT_EQ(TestEncodingClinrTestPauliBinaryRank({negativeYY, zz}), 2);
  EXPECT_EQ(TestEncodingClinrTestPauliBinaryRank({xx, negativeYY}), 2);
}

////////////////////////////////////////////////////////////
/// @brief Generated CliNR sets contain X, Z, and product-Y candidates and remain independent.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, RandomizedBellBasesReachGeneratedSets) {
  constexpr std::size_t numQubits = 4;
  constexpr std::size_t gateCount = 32;
  constexpr std::size_t numStabilizerSets = 32;
  const std::string circuitId = "CliNRRandomizedBellBasisSelection";
  const CircuitLayout circuitLayout = TestEncodingClinrBuildSequentialGateCountCircuit(numQubits, gateCount);
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, circuitLayout}};
  const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitId}}}};
  std::unordered_set<char> observedBlock1Paulis;

  for (std::size_t stabilizerSet = 1; stabilizerSet <= numStabilizerSets; ++stabilizerSet) {
    const std::string encodingScheme = "CliNR(1|" + std::to_string(stabilizerSet) + ")";
    Noise noise("Depolarizing", {1e-4, 1e-4, 1});
    Encoding encoding(encodingScheme);
    encoding().Initialize(circuitLayouts, initObsConfigs, noise, false, false);

    const auto& clinr = dynamic_cast<const CliNR&>(encoding());
    const auto subcircuitIndices = TestEncodingClinrCollectCliNRSubcircuitIndices(clinr);
    ASSERT_EQ(subcircuitIndices.size(), 1);
    const auto& stabilizers = clinr.GetPostEntangledRandomStabilizers(subcircuitIndices.front());
    ASSERT_EQ(stabilizers.size(), 3);
    EXPECT_EQ(TestEncodingClinrTestPauliBinaryRank(stabilizers), stabilizers.size());

    for (const auto& stabilizer : stabilizers) {
      const auto block1Term = std::find_if(stabilizer.second.begin(), stabilizer.second.end(), [](const auto& term) {
        return !term.first.empty() && term.first.back() == 1;
      });
      ASSERT_NE(block1Term, stabilizer.second.end());
      EXPECT_TRUE(block1Term->second == 'X' || block1Term->second == 'Y' || block1Term->second == 'Z');
      observedBlock1Paulis.insert(block1Term->second);
    }
  }

  EXPECT_TRUE(observedBlock1Paulis.contains('X'));
  EXPECT_TRUE(observedBlock1Paulis.contains('Y'));
  EXPECT_TRUE(observedBlock1Paulis.contains('Z'));
}

////////////////////////////////////////////////////////////
/// @brief Recomputes one subcircuit's random checks from its signed Bell basis and its generation identity.
///
/// Pairs each generator with block-1 X with the generator with block-1 Z on the same logical qubit, in coordinate
/// order, picks one of the bases {XX, ZZ}, {-YY, ZZ} and {XX, -YY} with DrawIndex(), and samples the checks with
/// PickRandomStabilizers(), all from one std::mt19937_64 engine seeded with DeriveSeed() of @p identity.
///
/// @param generators Post-entangled Bell generators, as stored before the checks in the cache file.
/// @param checkCount Number of checks to draw.
/// @param identity Generation identity text `CliNR(t|i)|j|c` for subcircuit index j and circuit identifier c.
/// @return Expected checks in measurement order.
////////////////////////////////////////////////////////////
static std::vector<PauliOperator> TestEncodingClinrReferenceRandomStabilizers(
    const std::vector<PauliOperator>& generators,
    std::size_t checkCount,
    const std::string& identity) {
  constexpr std::size_t basisCount = 3;
  std::map<QubitCoordinates, std::pair<PauliOperator, PauliOperator>> generatorPairs;
  for (const auto& generator : generators) {
    for (const auto& [qubit, pauli] : generator.second) {
      if (qubit.empty() || qubit.back() != 1) {
        continue;
      }
      QubitCoordinates logicalQubit = qubit;
      logicalQubit.pop_back();
      if (pauli == 'X') {
        generatorPairs[logicalQubit].first = generator;
      } else {
        generatorPairs[logicalQubit].second = generator;
      }
    }
  }
  std::mt19937_64 engine(DeriveSeed(identity));
  std::vector<PauliOperator> basis;
  for (const auto& [logicalQubit, generatorPair] : generatorPairs) {
    (void)logicalQubit;
    const PauliOperator product = MultiplyPauliOperators(generatorPair.first, generatorPair.second);
    const std::size_t choice = DrawIndex(engine, basisCount);
    basis.push_back((choice == 1) ? product : generatorPair.first);
    basis.push_back((choice == 2) ? product : generatorPair.second);
  }
  return PickRandomStabilizers(basis, checkCount, engine);
}

////////////////////////////////////////////////////////////
/// @brief Random checks follow from the identity `CliNR(t|i)|j|c` (subcircuit index j, circuit identifier c) alone:
///        they match an independent recomputation from that identity, are rebuilt unchanged after the cache is
///        deleted, and the cache writes leave no temporary file beside the cache files.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, RandomStabilizersFollowFromTheirIdentity) {
  const std::string encodingScheme = "CliNR(2|1)";
  const std::string circuitId = "CliNRIdentityDerivedStabilizers";
  const std::filesystem::path circuitCacheDirectory = GetEncodingsPath() / "CliNR" / SanitizeFilenameToken(circuitId);
  const std::filesystem::path setDirectory = circuitCacheDirectory / "NumSubcircuits_2" / "RandomStabilizerSet_1";
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestEncodingClinrBuildSequentialGateCountCircuit(4, 32)}};
  const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitId}}}};
  Noise noise("Depolarizing", {1e-4, 1e-4, 1});
  const auto LoadChecks = [&]() {
    Encoding encoding(encodingScheme);
    encoding().Initialize(circuitLayouts, initObsConfigs, noise, false, false);
    const auto& clinr = dynamic_cast<const CliNR&>(encoding());
    return std::vector<std::vector<PauliOperator>>{
        clinr.GetPostEntangledRandomStabilizers(0), clinr.GetPostEntangledRandomStabilizers(1)};
  };

  const auto generated = LoadChecks();
  std::set<std::string> cacheFiles;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(circuitCacheDirectory)) {
    if (entry.is_regular_file()) {
      cacheFiles.insert(std::filesystem::relative(entry.path(), setDirectory).string());
    }
  }
  EXPECT_EQ(cacheFiles, (std::set<std::string>{"Subcircuit_0.bin", "Subcircuit_1.bin"}));
  for (std::size_t subcircuitIndex = 0; subcircuitIndex < generated.size(); ++subcircuitIndex) {
    SCOPED_TRACE(subcircuitIndex);
    const auto& checks = generated[subcircuitIndex];
    const auto records =
        CliNR::ReadStabilizersFromFile(setDirectory / ("Subcircuit_" + std::to_string(subcircuitIndex) + ".bin"));
    ASSERT_GT(records.size(), checks.size());
    const std::vector<PauliOperator> generators(records.begin(), records.end() - checks.size());
    EXPECT_EQ(
        checks,
        TestEncodingClinrReferenceRandomStabilizers(
            generators, checks.size(), encodingScheme + "|" + std::to_string(subcircuitIndex) + "|" + circuitId));
  }

  std::filesystem::remove_all(circuitCacheDirectory);
  EXPECT_EQ(LoadChecks(), generated);
}

////////////////////////////////////////////////////////////
/// @brief A different stabilizer-set index gives a different set, and so does a different subcircuit index even
///        when both subcircuits share the same signed Bell basis.
////////////////////////////////////////////////////////////
TEST_F(CliNREncodingStabilizerFileTest, RandomStabilizersDifferAcrossSetsAndSubcircuits) {
  const std::string circuitId = "CliNRDistinctStabilizerIdentities";
  const std::filesystem::path circuitCacheDirectory = GetEncodingsPath() / "CliNR" / SanitizeFilenameToken(circuitId);
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitId, TestEncodingClinrBuildSequentialGateCountCircuit(4, 32)}};
  const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitId}}}};
  Noise noise("Depolarizing", {1e-4, 1e-4, 1});
  const auto LoadChecks = [&](const std::string& encodingScheme, std::size_t subcircuitIndex) {
    Encoding encoding(encodingScheme);
    encoding().Initialize(circuitLayouts, initObsConfigs, noise, false, false);
    return dynamic_cast<const CliNR&>(encoding()).GetPostEntangledRandomStabilizers(subcircuitIndex);
  };

  EXPECT_NE(LoadChecks("CliNR(1|1)", 0), LoadChecks("CliNR(1|2)", 0));

  const auto firstSubcircuit = LoadChecks("CliNR(2|1)", 0);
  const auto secondSubcircuit = LoadChecks("CliNR(2|1)", 1);
  const std::filesystem::path setDirectory = circuitCacheDirectory / "NumSubcircuits_2" / "RandomStabilizerSet_1";
  const auto firstRecords = CliNR::ReadStabilizersFromFile(setDirectory / "Subcircuit_0.bin");
  const auto secondRecords = CliNR::ReadStabilizersFromFile(setDirectory / "Subcircuit_1.bin");
  ASSERT_GT(firstRecords.size(), firstSubcircuit.size());
  ASSERT_EQ(secondRecords.size(), firstRecords.size());
  // Each subcircuit applies H four times to every qubit, so both subcircuits propagate the Bell basis unchanged.
  ASSERT_TRUE(
      std::equal(
          firstRecords.begin(),
          firstRecords.end() - firstSubcircuit.size(),
          secondRecords.begin(),
          secondRecords.end() - secondSubcircuit.size()));
  EXPECT_NE(firstSubcircuit, secondSubcircuit);
}

////////////////////////////////////////////////////////////
/// @brief Concrete CliNR identifiers use their explicit subcircuit count.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, ConcreteIdentifiersControlSubcircuitCount) {
  const std::array<std::string, 3> encodingSchemes = {"CliNR(1|1)", "CliNR(2|1)", "CliNR(3|1)"};

  for (std::size_t qubitCount : {2u, 4u}) {
    const int circuitDepth = qubitCount;
    SCOPED_TRACE("qubitCount=" + std::to_string(qubitCount) + ", circuitDepth=" + std::to_string(circuitDepth));
    const std::string circuitId = "CliNRSubcircuitCount_n" + std::to_string(qubitCount);
    const CircuitLayout circuitLayout =
        Random::GenerateBrickworkCliffordCircuit(qubitCount, circuitDepth, DeriveSeed(circuitId));

    EXPECT_EQ(TestEncodingClinrCountCliNRSubcircuits(encodingSchemes[0], circuitId, circuitLayout), 1u);
    EXPECT_EQ(TestEncodingClinrCountCliNRSubcircuits(encodingSchemes[1], circuitId, circuitLayout), 2u);
    EXPECT_EQ(TestEncodingClinrCountCliNRSubcircuits(encodingSchemes[2], circuitId, circuitLayout), 3u);
  }
}

////////////////////////////////////////////////////////////
/// @brief Active-only and idle-inclusive gate counts use the requested convention.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, CircuitGateCountOptionallyIncludesIdleQubits) {
  const CircuitLayout circuitLayout = {
      {{"H", {{{0}}}}, {"I", {{{1}}, {{2}}}}}, {{"CNOT", {{{0}}, {{1}}}}, {"I", {{{2}}}}}};

  EXPECT_EQ(CountCircuitGates(circuitLayout), 2);
  EXPECT_EQ(CountCircuitGates(circuitLayout, true), 5);
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit gate counting rejects an unpaired target coordinate.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, CircuitGateCountRejectsOddTwoQubitTargets) {
  const CircuitLayout malformedCircuit = {{{"CNOT", {{{0}}, {{1}}, {{2}}}}}};

  EXPECT_THROW((void)CountCircuitGates(malformedCircuit), std::invalid_argument);
  EXPECT_THROW((void)SplitCircuitIntoSubcircuits(malformedCircuit, 2), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The numerically derived formula produces exact expected subcircuit counts.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, NumericallyDerivedFormulaMatchesExpectedCounts) {
  EXPECT_EQ(CliNR::CalculateNumSubcircuits(2.0, 4, 120, 0.1), 2u);
  EXPECT_EQ(CliNR::CalculateNumSubcircuits(4.0, 4, 120, 0.1), 1u);
  EXPECT_EQ(CliNR::CalculateNumSubcircuits(2.0, 4, 0, 0.1), 1u);
  EXPECT_THROW(
      CliNR::CalculateNumSubcircuits(
          1.0,
          std::numeric_limits<std::size_t>::max(),
          std::numeric_limits<std::size_t>::max(),
          std::numeric_limits<double>::max()),
      std::overflow_error);
}

////////////////////////////////////////////////////////////
/// @brief Parent expansion includes every subcircuit count between endpoint requirements.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, NoiseRangeResolvesEveryIntermediateSubcircuitCount) {
  const auto components = CliNR::GetComponentEncodingSchemes("2.0|1:2", 4, 120, {0.04, 0.15, 2});
  EXPECT_EQ(
      components,
      (std::vector<std::string>{"CliNR(1|1)", "CliNR(1|2)", "CliNR(2|1)", "CliNR(2|2)", "CliNR(3|1)", "CliNR(3|2)"}));
}

////////////////////////////////////////////////////////////
/// @brief CliNR excludes idle qubits when counting nonidentity gates for its check count.
///
/// The circuit contains twelve active operations on four logical qubits. Inactive qubits in
/// each cycle are scheduling gaps without identity operations, so @f$s=12@f$ and the protocol
/// selects @f$\lceil\ln(s/n)\rceil=2@f$ random stabilizers per subcircuit.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, ParameterGateCountExcludesInactiveQubits) {
  constexpr std::size_t numQubits = 4;
  const std::string encodingScheme = "CliNR(1|1)";
  const std::string circuitId = "CliNRActiveOperationCount";
  CircuitLayout circuitLayout;
  circuitLayout.reserve(12);

  for (std::size_t operationIndex = 0; operationIndex < 12; ++operationIndex) {
    const QubitCoordinates first = {{static_cast<std::uint16_t>(operationIndex % numQubits)}};
    if (operationIndex % 3 == 0) {
      circuitLayout.push_back({{"H", {first}}});
    } else if (operationIndex % 3 == 1) {
      circuitLayout.push_back({{"S", {first}}});
    } else {
      const QubitCoordinates second = {{static_cast<std::uint16_t>((operationIndex + 1) % numQubits)}};
      circuitLayout.push_back({{"CX", {first, second}}});
    }
  }

  Noise noise("Depolarizing", {1e-4, 1e-4, 1});
  Encoding encoding(encodingScheme);
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitId, circuitLayout}};
  const CircuitConfigurationMap initObsConfigs = {{PauliEigenstate{}, {{PauliOperator{}, circuitId}}}};

  TestEncodingClinrRemoveCliNRStabilizerCache(circuitId);
  encoding().Initialize(circuitLayouts, initObsConfigs, noise, false, false);

  const auto& clinr = dynamic_cast<const CliNR&>(encoding());
  EXPECT_EQ(clinr.GetPostEntangledRandomStabilizers(0).size(), 2);
  TestEncodingClinrRemoveCliNRStabilizerCache(circuitId);
}

////////////////////////////////////////////////////////////
/// @brief Gate-balanced splitting counts one two-qubit pair as one circuit operation.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, SplitCountsTwoQubitGateOnce) {
  const CircuitLayout circuitLayout = {{{"CX", {{{0}}, {{1}}}}}, {{"H", {{{0}}}}}, {{"S", {{{1}}}}}};

  const std::vector<CircuitLayout> subcircuits = SplitCircuitIntoSubcircuits(circuitLayout, 2);

  ASSERT_EQ(subcircuits.size(), 2);
  ASSERT_EQ(subcircuits[0].size(), 2);
  ASSERT_EQ(subcircuits[1].size(), 1);
  EXPECT_EQ(subcircuits[0][0], circuitLayout[0]);
  EXPECT_EQ(subcircuits[0][1], circuitLayout[1]);
  EXPECT_EQ(subcircuits[1][0], circuitLayout[2]);
}

////////////////////////////////////////////////////////////
/// @brief Exact gate splitting divides a parallel layer at the requested chunk boundary.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, ExactGateSplitCanDivideParallelLayer) {
  const CircuitLayout circuitLayout = {{{"H", {{{0}}, {{1}}, {{2}}, {{3}}, {{4}}}}}, {{"S", {{{0}}, {{1}}, {{2}}}}}};

  const std::vector<CircuitLayout> subcircuits = SplitCircuitIntoSubcircuits(circuitLayout, 3);

  ASSERT_EQ(subcircuits.size(), 3);
  EXPECT_EQ(CountCircuitGates(subcircuits[0]), 3);
  EXPECT_EQ(CountCircuitGates(subcircuits[1]), 3);
  EXPECT_EQ(CountCircuitGates(subcircuits[2]), 2);
  ASSERT_EQ(subcircuits[0].size(), 1);
  ASSERT_EQ(subcircuits[1].size(), 2);
  ASSERT_EQ(subcircuits[2].size(), 1);
  EXPECT_EQ(subcircuits[0][0].at("H").size(), 3);
  EXPECT_EQ(subcircuits[1][0].at("H").size(), 2);
  EXPECT_EQ(subcircuits[1][1].at("S").size(), 1);
  EXPECT_EQ(subcircuits[2][0].at("S").size(), 2);

  StabilizerState originalState(5);
  StabilizerState splitState(5);
  originalState.Evolve(circuitLayout);
  for (const CircuitLayout& subcircuit : subcircuits) {
    splitState.Evolve(subcircuit);
  }
  EXPECT_EQ(
      TestEncodingClinrStabilizerGeneratorsMultiset(originalState),
      TestEncodingClinrStabilizerGeneratorsMultiset(splitState));
}

////////////////////////////////////////////////////////////
/// @brief More requested chunks than gates leaves deterministic empty trailing chunks.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, ExactGateSplitAllowsEmptyTrailingChunks) {
  const CircuitLayout circuitLayout = {{{"H", {{{0}}}}}, {{"S", {{{1}}}}}};

  const std::vector<CircuitLayout> subcircuits = SplitCircuitIntoSubcircuits(circuitLayout, 4);

  ASSERT_EQ(subcircuits.size(), 4);
  EXPECT_EQ(CountCircuitGates(subcircuits[0]), 1);
  EXPECT_EQ(CountCircuitGates(subcircuits[1]), 1);
  EXPECT_TRUE(subcircuits[2].empty());
  EXPECT_TRUE(subcircuits[3].empty());
}

////////////////////////////////////////////////////////////
/// @brief Depth splitting keeps whole cycles together.
////////////////////////////////////////////////////////////
TEST(CliNRSubcircuitSizing, DepthSplitKeepsWholeCycles) {
  const CircuitLayout circuitLayout = {{{"H", {{{0}}, {{1}}, {{2}}}}}, {{"S", {{{0}}}}}, {{"H", {{{1}}}}}};

  const std::vector<CircuitLayout> subcircuits = SplitCircuitIntoSubcircuits(circuitLayout, 2, true);

  ASSERT_EQ(subcircuits.size(), 2);
  ASSERT_EQ(subcircuits[0].size(), 2);
  ASSERT_EQ(subcircuits[1].size(), 1);
  EXPECT_EQ(subcircuits[0][0], circuitLayout[0]);
  EXPECT_EQ(subcircuits[0][1], circuitLayout[1]);
  EXPECT_EQ(subcircuits[1][0], circuitLayout[2]);
}

////////////////////////////////////////////////////////////
/// @brief Controlled-Pauli stabilizer checks flip outcomes iff injected Pauli anticommutes.
///
/// Compares measured baseline signs with stored stabilizer signs, then tests X/Y/Z injections
/// on each supported resource qubit against the corresponding anticommutation prediction.
////////////////////////////////////////////////////////////
TEST(CliNRStabilizerCheck, SignFlipsIffInjectedPauliAnticommutes) {
  constexpr std::size_t numQubits = 4;
  constexpr int circuitDepth = 8;
  const std::string circuitId = "CliNRStabilizerCheckTest";
  const std::string encodingScheme = "CliNR(2|1)";
  const std::string simulatorIdentifier = "StabilizerState";
  const std::string noiseScheme = "Unitary(Z)[GateLevel]";

  const CircuitLayout bodyCircuit = TestEncodingClinrBuildRegisterWideIdentityBody(numQubits, circuitDepth);

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initObs;

  circuitLayouts[circuitId] = bodyCircuit;
  initObs[PauliEigenstate{}] = {{PauliOperator{}, circuitId}};

  TestEncodingClinrRemoveCliNRStabilizerCache(circuitId);

  Encoding encoding(encodingScheme);
  Noise noise(noiseScheme, {1e-3, 1e-3, 1});
  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 0);

  auto& clinr = dynamic_cast<CliNR&>(encoding());
  const std::vector<std::size_t> subcircuitIndices = TestEncodingClinrCollectCliNRSubcircuitIndices(clinr);
  ASSERT_FALSE(subcircuitIndices.empty());

  std::vector<QubitCoordinates> logicalQubits;
  for (std::size_t q = 0; q < numQubits; ++q) {
    logicalQubits.push_back({{static_cast<std::uint16_t>(q)}});
  }
  const CircuitLayout bellPrepCircuit = CliNR::ConstructBellStatePreparationCircuit(logicalQubits);
  const int encodedQubitCount = 3 * numQubits + 1;
  const Simulator idealBlock0State = clinr.EncodeState(PauliEigenstate{}, noise, simulatorIdentifier);

  const auto bodySubcircuits = SplitCircuitIntoSubcircuits(bodyCircuit, subcircuitIndices.size());

  for (const std::size_t subcircuitIndex : subcircuitIndices) {
    SCOPED_TRACE("subcircuitIndex=" + std::to_string(subcircuitIndex));

    const CircuitLayout cliffordCircuit = AppendQubitCoordinate(bodySubcircuits.at(subcircuitIndex), 2);
    const std::vector<PauliOperator>& stabilizers = clinr.GetPostEntangledRandomStabilizers(subcircuitIndex);
    const CircuitLayout checkCircuit = CliNR::ConstructStabilizerCheckCircuit(stabilizers);
    ASSERT_FALSE(stabilizers.empty());

    Simulator baselineState = TestEncodingClinrPreparePreCheckState(
        idealBlock0State, bellPrepCircuit, cliffordCircuit, encodedQubitCount, simulatorIdentifier);
    baselineState().Evolve(checkCircuit);
    const std::vector<std::int8_t> baselineSigns =
        TestEncodingClinrExtractStabilizerCheckSigns(baselineState, stabilizers.size());
    ASSERT_EQ(baselineSigns.size(), stabilizers.size());

    for (std::size_t stabilizerIndex = 0; stabilizerIndex < stabilizers.size(); ++stabilizerIndex) {
      SCOPED_TRACE("stabilizerIndex=" + std::to_string(stabilizerIndex));
      const PauliOperator& measuredStabilizer = stabilizers[stabilizerIndex];
      const std::int8_t expectedSign =
          (measuredStabilizer.first ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
      EXPECT_EQ(baselineSigns[stabilizerIndex], expectedSign);

      for (const auto& [resourceQubit, supportPauliLetter] : measuredStabilizer.second) {
        (void)supportPauliLetter;
        for (const char injectedLetter : {'X', 'Y', 'Z'}) {
          SCOPED_TRACE(
              "resourceQubit=" +
              TestEncodingClinrSerializePauliOperator(
                  TestEncodingClinrBuildInjectedPauliOperator(resourceQubit, injectedLetter)));

          Simulator injectedState = TestEncodingClinrPreparePreCheckState(
              idealBlock0State, bellPrepCircuit, cliffordCircuit, encodedQubitCount, simulatorIdentifier);
          const CircuitLayout injectionCircuit =
              TestEncodingClinrBuildSinglePauliInjectionCircuit(resourceQubit, injectedLetter);
          injectedState().Evolve(injectionCircuit);
          injectedState().Evolve(checkCircuit);

          const std::vector<std::int8_t> injectedSigns =
              TestEncodingClinrExtractStabilizerCheckSigns(injectedState, stabilizers.size());
          ASSERT_EQ(injectedSigns.size(), baselineSigns.size());

          const PauliOperator injectedPauli =
              TestEncodingClinrBuildInjectedPauliOperator(resourceQubit, injectedLetter);
          const bool anticommutes = TestEncodingClinrTestPaulisHaveOddOverlap(injectedPauli, measuredStabilizer);
          const bool signFlipped = (injectedSigns[stabilizerIndex] != baselineSigns[stabilizerIndex]);
          EXPECT_EQ(signFlipped, anticommutes);
        }
      }
    }
  }
}
