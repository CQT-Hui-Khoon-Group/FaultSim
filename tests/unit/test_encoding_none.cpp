////////////////////////////////////////////////////////////
/// @file test_encoding_none.cpp
/// @brief Tests for the None (no-encoding) scheme in FaultSim.
///
/// This test file checks the None encoding integration and behavior through the
/// public interfaces, including:
/// - Construction via the public Encoding API
/// - Initialization with logical circuit layouts and init/observable configurations
/// - Encoding via EncodeCircuits and running via Run under simple noise models
/// - Helper utilities: Clone and NormalizeArgumentFormat (argument validation)
///
/// The tests check the pass-through None encoding against raw logical-circuit expectations,
/// including localization policies that influence noisy init/obs handling.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/None.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <sstream>
#include <test_paths.hpp>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief One point on a fault-count versus expectation sweep for None-encoding plots.
///
/// Same layout as CliNR sweep helpers: stores aggregate statistics over trials at one fault count.
////////////////////////////////////////////////////////////
struct FaultSweepPoint {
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
/// @brief Helper: Construct a minimal logical Memory(+X) circuit body.
///
/// The layout omits explicit initialization and measurement cycles. Those are
/// specified via the initialization/observable configuration map in Initialize.
///
/// @return One-cycle identity body for `Memory(+X)`.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingNoneBuildTrivialMemoryPlusX() {
  CircuitLayout layout;
  // Identity body (single cycle) to keep the test minimal yet valid
  layout.push_back({{"I", {{0}}}});
  return layout;
}

////////////////////////////////////////////////////////////
/// @brief Multi-cycle register-wide identity body for deterministic +Z readout tests.
///
/// Random Clifford bodies are not fixed points of Z measurement from |0...0⟩; identity
/// layers keep the encoded ideal +Z state aligned with the native observable check.
///
/// @param numQubits Number of logical qubit coordinates placed in each identity layer.
/// @param depth Number of identity cycles to emit.
/// @return Circuit body containing @p depth register-wide identity cycles.
////////////////////////////////////////////////////////////
static CircuitLayout TestEncodingNoneBuildRegisterWideIdentityBody(std::size_t numQubits, std::size_t depth) {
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
/// @brief Helper: Build inputs for `EncodingBase::Initialize`
///
/// Populates:
/// - circuitLayouts: maps component identifier to logical circuit layout
/// - initObs: maps `PauliEigenstate` to `(PauliOperator observable, component id)` rows
/// - logicalQubits: maps component identifier to logical qubit coordinates
/// - circuitInfo: maps component identifier to the logical qubit count
///
/// @param circuitLayouts Output map receiving the logical circuit body.
/// @param initObs Output map receiving initialization/observable rows.
/// @param logicalQubits Output map receiving logical qubit coordinates.
/// @param circuitInfo Output map receiving logical qubit counts.
////////////////////////////////////////////////////////////
static void TestEncodingNoneBuildInitializeInputs(
    std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>>& initObs,
    std::unordered_map<std::string, std::vector<QubitCoordinates>>& logicalQubits,
    std::unordered_map<std::string, int>& circuitInfo) {
  circuitLayouts.clear();
  initObs.clear();
  logicalQubits.clear();
  circuitInfo.clear();

  circuitLayouts["Memory(+X)"] = TestEncodingNoneBuildTrivialMemoryPlusX();
  const std::vector<QubitCoordinates> logicalRegister = {{0}};
  initObs[PauliEigenstate{{{0}, {'X', true}}}] = {{PauliOperator{false, {{{0}, 'X'}}}, "Memory(+X)"}};
  logicalQubits["Memory(+X)"] = logicalRegister;
  circuitInfo["Memory(+X)"] = 1;
}

////////////////////////////////////////////////////////////
/// @brief Run one None-encoding shot and return expectation for one circuit.
///
/// @param enc Initialized encoding wrapper.
/// @param noise Initialized noise model/localization state.
/// @param circuitConfig Circuit configuration key expected in native results.
/// @param simulatorIdentifier Simulator backend used for the shot.
/// @return Trial expectation value for @p circuitConfig.
////////////////////////////////////////////////////////////
static double TestEncodingNoneRunSingleNoneShot(
    Encoding& enc,
    Noise& noise,
    const std::string& circuitConfig,
    const std::string& simulatorIdentifier = "StabilizerState") {
  Decoding decoding({NATIVE_DECODER_IDENTIFIER});
  const auto results = enc().Run(noise, decoding, simulatorIdentifier);
  if (!results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER)) {
    throw std::runtime_error("RunSingleNoneShot: missing native decoder key");
  }
  const auto& byCircuit = results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
  if (!byCircuit.contains(circuitConfig)) {
    throw std::runtime_error("RunSingleNoneShot: missing circuit result for config: " + circuitConfig);
  }
  return byCircuit.at(circuitConfig).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Returns whether `gnuplot` appears on `PATH` for optional visualization tests.
///
/// @return True if `command -v gnuplot` succeeds (Unix/macOS shell probe).
////////////////////////////////////////////////////////////
static bool TestEncodingNoneGnuplotAvailableForTests() {
  return std::system("command -v gnuplot >/dev/null 2>&1") == 0;
}

////////////////////////////////////////////////////////////
/// @brief Aggregates mean, variance, and ±1σ-style error bars for one fault-count bucket.
///
/// @param faultCount Fault-count label stored in the returned struct.
/// @param samples Per-trial expectation values at this fault count (may be empty).
/// @return Populated `FaultSweepPoint`; mean and variance are zero when `samples` is empty.
////////////////////////////////////////////////////////////
static FaultSweepPoint TestEncodingNoneComputeFaultSweepPoint(
    std::size_t faultCount,
    const std::vector<double>& samples) {
  FaultSweepPoint point;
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
/// @brief Writes fault-sweep data and, when gnuplot is available, renders a PNG under `RESULTS_PATH`.
///
/// Output lives under `Visualizations/TestSweeps/<testName>/` (no per-encoding subfolder for None).
///
/// @param testName Subdirectory name grouping related sweep plots.
/// @param points Ordered sweep coordinates with statistics per fault count.
/// @throws std::runtime_error If the data file cannot be opened for write.
////////////////////////////////////////////////////////////
static void TestEncodingNoneExportFaultSweepArtifacts(
    const std::string& testName,
    const std::vector<FaultSweepPoint>& points) {
  const std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "TestSweeps" / testName;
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

  if (!TestEncodingNoneGnuplotAvailableForTests() || points.empty()) {
    return;
  }

  const std::filesystem::path imageFile = outputDir / "FaultCount_vs_Expectation.png";
  const double xMin = points.front().faultCount;
  const double xMax = points.back().faultCount;
  std::string safeSubtitle = testName;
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
/// @brief Idle padding preserves existing operations, cycle depth, and nonidentity gate count.
///
/// Covers occupied cycles, a two-qubit gate, partially specified identities, a full
/// identity cycle, and an empty cycle. Re-encoding must produce the same padded body.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, MaterializesMissingBodyIdentities) {
  const std::string circuitConfig = "IdlePadding";
  const CircuitLayout body = {
      {{"H", {{0}, {1}, {2}}}}, {{"CNOT", {{0}, {1}}}}, {{"H", {{0}}}, {"I", {{2}}}}, {{"I", {{2}, {0}, {1}}}}, {}};
  const CircuitLayout expectedBody = {
      {{"H", {{0}, {1}, {2}}}},
      {{"CNOT", {{0}, {1}}}, {"I", {{2}}}},
      {{"H", {{0}}}, {"I", {{2}, {1}}}},
      {{"I", {{2}, {0}, {1}}}},
      {{"I", {{0}, {1}, {2}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitConfig, body}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};
  Noise noise("Depolarizing[GateLevel]", {0.0, 0.0, 1});
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);

  const auto encodedCircuit = encoding().GetEncodedCircuit();
  ASSERT_EQ(encodedCircuit.size(), 1U);
  ASSERT_EQ(encodedCircuit.front().size(), 1U);
  EXPECT_EQ(encodedCircuit.front().front(), expectedBody);
  EXPECT_EQ(encoding().GetLogicalCircuit(), body);
  EXPECT_EQ(circuitLayouts.at(circuitConfig), body);
  EXPECT_EQ(CountCircuitGates(encodedCircuit.front().front()), 5U);
  EXPECT_EQ(CountCircuitGates(body), 5U);
  EXPECT_EQ(CountCircuitGates(encodedCircuit.front().front(), true), CountCircuitGates(body, true));

  encoding().EncodeCircuits(noise);
  EXPECT_EQ(encoding().GetEncodedCircuit(), encodedCircuit);
}

////////////////////////////////////////////////////////////
/// @brief Only the body receives idle padding when preparation or readout is separated.
///
/// Exercises all combinations of noisy initialization and noisy observable flags.
/// Partially occupied boundary cycles and the original logical layout remain unchanged.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, IdlePaddingLeavesInitializationAndObservableSectionsUnchanged) {
  const std::string circuitConfig = "IdlePaddingBoundaries";
  const InstructionCycle initializationCycle = {{"RZ", {{0}}}};
  const InstructionCycle observableCycle = {{"MZ", {{0}}}};
  const CircuitLayout body = {{{"H", {{0}}}, {"I", {{2}}}}, {{"CNOT", {{0}, {1}}}}};
  const CircuitLayout expectedBody = {{{"H", {{0}}}, {"I", {{2}, {1}}}}, {{"CNOT", {{0}, {1}}}, {"I", {{2}}}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};

  for (const bool noisyInitialization : {false, true}) {
    for (const bool noisyObservable : {false, true}) {
      SCOPED_TRACE(
          ::testing::Message() << "noisyInitialization=" << noisyInitialization
                               << ", noisyObservable=" << noisyObservable);
      CircuitLayout logicalLayout = body;
      if (noisyInitialization) {
        logicalLayout.insert(logicalLayout.begin(), initializationCycle);
      }
      if (noisyObservable) {
        logicalLayout.push_back(observableCycle);
      }
      const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitConfig, logicalLayout}};
      Noise noise("Depolarizing[GateLevel]", {0.0, 0.0, 1});
      Encoding encoding("None");
      encoding().Initialize(circuitLayouts, initObs, noise, noisyInitialization, noisyObservable);

      const auto& encodedCircuit = encoding().GetEncodedCircuit();
      const std::size_t bodyIndex = (noisyInitialization ? 1 : 0);
      ASSERT_EQ(encodedCircuit.size(), bodyIndex + 1 + (noisyObservable ? 1 : 0));
      ASSERT_EQ(encodedCircuit[bodyIndex].size(), 1U);
      EXPECT_EQ(encodedCircuit[bodyIndex].front(), expectedBody);
      if (noisyInitialization) {
        ASSERT_EQ(encodedCircuit.front().size(), 1U);
        EXPECT_EQ(encodedCircuit.front().front(), CircuitLayout{initializationCycle});
      }
      if (noisyObservable) {
        ASSERT_EQ(encodedCircuit.back().size(), 1U);
        EXPECT_EQ(encodedCircuit.back().front(), CircuitLayout{observableCycle});
      }
      EXPECT_EQ(encoding().GetLogicalCircuit(), logicalLayout);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Explicit and newly materialized idles use GateLevel's single-qubit noise multiplier.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, MaterializedIdlesUseSingleQubitNoiseStrength) {
  const std::string circuitConfig = "IdlePaddingNoise";
  const CircuitLayout body = {{{"H", {{0}, {1}, {2}}}}, {{"CNOT", {{0}, {1}}}}, {{"H", {{0}}}, {"I", {{1}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitConfig, body}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};
  Noise noise("Depolarizing[GateLevel(1|10)]", {1e-3, 1e-3, 1});
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& multipliers = noise.localization().GetEncodedLocalizedMultipliers();
  ASSERT_EQ(schedule.size(), 8U);
  ASSERT_EQ(multipliers.size(), schedule.size());
  std::size_t identityCount = 0;
  for (std::size_t index = 0; index < schedule.size(); ++index) {
    const auto& location = schedule[index].first;
    if (location.operationType == "I") {
      ++identityCount;
      EXPECT_EQ(location.qubits.size(), 1U);
      EXPECT_NEAR(multipliers[index], 0.1, 1e-12);
    } else if (location.operationType == "H") {
      EXPECT_NEAR(multipliers[index], 0.1, 1e-12);
    } else {
      EXPECT_EQ(location.operationType, "CNOT");
      EXPECT_EQ(location.qubits.size(), 2U);
      EXPECT_NEAR(multipliers[index], 1.0, 1e-12);
    }
  }
  EXPECT_EQ(identityCount, 3U);
}

////////////////////////////////////////////////////////////
/// @brief None: initialize/encode/run with non-noisy init/obs
///
/// Checks end-to-end flow with explicitly ideal initialization and observable flags.
/// Checks:
/// - Initialize succeeds and sets flags to non-noisy
/// - EncodeCircuits runs without error
/// - Run returns a result for the configured circuit with fidelity = 1.0 under zero noise
////////////////////////////////////////////////////////////
TEST(NoneEncoding, InitializeEncodeRun_NoNoiseOnInitOrObs) {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing", noiseRange);

  Encoding enc("None");

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  TestEncodingNoneBuildInitializeInputs(circuitLayouts, initObs, logicalQubits, circuitInfo);

  // Initialize through public API
  EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObs, noise, false, false); });

  // Expect non-noisy init/obs flags
  EXPECT_FALSE(enc().HasNoisyInitalization());
  EXPECT_FALSE(enc().HasNoisyObservables());

  // Explicitly encode and then run
  EXPECT_NO_THROW({ enc().EncodeCircuits(noise); });

  Decoding decoding({"MWPM"});
  auto results = enc().Run(noise, decoding);

  // Validate result shape and expected configuration label
  ASSERT_TRUE(results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  EXPECT_TRUE(results.rejectedConfigurations.empty());
  const auto& byCircuit = results.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
  ASSERT_FALSE(byCircuit.empty());
  ASSERT_TRUE(byCircuit.contains("Memory(+X)"));
  const TrialData& trial = byCircuit.at("Memory(+X)").at(0);

  // With no physical noise and +X -> MX, expect sample fidelity 1
  EXPECT_DOUBLE_EQ(trial.trialExpectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Initialize, encode, and run with a zero-strength amplitude-damping model and ideal SPAM.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, ZeroAmplitudeDampingWithIdealSpamRuns) {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("AmplitudeDamping", noiseRange);

  Encoding enc("None");

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;
  TestEncodingNoneBuildInitializeInputs(circuitLayouts, initObs, logicalQubits, circuitInfo);

  enc().Initialize(circuitLayouts, initObs, noise, false, false);

  // Initialization and observable flags are explicitly false above.
  EXPECT_NO_THROW({ enc().EncodeCircuits(noise); });

  Decoding decoding({"MWPM"});
  EXPECT_NO_THROW({ (void)enc().Run(noise, decoding); });
}

////////////////////////////////////////////////////////////
/// @brief Verify unit fidelity for a noiseless register-wide identity body.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, NoiselessIdentityBodyHasUnitFidelity) {
  std::tuple<double, double, std::size_t> noiseRange{0.0, 0.0, 1};
  Noise noise("Depolarizing", noiseRange);
  noise.localization().UpdateNoiseParameter(0.0, 0);

  Encoding enc("None");
  const std::string circuitConfig = "RandomUniformClifford";
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {std::string(circuitConfig), TestEncodingNoneBuildRegisterWideIdentityBody(5, 12)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, std::string(circuitConfig)}}}};

  EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObs, noise, false, false); });
  EXPECT_NO_THROW({ noise.localization().Initialize(enc, noise); });
  EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

  for (std::size_t shot = 0; shot < 50; ++shot) {
    const double expectation = TestEncodingNoneRunSingleNoneShot(enc, noise, std::string(circuitConfig));
    EXPECT_DOUBLE_EQ(expectation, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief In a noisy setup with faultCount=0, expectation remains ideal.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, NoFaultCountCaseStaysIdeal) {
  std::tuple<double, double, std::size_t> noiseRange{1e-2, 1e-2, 1};
  Noise noise("Depolarizing", noiseRange);
  // Explicit no-fault-count case under a non-zero noise model.
  noise.localization().UpdateNoiseParameter(1e-2, 0);

  Encoding enc("None");
  const std::string circuitConfig = "RandomUniformClifford";
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {std::string(circuitConfig), TestEncodingNoneBuildRegisterWideIdentityBody(5, 12)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, std::string(circuitConfig)}}}};

  EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObs, noise, false, false); });
  EXPECT_NO_THROW({ noise.localization().Initialize(enc, noise); });
  EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });
  for (std::size_t shot = 0; shot < 100; ++shot) {
    const double expectation = TestEncodingNoneRunSingleNoneShot(enc, noise, std::string(circuitConfig));
    EXPECT_DOUBLE_EQ(expectation, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Sweep fault count and ensure runs do not throw across the range.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, FaultCountSweepNoBreaks) {
  std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-3, 1};
  Noise noise("Depolarizing", noiseRange);
  Encoding enc("None");

  const std::string circuitConfig = "RandomUniformClifford";
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {std::string(circuitConfig), Random::GenerateRandomUniformCliffordCircuit(5, 12, true)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, std::string(circuitConfig)}}}};

  EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObs, noise, false, false); });
  EXPECT_NO_THROW({ noise.localization().Initialize(enc, noise); });
  EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

  const std::size_t maxFaultCount = noise.localization().GetFaultLocationCount();

  for (std::size_t faultCount = 0; faultCount <= maxFaultCount; ++faultCount) {
    SCOPED_TRACE("faultCount=" + std::to_string(faultCount));
    noise.localization().UpdateNoiseParameter(1e-3, faultCount);
    EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

    for (std::size_t shot = 0; shot < 10; ++shot) {
      SCOPED_TRACE("shot=" + std::to_string(shot));
      EXPECT_NO_THROW({ (void)TestEncodingNoneRunSingleNoneShot(enc, noise, std::string(circuitConfig)); });
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Bound sampled means to [0, 1] and allow at most a small endpoint increase.
////////////////////////////////////////////////////////////
TEST(NoneEncoding, FaultCountSweepBoundsMeansAndFinalIncrease) {
  std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-3, 1};
  Noise noise("Depolarizing", noiseRange);
  Encoding enc("None");

  const std::string circuitConfig = "RandomUniformClifford";
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {std::string(circuitConfig), Random::GenerateRandomUniformCliffordCircuit(5, 12, true)}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, std::string(circuitConfig)}}}};

  EXPECT_NO_THROW({ enc().Initialize(circuitLayouts, initObs, noise, false, false); });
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
    const std::size_t faultCount = (step * maxFaultCount + (numFaultSteps - 1) / 2) / (numFaultSteps - 1);
    if (std::find(sampledFaultCounts.begin(), sampledFaultCounts.end(), faultCount) == sampledFaultCounts.end()) {
      sampledFaultCounts.push_back(faultCount);
    }
  }
  std::sort(sampledFaultCounts.begin(), sampledFaultCounts.end());

  std::vector<FaultSweepPoint> sweepPoints;
  sweepPoints.reserve(sampledFaultCounts.size());
  for (std::size_t sampleIndex = 0; sampleIndex < sampledFaultCounts.size(); ++sampleIndex) {
    const std::size_t faultCount = sampledFaultCounts[sampleIndex];
    SCOPED_TRACE("faultCount=" + std::to_string(faultCount));
    noise.localization().UpdateNoiseParameter(1e-3, faultCount);
    EXPECT_NO_THROW({ noise.localization().ConstructNoiseMap(enc, noise); });

    std::vector<double> shotExpectations;
    shotExpectations.reserve(shotsPerFaultCount);
    for (std::size_t shot = 0; shot < shotsPerFaultCount; ++shot) {
      SCOPED_TRACE("shot=" + std::to_string(shot));
      const double expectation = TestEncodingNoneRunSingleNoneShot(enc, noise, std::string(circuitConfig));
      EXPECT_GE(expectation, 0.0);
      EXPECT_LE(expectation, 1.0);
      shotExpectations.push_back(expectation);
    }
    sweepPoints.push_back(TestEncodingNoneComputeFaultSweepPoint(faultCount, shotExpectations));
  }

  ASSERT_FALSE(sweepPoints.empty());
  EXPECT_NO_THROW({
    TestEncodingNoneExportFaultSweepArtifacts(
        "NoneEncoding_FaultCountSweepTracksExpectationWithIncreasingFaults", sweepPoints);
  });

  std::vector<double> averageExpectations;
  averageExpectations.reserve(sweepPoints.size());
  for (const auto& point : sweepPoints) {
    averageExpectations.push_back(point.mean);
  }

  const double baseline = averageExpectations.front();
  const double finalValue = averageExpectations.back();
  EXPECT_GE(baseline, 0.0);
  EXPECT_LE(baseline, 1.0);
  EXPECT_GE(finalValue, 0.0);
  EXPECT_LE(finalValue, 1.0);
  // Same trend check style as CliNR: higher-fault average should not exceed baseline by much.
  EXPECT_LE(finalValue, baseline + 0.05);

  for (const double avgExpectation : averageExpectations) {
    EXPECT_GE(avgExpectation, 0.0);
    EXPECT_LE(avgExpectation, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief None: helper utilities (Clone and NormalizeArgumentFormat)
///
/// Validates:
/// - Clone returns a non-null object
/// - NormalizeArgumentFormat enforces no-argument policy for None
////////////////////////////////////////////////////////////
TEST(NoneEncoding, CloneAndArgNormalization) {
  None none("");
  // Clone
  std::unique_ptr<EncodingBase> cloned = none.Clone();
  ASSERT_NE(cloned, nullptr);

  // NormalizeArgumentFormat accepts no args and returns empty string
  EXPECT_EQ(None::NormalizeArgumentFormat(""), "");
  // Passing any arg should throw
  EXPECT_THROW({ (void)None::NormalizeArgumentFormat("default"); }, std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Direct-encoding tests parameterized by simulator backend.
////////////////////////////////////////////////////////////
class NoneSimulatorBackendTest : public ::testing::TestWithParam<std::string> {};

////////////////////////////////////////////////////////////
/// @brief Verify small register z readout all backends.
////////////////////////////////////////////////////////////
TEST_P(NoneSimulatorBackendTest, SmallRegisterZReadoutAllBackends) {
  const std::string& simulatorIdentifier = GetParam();
  constexpr std::size_t numQubits = 3;
  const std::string circuitId = "Memory(+Z)";
  const std::string noiseScheme = "Unitary(Z)[GateLevel]";

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs;
  std::unordered_map<std::string, std::vector<QubitCoordinates>> logicalQubits;
  std::unordered_map<std::string, int> circuitInfo;

  circuitLayouts[circuitId] = TestEncodingNoneBuildRegisterWideIdentityBody(numQubits, 2);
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

  Encoding encoding("None", simulatorIdentifier);
  Noise noise(noiseScheme, {1e-3, 1e-3, 1});
  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 0);

  const double expectation = TestEncodingNoneRunSingleNoneShot(encoding, noise, circuitId, simulatorIdentifier);
  EXPECT_GE(expectation, 0.0);
  EXPECT_LE(expectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Body-idle padding and its ideal inverse preserve noiseless fidelity on every backend.
////////////////////////////////////////////////////////////
TEST_P(NoneSimulatorBackendTest, PaddedBodyPreservesNoiselessFidelity) {
  const std::string& simulatorIdentifier = GetParam();
  const std::string circuitConfig = "IdlePaddingFidelity";
  const CircuitLayout body = {{{"H", {{0}}}}, {{"S", {{1}}}}, {{"CNOT", {{0}, {1}}}}, {{"H", {{2}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitConfig, body}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{}, circuitConfig}}}};
  Encoding encoding("None", simulatorIdentifier);
  Noise noise("Unitary(Z)[GateLevel]", {0.0, 0.0, 1});
  encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.0, 0);

  for (std::size_t shot = 0; shot < 3; ++shot) {
    EXPECT_NEAR(TestEncodingNoneRunSingleNoneShot(encoding, noise, circuitConfig, simulatorIdentifier), 1.0, 1e-12);
  }
}

////////////////////////////////////////////////////////////
/// @brief Register StabilizerState, StateVector, and DensityMatrix backend cases.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    AllSimulatorBackends,
    NoneSimulatorBackendTest,
    ::testing::Values("StabilizerState", "StateVector", "DensityMatrix"));
