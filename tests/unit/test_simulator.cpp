////////////////////////////////////////////////////////////
/// @file test_simulator.cpp
/// @brief Tests for simulator-facing workflows and stabilizer-backed experiment glue code
///
/// Covers backend and prepared-circuit ownership, mapping compatibility, measurement RNGs,
/// resets, noise placement, and template dispatch. Legacy statistics cases exercise Mean
/// independently of simulation.
/// Analytical asymmetric-channel cases check tensor target ordering on both QuEST backends,
/// including prepared execution and nonconsecutive coordinate mappings.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/None.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <test_paths.hpp>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @class TestSimulatorPreparedNoneProbe
/// @brief Exposes prepared ownership and initialized state for direct-encoding checks.
////////////////////////////////////////////////////////////
class TestSimulatorPreparedNoneProbe : public None {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Uses the existing direct-encoding constructor.
    ///
    /// @copydetails None::None
    ////////////////////////////////////////////////////////////
    using None::None;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the first prepared batch for the requested initialization.
    ///
    /// @param initialization Initialization key.
    /// @return Shared immutable executable.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const SimulatorBase::PreparedCircuit> FirstBatch(const PauliEigenstate& initialization) const {
      return preparedEncodedCircuits.at(initialization)->batches.front();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies the initialized state for independent readable/prepared comparison.
    ///
    /// @param initialization Initialization key.
    /// @return Independent mutable simulator.
    ////////////////////////////////////////////////////////////
    Simulator InitialState(const PauliEigenstate& initialization) const {
      return encodedIdealInitalizationStates.at(initialization);
    }
};

////////////////////////////////////////////////////////////
/// @brief Compares the complete three-qubit Pauli basis and measurement bookkeeping.
///
/// @param first Simulator with registered coordinates {0}, {1}, and {2}.
/// @param second Second simulator with the same coordinate mapping.
////////////////////////////////////////////////////////////
static void TestSimulatorExpectPreparedStateEqual(const SimulatorBase& first, const SimulatorBase& second) {
  for (unsigned word = 0; word < 64; ++word) {
    PauliOperator pauli{false, {}};
    unsigned remaining = word;
    for (std::uint16_t q = 0; q < 3; ++q) {
      const char axis = "IXYZ"[remaining % 4];
      remaining /= 4;
      if (axis != 'I')
        pauli.second.emplace(QubitCoordinates{q}, axis);
    }
    EXPECT_NEAR(first.PeekPauliExpectation(pauli), second.PeekPauliExpectation(pauli), 1e-10);
  }
  EXPECT_EQ(first.GetCycleIndex(), second.GetCycleIndex());
  EXPECT_EQ(first.GetMeasurementRegister(), second.GetMeasurementRegister());
}

////////////////////////////////////////////////////////////
/// @brief Prepared gates, generic resets, and measurements match readable execution on all backends.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, PreparedCircuitsMatchCompletePauliBasisForEveryBackend) {
  const std::vector<std::string> gates = {"I",  "H",   "S",   "St",  "SqrtX", "SqrtXt", "X",   "Y",  "Z",  "V",
                                          "W",  "HX",  "HY",  "HZ",  "VX",    "VY",     "VZ",  "WX", "WY", "WZ",
                                          "HW", "HWX", "HWY", "HWZ", "HV",    "HVX",    "HVY", "HVZ"};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator readable(backend, 3), prepared(backend, 3);
    readable().RegisterQubits({{0}, {1}, {2}});
    prepared().RegisterQubits({{0}, {1}, {2}});
    const CircuitLayout initial = {{{"H", {{0}, {2}}}}, {{"CNOT", {{0}, {1}}}}, {{"S", {{1}}}}};
    readable().Evolve(initial);
    prepared().Evolve(initial);
    for (const auto& gate : gates) {
      SCOPED_TRACE(gate);
      const CircuitLayout layout = {{{gate, {{2}, {0}, {0}, {1}}}}};
      const auto executable = prepared().PrepareCircuit(layout);
      readable().Evolve(layout);
      prepared().Evolve(*executable);
      TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    }
    for (const std::string gate : {"CNOT", "CX", "CY", "CZ", "XCY", "SWAP"}) {
      SCOPED_TRACE(gate);
      const CircuitLayout layout = {{{gate, {{0}, {1}, {1}, {2}, {2}, {0}, {2}, {0}}}}};
      readable().Evolve(layout);
      prepared().Evolve(*prepared().PrepareCircuit(layout));
      TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    }
    const CircuitLayout readout = {
        {{"RGHZ2", {{0}, {1}}}},
        {{"MZ", {{0}, {1}}}},
        {{"RX", {{0}, {2}}}},
        {{"MY", {{0}, {1}, {2}}}},
        {{"R_Y", {{0}, {1}}}},
        {{"MX", {{0}, {1}}}},
        {{"R_X", {{1}, {2}}}},
        {{"R_Z", {{0}, {2}}}}};
    readable().BeginConditionedMeasurements(std::vector<std::int8_t>(64, -1));
    prepared().BeginConditionedMeasurements(std::vector<std::int8_t>(64, -1));
    readable().Evolve(readout);
    prepared().Evolve(*prepared().PrepareCircuit(readout));
    const auto a = readable().EndConditionedMeasurements();
    const auto b = prepared().EndConditionedMeasurements();
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].measurementEigenvalue, b[i].measurementEigenvalue);
      EXPECT_NEAR(a[i].plusProbability, b[i].plusProbability, 1e-12);
      EXPECT_NEAR(a[i].minusProbability, b[i].minusProbability, 1e-12);
      EXPECT_EQ(a[i].branchDecisionIndex, b[i].branchDecisionIndex);
      EXPECT_EQ(a[i].resetMeasurement, b[i].resetMeasurement);
    }
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
  }
}

////////////////////////////////////////////////////////////
/// @brief Prepared layouts retain interleaving, source independence, and RNG state during preparation.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, PreparedCircuitLifetimeInterleavingAndRandomness) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator readable(backend, 3);
    readable().RegisterQubits({{0}, {1}, {2}});
    Simulator prepared = readable;
    std::shared_ptr<const SimulatorBase::PreparedCircuit> executable;
    {
      const std::vector<CircuitLayout> layouts = {
          {{{"H", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}}, {{{"Z", {{0}}}}}, CircuitLayout{}};
      executable = prepared().PrepareCircuit(layouts);
      TestSimulatorExpectPreparedStateEqual(readable(), prepared());
      readable().Evolve(layouts);
    }
    prepared().Evolve(*executable);
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    EXPECT_NEAR(prepared().PeekPauliExpectation(PauliOperator{false, {{{0}, 'Z'}}}), -1.0, 1e-12);
    const CircuitLayout random = {{{"RX", {{0}}}}, {{"MZ", {{0}}}}};
    prepared = readable;
    (void)prepared().PrepareCircuit(random);
    {
      Simulator compiler = prepared;
      executable = compiler().PrepareCircuit(random);
    }
    for (unsigned i = 0; i < 64; ++i) {
      readable().Evolve(random);
      prepared().Evolve(*executable);
      EXPECT_EQ(readable().GetMeasurementRegister(), prepared().GetMeasurementRegister());
    }
    prepared().Evolve(*prepared().PrepareCircuit(CircuitLayout{}));
    prepared().Evolve(*prepared().PrepareCircuit(std::vector<CircuitLayout>{}));
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
  }
}

////////////////////////////////////////////////////////////
/// @brief Rejects incompatible execution mappings and invalid preparation targets.
///
/// Unsupported labels retain ordinary execution-time validation.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, PreparedCircuitRejectsIncompatibleMappingsAndTargets) {
  Simulator compiler("StabilizerState", 3);
  compiler().RegisterQubits({{0}, {1}});
  const CircuitLayout layout = {{{"X", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
  const auto circuit = compiler().PrepareCircuit(layout);
  Simulator reversed("StabilizerState", 3);
  reversed().RegisterQubits({{1}, {0}});
  EXPECT_THROW(reversed().Evolve(*circuit), std::invalid_argument);
  EXPECT_EQ(reversed().GetCycleIndex(), 0U);
  EXPECT_EQ(reversed().PeekPauliExpectation(PauliOperator{false, {{{0}, 'Z'}}}), 1.0);
  for (const std::string backend : {"StateVector", "DensityMatrix"}) {
    Simulator other(backend, 3);
    other().RegisterQubits({{0}, {1}});
    EXPECT_THROW(other().Evolve(*circuit), std::invalid_argument);
    EXPECT_EQ(other().GetCycleIndex(), 0U);
  }
  EXPECT_THROW(compiler().PrepareCircuit(CircuitLayout{{{"H", {{2}}}}}), std::invalid_argument);
  EXPECT_THROW(compiler().PrepareCircuit(CircuitLayout{{{"CX", {{0}, {1}, {0}}}}}), std::invalid_argument);
  EXPECT_THROW(compiler().PrepareCircuit(CircuitLayout{{{"CX", {{0}, {0}}}}}), std::invalid_argument);
  compiler().RegisterQubits({{2}});
  EXPECT_NO_THROW(compiler().Evolve(*circuit));
  EXPECT_THROW(compiler().RegisterQubits({{3}, {4}}), std::invalid_argument);
  const auto invalid = compiler().PrepareCircuit(CircuitLayout{{{"InvalidGate", {{0}}}}});
  EXPECT_THROW(compiler().Evolve(*invalid), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Encoding copies share prepared storage and reinitialization replaces only the owner's data.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, EncodingCopiesSharePreparedCircuitsAndReinitializeIndependently) {
  const PauliEigenstate initialization = {{{0}, {'Z', true}}, {{1}, {'Z', true}}, {{2}, {'Z', true}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> observables = {
      {initialization, {{PauliOperator{}, "PreparedNone"}}}};
  Noise noise("Unitary(X)[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    TestSimulatorPreparedNoneProbe encoding("", backend);
    const CircuitLayout body = {{{"H", {{0}, {2}}}}, {{"CNOT", {{0}, {1}}}}, {{"S", {{1}}}}};
    encoding.Initialize({{"PreparedNone", body}}, observables, noise, false, false, backend);
    TestSimulatorPreparedNoneProbe copied = encoding;
    const auto oldBatch = encoding.FirstBatch(initialization);
    EXPECT_EQ(oldBatch.get(), copied.FirstBatch(initialization).get());
    Simulator readable = encoding.InitialState(initialization);
    Simulator prepared = readable;
    readable().Evolve(encoding.GetEncodedCircuit().front());
    prepared().Evolve(*oldBatch);
    TestSimulatorExpectPreparedStateEqual(readable(), prepared());
    encoding.Initialize(
        {{"PreparedNone", CircuitLayout{{{"X", {{0}, {1}, {2}}}}}}}, observables, noise, false, false, backend);
    EXPECT_NE(oldBatch.get(), encoding.FirstBatch(initialization).get());
    EXPECT_EQ(oldBatch.get(), copied.FirstBatch(initialization).get());
    Simulator independent = copied.InitialState(initialization);
    independent().Evolve(*oldBatch);
    TestSimulatorExpectPreparedStateEqual(readable(), independent());
  }
}

////////////////////////////////////////////////////////////
/// @brief Prepared encoding execution preserves noiseless fidelity with ideal or explicit preparation/readout.
///
/// Exercises direct and CliNR execution on all backends, and Steane execution
/// on the stabilizer backend, without allocating a large density-matrix register.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, EncodingRunsPreserveIdealAndNoisyInitializationReadout) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const std::string scheme : {"None", "CliNR(1|1)", "SteaneCode(1|1)"}) {
      if (scheme == "SteaneCode(1|1)" && backend != "StabilizerState")
        continue;
      for (const bool noisy : {false, true}) {
        SCOPED_TRACE(backend + "/" + scheme + (noisy ? "/explicit" : "/ideal"));
        const std::string circuitId = (noisy ? "PreparedEncodingExplicit_n1" : "PreparedEncodingIdeal_n1");
        CircuitLayout layout = {{{"H", {{0}}}}, {{"H", {{0}}}}};
        if (noisy) {
          layout.insert(layout.begin(), {{"RZ", {{0}}}});
          layout.push_back({{"MZ", {{0}}}});
        }
        Noise noise("Unitary(Z)[GateLevel]", {0.0, 0.0, 1});
        Encoding encoding(scheme, backend);
        const PauliEigenstate initialization = {{{0}, {'Z', true}}};
        encoding().Initialize(
            {{circuitId, layout}},
            {{initialization, {{PauliOperator{false, {}}, circuitId}}}},
            noise,
            noisy,
            noisy,
            backend);
        noise.localization().Initialize(encoding, noise);
        noise.localization().UpdateNoiseParameter(0.0, 0);
        Decoding decoding({NATIVE_DECODER_IDENTIFIER});
        const auto result = encoding().Run(noise, decoding, backend);
        ASSERT_EQ(result.acceptedTrials.size(), 1U);
        const auto& trials = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
        ASSERT_EQ(trials.size(), 1U);
        const auto& trial = trials.at(circuitId);
        EXPECT_NEAR(trial.trialExpectation, 1.0, 1e-12);
        EXPECT_NEAR(trial.configurationAcceptanceProbability, 1.0, 1e-12);
        EXPECT_TRUE(result.rejectedConfigurations.empty());
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Test fixture for simulator integration tests
///
/// Uses a temporary directory for configs and scratch artifacts created per test.
////////////////////////////////////////////////////////////
class SimulatorTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Create temporary test directory
      testDir = std::filesystem::temp_directory_path() / "FaultSimSimulatorTest";
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Remove the fixture's temporary directory.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief Build a positive Pauli on qubit {0}.
///
/// @param basis Pauli basis.
/// @return Operator in the requested basis.
////////////////////////////////////////////////////////////
static PauliOperator TestSimulatorSingleQubitPauli(const char basis) {
  return PauliOperator{false, {{{0}, basis}}};
}

////////////////////////////////////////////////////////////
/// @brief Prepare balanced reset-basis outcomes from an initially all-zero register.
///
/// @param simulator Simulator used for the test operation.
/// @param resetOperation Reset primitive whose measurement basis is tested.
////////////////////////////////////////////////////////////
static void TestSimulatorPrepareStateRandomInResetBasis(SimulatorBase& simulator, const std::string& resetOperation) {
  if (resetOperation == "RZ" || resetOperation == "R_Z") {
    simulator.ApplyInstructionCycle({{"H", {{0}}}});
  }
}

////////////////////////////////////////////////////////////
/// @brief Samples repeated random Z measurements from freshly prepared @f$|+\rangle@f$ states.
///
/// Each iteration first resets the qubit to @f$|0\rangle@f$. The reset is deterministic after
/// the preceding Z measurement, so only the subsequent random Z measurement consumes the
/// backend's measurement RNG after the first iteration. The initial reset may
/// also consume randomness if the supplied state is not a Z eigenstate.
///
/// @param simulator One-qubit simulator reset and measured repeatedly.
/// @param sampleCount Number of balanced Z measurements to collect.
/// @return Measurement bits: true denotes eigenvalue -1, false denotes +1.
////////////////////////////////////////////////////////////
static std::vector<bool> TestSimulatorSamplePlusStateMeasurementSequence(
    Simulator& simulator,
    const std::size_t sampleCount) {
  std::vector<bool> measuredOneOutcomes;
  measuredOneOutcomes.reserve(sampleCount);
  for (std::size_t sample = 0; sample < sampleCount; ++sample) {
    simulator().RZ({0});
    simulator().H({0});
    measuredOneOutcomes.push_back(simulator().MZ({0}).at(0) < 0);
  }
  return measuredOneOutcomes;
}

////////////////////////////////////////////////////////////
/// @brief Ordinary and recording-only GHZ readout preserve conditional probabilities and collapsed states.
///
/// A repeated readout call exercises deterministic measurement after collapse. A forced-branch
/// execution supplies an independent state comparison for each sampled outcome.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, UnforcedMeasurementsMatchForcedBranchStates) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const char axis : {'X', 'Y', 'Z'}) {
      SCOPED_TRACE(backend + " " + axis);
      Simulator initial(backend, 3);
      CircuitLayout preparation = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"CNOT", {{1}, {2}}}}};
      if (axis != 'Z')
        preparation.push_back({{"H", {{0}, {1}, {2}}}});
      if (axis == 'Y')
        preparation.push_back({{"S", {{0}, {1}, {2}}}});
      initial().Evolve(preparation);
      const auto Measure = [&](Simulator& simulator) {
        const std::vector<std::uint64_t> targets = {2, 0, 1};
        auto outcomes =
            ((axis == 'X') ? simulator().MX(targets)
                           : ((axis == 'Y') ? simulator().MY(targets) : simulator().MZ(targets)));
        const auto repeated =
            ((axis == 'X') ? simulator().MX({2}) : ((axis == 'Y') ? simulator().MY({2}) : simulator().MZ({2})));
        outcomes.push_back(repeated.at(0));
        return outcomes;
      };
      for (const bool recording : {false, true}) {
        std::size_t negativeCount = 0;
        for (std::size_t sample = 0; sample < 128; ++sample) {
          Simulator observed = initial;
          observed.ReseedMeasurementRNG(1900 + sample);
          if (recording)
            observed().BeginConditionedMeasurements();
          const auto outcomes = Measure(observed);
          ASSERT_EQ(outcomes.size(), 4u);
          EXPECT_EQ(std::abs(outcomes.front()), 2);
          const std::int8_t eigenvalue = ((outcomes.front() < 0) ? -1 : 1);
          negativeCount += eigenvalue < 0;
          for (std::size_t index = 1; index < outcomes.size(); ++index)
            EXPECT_EQ(outcomes[index], eigenvalue);
          if (recording) {
            const auto records = observed().EndConditionedMeasurements();
            ASSERT_EQ(records.size(), outcomes.size());
            for (std::size_t index = 0; index < records.size(); ++index) {
              EXPECT_EQ(records[index].measurementEigenvalue, eigenvalue);
              EXPECT_FALSE(records[index].resetMeasurement);
              EXPECT_EQ(
                  records[index].branchDecisionIndex, (index == 0) ? std::optional<std::size_t>{0} : std::nullopt);
              EXPECT_NEAR(records[index].plusProbability, (index == 0) ? 0.5 : ((eigenvalue > 0) ? 1.0 : 0.0), 1e-12);
              EXPECT_NEAR(records[index].minusProbability, 1.0 - records[index].plusProbability, 1e-12);
            }
          }
          Simulator reference = initial;
          reference().BeginConditionedMeasurements({eigenvalue});
          EXPECT_EQ(Measure(reference), outcomes);
          reference().EndConditionedMeasurements();
          TestSimulatorExpectPreparedStateEqual(observed(), reference());
        }
        EXPECT_GT(negativeCount, 32u);
        EXPECT_LT(negativeCount, 96u);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Stim measurement batches retain sequential semantics for repeated targets in each basis.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, StabilizerRepeatedTargetsMatchSequentialReadout) {
  for (const char axis : {'X', 'Y', 'Z'}) {
    for (const bool recording : {false, true}) {
      Simulator batch("StabilizerState", 3);
      batch().Evolve(CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"CNOT", {{1}, {2}}}}});
      if (axis != 'Z')
        batch().H({0, 1, 2});
      if (axis == 'Y')
        batch().S({0, 1, 2});
      batch.ReseedMeasurementRNG(123);
      Simulator sequential = batch;
      if (recording) {
        batch().BeginConditionedMeasurements();
        sequential().BeginConditionedMeasurements();
      }
      const auto Measure = [&](Simulator& state, const std::vector<std::uint64_t>& targets) {
        if (axis == 'X')
          return state().MX(targets);
        if (axis == 'Y')
          return state().MY(targets);
        return state().MZ(targets);
      };
      const std::vector<std::uint64_t> targets = {2, 0, 2, 1};
      const auto observed = Measure(batch, targets);
      std::vector<std::int8_t> expected;
      for (const auto target : targets)
        expected.push_back(Measure(sequential, {target}).at(0));
      EXPECT_EQ(observed, expected);
      if (recording) {
        const auto first = batch().EndConditionedMeasurements();
        const auto second = sequential().EndConditionedMeasurements();
        ASSERT_EQ(first.size(), second.size());
        for (std::size_t index = 0; index < first.size(); ++index) {
          EXPECT_EQ(first[index].measurementEigenvalue, second[index].measurementEigenvalue);
          EXPECT_EQ(first[index].branchDecisionIndex, second[index].branchDecisionIndex);
          EXPECT_DOUBLE_EQ(first[index].plusProbability, second[index].plusProbability);
          EXPECT_DOUBLE_EQ(first[index].minusProbability, second[index].minusProbability);
        }
      }
      TestSimulatorExpectPreparedStateEqual(batch(), sequential());
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Ordinary Z batches match recorded sequential readout, including RNG continuation across tableau blocks.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, ZBatchPreservesSequentialStateAndRandomStream) {
  for (const std::size_t width : {3u, 65u, 130u}) {
    for (const bool deterministic : {false, true}) {
      for (std::uint64_t seed = 0; seed < 12; ++seed) {
        SCOPED_TRACE(std::to_string(width) + ":" + std::to_string(deterministic) + ":" + std::to_string(seed));
        Simulator batch("StabilizerState", width);
        for (std::size_t index = 0; index < width; index += 3) {
          if (!deterministic)
            batch().H({index});
          else
            batch().X({index});
          if (index + 1 < width)
            batch().CNOT({index, index + 1});
        }
        batch.ReseedMeasurementRNG(seed);
        Simulator reference = batch;
        std::vector<std::uint64_t> targets;
        for (std::size_t index = width; index > 0; --index)
          targets.push_back(index - 1);
        targets.push_back(width - 1);
        targets.push_back(0);
        reference().BeginConditionedMeasurements();
        std::vector<std::int8_t> expected;
        for (const auto target : targets)
          expected.push_back(reference().MZ({target}).at(0));
        const auto records = reference().EndConditionedMeasurements();
        const auto observed = batch().MZ(targets);
        ASSERT_EQ(observed, expected);
        ASSERT_EQ(records.size(), targets.size());
        for (std::size_t index = 0; index < targets.size(); ++index) {
          EXPECT_EQ(std::abs(observed[index]), records[index].branchDecisionIndex.has_value() ? 2 : 1);
        }
        EXPECT_EQ(
            std::string(static_cast<const StabilizerState&>(batch())),
            std::string(static_cast<const StabilizerState&>(reference())));
        EXPECT_TRUE(batch().MZ({}).empty());
        for (std::size_t index = 0; index < width; ++index) {
          batch().H({index});
          reference().H({index});
        }
        reference().BeginConditionedMeasurements();
        expected.clear();
        for (const auto target : targets)
          expected.push_back(reference().MZ({target}).at(0));
        reference().EndConditionedMeasurements();
        EXPECT_EQ(batch().MZ(targets), expected);
        EXPECT_EQ(
            std::string(static_cast<const StabilizerState&>(batch())),
            std::string(static_cast<const StabilizerState&>(reference())));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A supplied branch prefix leaves later branches random and records reset measurements separately.
////////////////////////////////////////////////////////////
TEST(SimulatorMeasurementTest, PartialConditioningPreservesRandomBranchesAndResetRecords) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    bool sawPositive = false;
    bool sawNegative = false;
    for (std::size_t sample = 0; sample < 64; ++sample) {
      Simulator state(backend, 3);
      state().Evolve(CircuitLayout{{{"H", {{0}, {1}, {2}}}}});
      state.ReseedMeasurementRNG(2800 + sample);
      state().BeginConditionedMeasurements({-1});
      const auto outcomes = state().MZ({0, 0, 1});
      ASSERT_EQ(outcomes.size(), 3u);
      EXPECT_EQ(outcomes[0], -2);
      EXPECT_EQ(outcomes[1], -1);
      EXPECT_EQ(std::abs(outcomes[2]), 2);
      sawPositive |= (outcomes[2] > 0);
      sawNegative |= (outcomes[2] < 0);
      state().RZ({2});
      EXPECT_EQ(state().MZ({2}).at(0), 1);
      const auto records = state().EndConditionedMeasurements();
      ASSERT_EQ(records.size(), 5u);
      EXPECT_EQ(records[0].branchDecisionIndex, 0u);
      EXPECT_FALSE(records[1].branchDecisionIndex.has_value());
      EXPECT_EQ(records[2].branchDecisionIndex, 1u);
      EXPECT_EQ(records[3].branchDecisionIndex, 2u);
      EXPECT_TRUE(records[3].resetMeasurement);
      EXPECT_FALSE(records[4].resetMeasurement);
      EXPECT_FALSE(records[4].branchDecisionIndex.has_value());
      for (const std::size_t index : {0u, 2u, 3u}) {
        EXPECT_DOUBLE_EQ(records[index].plusProbability, 0.5);
        EXPECT_DOUBLE_EQ(records[index].minusProbability, 0.5);
      }
      EXPECT_DOUBLE_EQ(records[1].minusProbability, 1.0);
      EXPECT_DOUBLE_EQ(records[4].plusProbability, 1.0);
    }
    EXPECT_TRUE(sawPositive);
    EXPECT_TRUE(sawNegative);
  }
}

////////////////////////////////////////////////////////////
/// @brief Simulator construction and basic functionality
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorConstruction) {
  EXPECT_NO_THROW(Simulator("StabilizerState", 2));
  EXPECT_NO_THROW(Simulator("StateVector", 2));
  EXPECT_NO_THROW(Simulator("DensityMatrix", 2));
}

////////////////////////////////////////////////////////////
/// @brief Verify simulator identifier query.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorIdentifierQuery) {
  EXPECT_EQ(Simulator("StabilizerState", 2).GetSimulatorIdentifier(), "StabilizerState");
  EXPECT_EQ(Simulator("StateVector", 2).GetSimulatorIdentifier(), "StateVector");
  EXPECT_EQ(Simulator("DensityMatrix", 2).GetSimulatorIdentifier(), "DensityMatrix");
}

////////////////////////////////////////////////////////////
/// @brief Verify measurement rng explicit seeds are backend local and reproducible.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MeasurementRngExplicitSeedsAreBackendLocalAndReproducible) {
  const std::vector<std::string> simulatorIdentifiers = {"StabilizerState", "StateVector", "DensityMatrix"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator first(simulatorIdentifier, 1);
    Simulator second(simulatorIdentifier, 1);
    Simulator different(simulatorIdentifier, 1);
    first.ReseedMeasurementRNG(0x0123456789ABCDEFULL);
    second.ReseedMeasurementRNG(0x0123456789ABCDEFULL);
    different.ReseedMeasurementRNG(0xFEDCBA9876543210ULL);

    const std::vector<bool> firstSequence = TestSimulatorSamplePlusStateMeasurementSequence(first, 128);
    const std::vector<bool> secondSequence = TestSimulatorSamplePlusStateMeasurementSequence(second, 128);
    const std::vector<bool> differentSequence = TestSimulatorSamplePlusStateMeasurementSequence(different, 128);

    EXPECT_EQ(firstSequence, secondSequence) << "simulator=" << simulatorIdentifier;
    EXPECT_NE(firstSequence, differentSequence) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify cached state copies can receive independent measurement streams.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CachedStateCopiesCanReceiveIndependentMeasurementStreams) {
  const std::vector<std::string> simulatorIdentifiers = {"StabilizerState", "StateVector", "DensityMatrix"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator cachedIdealState(simulatorIdentifier, 1);
    cachedIdealState.ReseedMeasurementRNG(0x13579BDF2468ACE0ULL);
    cachedIdealState().H({0});

    Simulator unchangedCopyA = cachedIdealState;
    Simulator unchangedCopyB = cachedIdealState;
    EXPECT_EQ(unchangedCopyA().MZ({0}), unchangedCopyB().MZ({0})) << "simulator=" << simulatorIdentifier;

    std::set<bool> observedBranches;
    for (std::uint64_t trialSeed = 0; trialSeed < 64; ++trialSeed) {
      Simulator trial = cachedIdealState;
      trial.ReseedMeasurementRNG(trialSeed);
      observedBranches.insert(trial().MZ({0}).at(0) < 0);
    }
    EXPECT_EQ(observedBranches.size(), 2U) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify measurement rng reseeding preserves state and bookkeeping.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MeasurementRngReseedingPreservesStateAndBookkeeping) {
  const std::vector<std::string> simulatorIdentifiers = {"StabilizerState", "StateVector", "DensityMatrix"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator simulator(simulatorIdentifier, 1);
    simulator().ApplyInstructionCycle({{"MZ", {{0}}}});
    simulator().H({0});

    const double expectationBefore = simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X'));
    const auto measurementRegisterBefore = simulator().GetMeasurementRegister();
    const std::uint64_t cycleBefore = simulator().GetCycleIndex();

    EXPECT_NO_THROW(simulator.ReseedMeasurementRNG());
    EXPECT_NEAR(simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X')), expectationBefore, 1e-12)
        << "simulator=" << simulatorIdentifier;
    EXPECT_EQ(simulator().GetMeasurementRegister(), measurementRegisterBefore) << "simulator=" << simulatorIdentifier;
    EXPECT_EQ(simulator().GetCycleIndex(), cycleBefore) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify deterministic measurements do not advance measurement rng.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, DeterministicMeasurementsDoNotAdvanceMeasurementRng) {
  const std::vector<std::string> simulatorIdentifiers = {"StabilizerState", "StateVector", "DensityMatrix"};

  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator withDeterministicMeasurement(simulatorIdentifier, 1);
    Simulator withoutDeterministicMeasurement(simulatorIdentifier, 1);
    withDeterministicMeasurement.ReseedMeasurementRNG(0xA5A5A5A55A5A5A5AULL);
    withoutDeterministicMeasurement.ReseedMeasurementRNG(0xA5A5A5A55A5A5A5AULL);

    EXPECT_EQ(withDeterministicMeasurement().MZ({0}).at(0), 1);
    withDeterministicMeasurement().H({0});
    withoutDeterministicMeasurement().H({0});

    EXPECT_EQ(withDeterministicMeasurement().MZ({0}).at(0), withoutDeterministicMeasurement().MZ({0}).at(0))
        << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify measurement sampling matches balanced born probability.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MeasurementSamplingMatchesBalancedBornProbability) {
  const std::vector<std::string> simulatorIdentifiers = {"StabilizerState", "StateVector", "DensityMatrix"};

  constexpr std::size_t sampleCount = 4096;
  for (const std::string& simulatorIdentifier : simulatorIdentifiers) {
    Simulator simulator(simulatorIdentifier, 1);
    simulator.ReseedMeasurementRNG(0xC001D00D12345678ULL);
    const std::vector<bool> outcomes = TestSimulatorSamplePlusStateMeasurementSequence(simulator, sampleCount);
    const double measuredOneFrequency =
        static_cast<double>(std::count(outcomes.begin(), outcomes.end(), true)) / static_cast<double>(sampleCount);
    EXPECT_NEAR(measuredOneFrequency, 0.5, 0.04) << "simulator=" << simulatorIdentifier;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify single qubit resets prepare requested eigenstates for all backends.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SingleQubitResetsPrepareRequestedEigenstatesForAllBackends) {
  ////////////////////////////////////////////////////////////
  /// @brief Reset primitive and the expected Pauli eigenstate it prepares.
  ////////////////////////////////////////////////////////////
  struct ResetCase {
      ////////////////////////////////////////////////////////////
      /// @brief Reset primitive to apply.
      ////////////////////////////////////////////////////////////
      std::string operation;

      ////////////////////////////////////////////////////////////
      /// @brief Pauli basis in which the resulting state is checked.
      ////////////////////////////////////////////////////////////
      char basis;

      ////////////////////////////////////////////////////////////
      /// @brief Expected Pauli eigenvalue after reset, +1 or -1.
      ////////////////////////////////////////////////////////////
      double expectedExpectation;
  };

  const std::vector<std::string> simulatorIdentifiers = {"StabilizerState", "StateVector", "DensityMatrix"};
  const std::vector<ResetCase> resetCases = {
      {"RZ", 'Z', 1.0}, {"R_Z", 'Z', -1.0}, {"RX", 'X', 1.0}, {"R_X", 'X', -1.0}, {"RY", 'Y', 1.0}, {"R_Y", 'Y', -1.0}};

  constexpr std::uint32_t baseSeed = 0xC0FFEEu;
  constexpr std::size_t trials = 64;
  constexpr double tolerance = 1e-9;

  for (const auto& simulatorIdentifier : simulatorIdentifiers) {
    for (const auto& resetCase : resetCases) {
      for (std::size_t trial = 0; trial < trials; trial++) {
        Simulator simulator(simulatorIdentifier, 1, std::mt19937(baseSeed + trial));

        TestSimulatorPrepareStateRandomInResetBasis(simulator(), resetCase.operation);
        simulator().ApplyInstructionCycle({{resetCase.operation, {{0}}}});

        EXPECT_NEAR(
            simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli(resetCase.basis)),
            resetCase.expectedExpectation,
            tolerance)
            << "simulator=" << simulatorIdentifier << " reset=" << resetCase.operation << " trial=" << trial;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Asymmetric unitary and Kraus channels preserve physical tensor target ordering.
///
/// Analytic Z expectations independently check both backend adapters, physical target orders,
/// coordinate registration orders and readable/prepared execution. The damping channel only
/// maps |01> to |00>; its unaffected |10> branch must remain unchanged on every trajectory.
////////////////////////////////////////////////////////////
TEST(SimulatorNoiseTest, AsymmetricChannelsRespectTensorTargetOrder) {
  const QubitCoordinates first{9}, second{27}, spectator{44};
  const PauliEigenstate initialization = {{first, {'Z', true}}, {second, {'Z', true}}};
  for (const std::string scheme : {"Unitary(X|1|0|0)", "Unitary(X|0|1|0)", "AmplitudeDamping(1|0|0|0|0)"}) {
    const bool damping = scheme.starts_with("AmplitudeDamping");
    const double infidelity = damping ? 0.2 : 0.1;
    for (const bool reverseTargets : {false, true}) {
      const std::vector<QubitCoordinates> targets = reverseTargets
          ? std::vector<QubitCoordinates>{second, first} : std::vector<QubitCoordinates>{first, second};
      const CircuitLayout layout = {{{"CZ", targets}}};
      Noise noise(scheme + "[GateLevel(1)]", {infidelity, infidelity, 1});
      Encoding encoding("None", "StateVector");
      encoding().Initialize(
          {{"TensorOrdering", layout}},
          {{initialization, {{PauliOperator{false, {{first, 'Z'}}}, "TensorOrdering"}}}},
          noise, false, false, "StateVector");
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(infidelity, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      for (const std::string backend : {"StateVector", "DensityMatrix"}) {
        for (const bool reverseRegistration : {false, true}) {
          for (const bool prepared : {false, true}) {
            for (unsigned basis = 0; basis < (damping ? 2U : 1U); ++basis) {
              SCOPED_TRACE(backend + scheme + " targets=" + std::to_string(reverseTargets) + " mapping=" +
                           std::to_string(reverseRegistration) + " prepared=" + std::to_string(prepared) +
                           " basis=" + std::to_string(basis));
              const std::size_t shots = !damping || backend == "DensityMatrix" ? 1 : (basis == 0 ? 8 : 4000);
              std::array<double, 3> expected = {1.0, 1.0, 1.0}, sums{}, squares{};
              if (damping) {
                expected[basis] = basis == 0 ? -1.0 : 2.0 * infidelity - 1.0;
              } else {
                expected[scheme == "Unitary(X|1|0|0)" ? 0 : 1] = 1.0 - 2.0 * infidelity;
              }
              const std::vector<QubitCoordinates> coordinates = {targets[0], targets[1], spectator};
              for (std::size_t shot = 0; shot < shots; ++shot) {
                Simulator simulator(backend, 3);
                simulator().RegisterQubits(reverseRegistration
                    ? std::vector<QubitCoordinates>{second, first, spectator}
                    : std::vector<QubitCoordinates>{first, second, spectator});
                simulator.ReseedMeasurementRNG(200000 + shot);
                if (damping) simulator().Evolve(CircuitLayout{{{"X", {targets[basis]}}}});
                if (prepared) {
                  simulator().Evolve(*simulator().PrepareCircuit(layout), {}, noise);
                } else {
                  simulator().Evolve(layout, {}, noise);
                }
                for (std::size_t index = 0; index < coordinates.size(); ++index) {
                  const double value = simulator().PeekPauliExpectation({false, {{coordinates[index], 'Z'}}});
                  ASSERT_TRUE(std::isfinite(value));
                  sums[index] += value;
                  squares[index] += value * value;
                }
              }
              for (std::size_t index = 0; index < coordinates.size(); ++index) {
                const double mean = sums[index] / shots;
                const double variance = shots > 1 ? std::max(0.0, (squares[index] / shots - mean * mean) / (shots - 1)) : 0.0;
                const double tolerance = damping && backend == "StateVector" && basis == 1 && index == 1
                    ? 6.0 * std::sqrt(variance) + 0.002 : 1e-12;
                EXPECT_NEAR(mean, expected[index], tolerance);
              }
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Native CNOT, CY and SWAP retain analytic control/target semantics on both execution paths.
////////////////////////////////////////////////////////////
TEST(SimulatorPreparedTest, NativeTwoQubitOrderingMatchesAnalyticStates) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const bool reversed : {false, true}) {
      const std::uint16_t control = reversed ? 1 : 0, target = reversed ? 0 : 1;
      for (const bool prepared : {false, true}) {
        SCOPED_TRACE(backend + " reversed=" + std::to_string(reversed) + " prepared=" + std::to_string(prepared));
        const auto evolve = [prepared](Simulator& simulator, const CircuitLayout& layout) {
          if (prepared) simulator().Evolve(*simulator().PrepareCircuit(layout));
          else simulator().Evolve(layout);
        };
        for (unsigned basis = 0; basis < 4; ++basis) {
          Simulator simulator(backend, 2);
          simulator().RegisterQubits({{0}, {1}});
          if (basis & 1U) simulator().X({0});
          if (basis & 2U) simulator().X({1});
          evolve(simulator, CircuitLayout{{{"CNOT", {{control}, {target}}}}});
          const unsigned expected = basis ^ (((basis >> control) & 1U) << target);
          for (std::uint16_t qubit = 0; qubit < 2; ++qubit) {
            EXPECT_NEAR(simulator().PeekPauliExpectation({false, {{{qubit}, 'Z'}}}),
                        ((expected >> qubit) & 1U) ? -1.0 : 1.0, 1e-12);
          }
        }
        Simulator phase(backend, 2);
        phase().RegisterQubits({{0}, {1}});
        phase().H({control});
        evolve(phase, CircuitLayout{{{"CY", {{control}, {target}}}}});
        EXPECT_NEAR(phase().PeekPauliExpectation({false, {{{control}, 'X'}, {{target}, 'Y'}}}), 1.0, 1e-12);
        EXPECT_NEAR(phase().PeekPauliExpectation({false, {{{control}, 'Y'}, {{target}, 'X'}}}), 1.0, 1e-12);
        EXPECT_NEAR(phase().PeekPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'Z'}}}), 1.0, 1e-12);
        Simulator swap(backend, 2);
        swap().RegisterQubits({{0}, {1}});
        swap().X({control});
        evolve(swap, CircuitLayout{{{"SWAP", {{control}, {target}}}}});
        EXPECT_NEAR(swap().PeekPauliExpectation({false, {{{control}, 'Z'}}}), 1.0, 1e-12);
        EXPECT_NEAR(swap().PeekPauliExpectation({false, {{{target}, 'Z'}}}), -1.0, 1e-12);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify noise placement for ordinary and paired gates, resets, and measurement.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, NoisePlacementOrdersOrdinaryGatesAndOverridesResetAndMeasurement) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const std::vector<std::string> simulatorIdentifiers = {"StabilizerState", "StateVector", "DensityMatrix"};
  const std::vector<NoisePlacement> placements = {NoisePlacement::before, NoisePlacement::after};

  const auto RunNoisyLayout = [](const std::string& simulatorIdentifier,
                                 NoisePlacement placement,
                                 const CircuitLayout& layout) {
    Noise noise("Unitary(X)[CircuitLevel]", {0.1, 0.1, 1}, "ChannelInfidelity(WRST)", placement);
    Encoding encoding("None", simulatorIdentifier);
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"PlacementCircuit", layout}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>, ProjectHash<PauliEigenstate>> initObs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "PlacementCircuit"}}}};
    encoding().Initialize(circuitLayouts, initObs, noise, false, false, simulatorIdentifier);
    noise.localization().Initialize(encoding, noise);
    const std::size_t faultCount =
        ((simulatorIdentifier == "StabilizerState") ? noise.localization().GetFaultLocationCount() : 0);
    noise.localization().UpdateNoiseParameter(1.0, faultCount);

    SampledFaultConfiguration faultConfiguration;
    if (simulatorIdentifier == "StabilizerState") {
      // Force the X branch at every site so this placement test does not
      // depend on channel-decomposition preprocessing or random sampling.
      const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
      const std::uint16_t xLabelIndex = labelIndexMap.at("X");
      const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
      for (std::size_t siteIndex = 0; siteIndex < schedule.size(); ++siteIndex) {
        const CircuitLocation& location = schedule[siteIndex].first;
        auto& cycleFaults = faultConfiguration[location.cycleIndex];
        auto& placementFaults =
            ((noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex) == NoisePlacement::before)
                 ? cycleFaults.first
                 : cycleFaults.second);
        placementFaults.first.push_back(siteIndex);
        placementFaults.second.push_back(xLabelIndex);
      }
    }

    Simulator simulator(simulatorIdentifier, GetQubitCoordinates(layout).size(), std::mt19937(0xBEEFu));
    Simulator vectorSimulator = simulator;
    const auto coordinates = GetQubitCoordinates(layout);
    const std::vector<QubitCoordinates> registrationOrder(coordinates.begin(), coordinates.end());
    simulator().RegisterQubits(registrationOrder);
    vectorSimulator().RegisterQubits(registrationOrder);
    Simulator preparedSimulator = simulator;
    const auto preparedCircuit = simulator().PrepareCircuit(layout);
    simulator().BeginConditionedMeasurements(std::vector<std::int8_t>(32, 1));
    vectorSimulator().BeginConditionedMeasurements(std::vector<std::int8_t>(32, 1));
    preparedSimulator().BeginConditionedMeasurements(std::vector<std::int8_t>(32, 1));
    simulator().Evolve(CircuitLayout{}, faultConfiguration, noise);
    simulator().Evolve(layout, faultConfiguration, noise);
    vectorSimulator().Evolve(std::vector<CircuitLayout>{layout}, faultConfiguration, noise);
    preparedSimulator().Evolve(*preparedCircuit, faultConfiguration, noise);
    const auto measurements = simulator().EndConditionedMeasurements();
    const auto vectorMeasurements = vectorSimulator().EndConditionedMeasurements();
    const auto preparedMeasurements = preparedSimulator().EndConditionedMeasurements();
    EXPECT_EQ(simulator().GetCycleIndex(), preparedSimulator().GetCycleIndex());
    EXPECT_EQ(simulator().GetMeasurementRegister(), preparedSimulator().GetMeasurementRegister());
    EXPECT_EQ(measurements.size(), preparedMeasurements.size());
    for (std::size_t i = 0; i < std::min(measurements.size(), preparedMeasurements.size()); ++i) {
      EXPECT_EQ(measurements[i].measurementEigenvalue, preparedMeasurements[i].measurementEigenvalue);
      EXPECT_NEAR(measurements[i].plusProbability, preparedMeasurements[i].plusProbability, 1e-12);
      EXPECT_NEAR(measurements[i].minusProbability, preparedMeasurements[i].minusProbability, 1e-12);
      EXPECT_EQ(measurements[i].branchDecisionIndex, preparedMeasurements[i].branchDecisionIndex);
      EXPECT_EQ(measurements[i].resetMeasurement, preparedMeasurements[i].resetMeasurement);
    }
    EXPECT_EQ(simulator().GetCycleIndex(), vectorSimulator().GetCycleIndex());
    EXPECT_EQ(simulator().GetMeasurementRegister(), vectorSimulator().GetMeasurementRegister());
    EXPECT_EQ(measurements.size(), vectorMeasurements.size());
    for (std::size_t i = 0; i < std::min(measurements.size(), vectorMeasurements.size()); ++i) {
      EXPECT_EQ(measurements[i].measurementEigenvalue, vectorMeasurements[i].measurementEigenvalue);
      EXPECT_NEAR(measurements[i].plusProbability, vectorMeasurements[i].plusProbability, 1e-12);
      EXPECT_EQ(measurements[i].branchDecisionIndex, vectorMeasurements[i].branchDecisionIndex);
      EXPECT_EQ(measurements[i].resetMeasurement, vectorMeasurements[i].resetMeasurement);
    }
    for (const auto& qubit : GetQubitCoordinates(layout)) {
      for (const char basis : {'X', 'Y', 'Z'}) {
        const PauliOperator pauli{false, {{qubit, basis}}};
        EXPECT_NEAR(simulator().PeekPauliExpectation(pauli), vectorSimulator().PeekPauliExpectation(pauli), 1e-12);
        EXPECT_NEAR(simulator().PeekPauliExpectation(pauli), preparedSimulator().PeekPauliExpectation(pauli), 1e-12);
      }
    }
    return simulator;
  };

  for (const auto& simulatorIdentifier : simulatorIdentifiers) {
    for (const NoisePlacement placement : placements) {
      Simulator ordinaryGate = RunNoisyLayout(simulatorIdentifier, placement, {{{"H", {{0}}}}});
      const double expectedX = ((placement == NoisePlacement::before) ? -1.0 : 1.0);
      EXPECT_NEAR(ordinaryGate().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X')), expectedX, 1e-9)
          << "simulator=" << simulatorIdentifier << " placement=" << NoisePlacementToString(placement);

      Simulator reset = RunNoisyLayout(simulatorIdentifier, placement, {{{"RZ", {{0}}}}});
      EXPECT_NEAR(reset().PeekPauliExpectation(TestSimulatorSingleQubitPauli('Z')), -1.0, 1e-9)
          << "simulator=" << simulatorIdentifier << " placement=" << NoisePlacementToString(placement);

      Simulator resetBatch = RunNoisyLayout(simulatorIdentifier, placement, {{{"RZ", {{0}, {1}}}}});
      for (std::uint16_t coordinate : {0, 1}) {
        EXPECT_NEAR(resetBatch().PeekPauliExpectation(PauliOperator{false, {{{coordinate}, 'Z'}}}), -1.0, 1e-9);
      }

      Simulator pairedGates = RunNoisyLayout(simulatorIdentifier, placement, {{{"CNOT", {{0}, {1}, {2}, {3}}}}});
      EXPECT_NEAR(
          pairedGates().PeekPauliExpectation(PauliOperator{false, {{{1}, 'Z'}}}),
          (placement == NoisePlacement::before) ? 1.0 : -1.0,
          1e-9);

      Simulator measurement = RunNoisyLayout(simulatorIdentifier, placement, {{{"MZ", {{0}}}}});
      const auto& measurementHistory = measurement().GetMeasurementRegister();
      ASSERT_FALSE(measurementHistory.empty());
      const auto& outcomes = measurementHistory.rbegin()->second;
      ASSERT_TRUE(outcomes.contains({{0}}));
      EXPECT_EQ(outcomes.at({{0}}), -1) << "simulator=" << simulatorIdentifier
                                        << " placement=" << NoisePlacementToString(placement);

      Simulator mixedCycle =
          RunNoisyLayout(simulatorIdentifier, placement, {{{"H", {{0}}}, {"RZ", {{1}}}, {"MZ", {{2}}}}});
      EXPECT_NEAR(mixedCycle().PeekPauliExpectation(TestSimulatorSingleQubitPauli('X')), expectedX, 1e-9);
      EXPECT_NEAR(mixedCycle().PeekPauliExpectation(PauliOperator{false, {{{1}, 'Z'}}}), -1.0, 1e-9);
      const auto& mixedMeasurementHistory = mixedCycle().GetMeasurementRegister();
      ASSERT_FALSE(mixedMeasurementHistory.empty());
      EXPECT_EQ(mixedMeasurementHistory.rbegin()->second.at({{2}}), -1);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Single-layout evolution preserves vector-path measurements and consecutive cycle numbering.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SingleLayoutMatchesVectorEvolutionForEveryBackend) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator single(backend, 2);
    Simulator multiple(backend, 2);
    const CircuitLayout bell = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
    const CircuitLayout readout = {{{"MZ", {{0}, {1}}}}, {{"RX", {{0}, {1}}}}};
    single().Evolve(CircuitLayout{});
    multiple().Evolve(std::vector<CircuitLayout>{});
    EXPECT_EQ(single().GetCycleIndex(), 0U);
    EXPECT_EQ(multiple().GetCycleIndex(), 0U);
    single().Evolve(bell);
    multiple().Evolve(std::vector<CircuitLayout>{bell});
    for (const char basis : {'X', 'Y', 'Z'}) {
      const PauliOperator pauli{false, {{{0}, basis}, {{1}, basis}}};
      EXPECT_NEAR(single().PeekPauliExpectation(pauli), multiple().PeekPauliExpectation(pauli), 1e-12);
    }
    single().BeginConditionedMeasurements({-1, 1, 1});
    multiple().BeginConditionedMeasurements({-1, 1, 1});
    single().Evolve(readout);
    multiple().Evolve(std::vector<CircuitLayout>{readout});
    const auto a = single().EndConditionedMeasurements();
    const auto b = multiple().EndConditionedMeasurements();
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].measurementEigenvalue, b[i].measurementEigenvalue);
      EXPECT_NEAR(a[i].plusProbability, b[i].plusProbability, 1e-12);
      EXPECT_NEAR(a[i].minusProbability, b[i].minusProbability, 1e-12);
      EXPECT_EQ(a[i].branchDecisionIndex, b[i].branchDecisionIndex);
      EXPECT_EQ(a[i].resetMeasurement, b[i].resetMeasurement);
    }
    EXPECT_EQ(single().GetMeasurementRegister(), multiple().GetMeasurementRegister());
    EXPECT_EQ(single().GetCycleIndex(), 4U);
    EXPECT_EQ(multiple().GetCycleIndex(), 4U);
  }
}

////////////////////////////////////////////////////////////
/// @brief Unequal-depth vector layouts remain interleaved rather than executing sequentially.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, VectorEvolutionPreservesInterleavingForEveryBackend) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator simulator(backend, 1);
    const CircuitLayout first = {{{"H", {{0}}}}, {{"H", {{0}}}}};
    const CircuitLayout second = {{{"Z", {{0}}}}};
    simulator().Evolve(std::vector<CircuitLayout>{first, second, CircuitLayout{}});
    EXPECT_EQ(simulator().GetCycleIndex(), 2U);
    EXPECT_NEAR(simulator().PeekPauliExpectation(TestSimulatorSingleQubitPauli('Z')), -1.0, 1e-12);
  }
}

////////////////////////////////////////////////////////////
/// @brief Assignment copies entangled state data independently for every simulator backend.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CopyAssignmentPreservesIndependentEntangledStateForEveryBackend) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator ideal(backend, 2);
    const CircuitLayout bell = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
    ideal().Evolve(bell);
    Simulator trial;
    trial = ideal;
    EXPECT_EQ(trial.GetSimulatorIdentifier(), backend);
    EXPECT_EQ(trial().GetNumQubits(), 2U);
    const PauliOperator xx{false, {{{0}, 'X'}, {{1}, 'X'}}};
    const PauliOperator zz{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
    EXPECT_NEAR(trial().PeekPauliExpectation(xx), 1, 1e-12);
    EXPECT_NEAR(trial().PeekPauliExpectation(zz), 1, 1e-12);
    ideal().Z({0});
    EXPECT_NEAR(ideal().PeekPauliExpectation(xx), -1, 1e-12);
    EXPECT_NEAR(trial().PeekPauliExpectation(xx), 1, 1e-12);
    trial().X({1});
    EXPECT_NEAR(trial().PeekPauliExpectation(zz), -1, 1e-12);
    EXPECT_NEAR(ideal().PeekPauliExpectation(zz), 1, 1e-12);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify default constructed has no backend.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, DefaultConstructedHasNoBackend) {
  Simulator empty;
  EXPECT_FALSE(empty.HasBackend());
  EXPECT_THROW(empty(), std::logic_error);
}

////////////////////////////////////////////////////////////
/// @brief Verify copy assign populates default constructed.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CopyAssignPopulatesDefaultConstructed) {
  Simulator ideal("StabilizerState", 2);
  Simulator trial;
  trial = ideal;
  EXPECT_TRUE(trial.HasBackend());
  EXPECT_EQ(trial.GetSimulatorIdentifier(), "StabilizerState");
  EXPECT_EQ(trial().GetNumQubits(), ideal().GetNumQubits());
}

////////////////////////////////////////////////////////////
/// @brief Verify copy from empty simulator stays empty.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, CopyFromEmptySimulatorStaysEmpty) {
  Simulator empty;
  Simulator copy(empty);
  EXPECT_FALSE(copy.HasBackend());
  EXPECT_THROW(copy(), std::logic_error);
}

////////////////////////////////////////////////////////////
/// @brief Verify moved from has no backend.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MovedFromHasNoBackend) {
  Simulator source("StabilizerState", 2);
  Simulator moved(std::move(source));
  EXPECT_TRUE(moved.HasBackend());
  EXPECT_FALSE(source.HasBackend());
  EXPECT_THROW(source(), std::logic_error);
}

////////////////////////////////////////////////////////////
/// @brief Verify simulator invalid identifier.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorInvalidIdentifier) {
  EXPECT_THROW(Simulator("QuestBackend", 2), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Smoke-test stabilizer construction for positive qubit counts one through five.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, StabilizerConstructionAcceptsOneThroughFiveQubits) {
  // Test StabilizerState parameter validation
  EXPECT_NO_THROW(StabilizerState(1));  // 1 qubit
  EXPECT_NO_THROW(StabilizerState(2));  // 2 qubits
  EXPECT_NO_THROW(StabilizerState(3));  // 3 qubits

  // Test that we can create states with different qubit counts
  for (std::size_t numQubits = 1; numQubits <= 5; ++numQubits) {
    EXPECT_NO_THROW(StabilizerState state(numQubits));
  }
}

////////////////////////////////////////////////////////////
/// @brief simulator statistical computations
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorStatisticalComputations) {
  // Test statistical functions using available Statistics functions
  std::vector<std::vector<double>> testDataSets = {
      {1.0, 2.0, 3.0, 4.0, 5.0}, {0.1, 0.2, 0.3, 0.4, 0.5}, {10.0, 20.0, 30.0, 40.0, 50.0}};

  for (const auto& data : testDataSets) {
    // Test basic statistics using available functions
    double mean = Mean(data);
    EXPECT_GE(mean, 0.0);
    EXPECT_TRUE(std::isfinite(mean));

    // Test that mean is within reasonable bounds
    double minVal = *std::min_element(data.begin(), data.end());
    double maxVal = *std::max_element(data.begin(), data.end());
    EXPECT_GE(mean, minVal);
    EXPECT_LE(mean, maxVal);
  }
}

////////////////////////////////////////////////////////////
/// @brief Check Mean on all-one vectors with representative batch lengths.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, MeanOfOnesAcrossVectorLengths) {
  // Exercise several positive vector lengths, without invoking batch execution.
  std::vector<std::size_t> validBatchSizes = {1, 10, 100, 1000, 10000};

  for (std::size_t batchSize : validBatchSizes) {
    EXPECT_GT(batchSize, 0U);

    // Test that batch size works with statistical functions
    std::vector<double> batchData(batchSize, 1.0);
    double mean = Mean(batchData);
    EXPECT_DOUBLE_EQ(mean, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief simulator error handling and edge cases
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, SimulatorErrorHandlingAndEdgeCases) {
  // Test with empty data
  std::vector<double> emptyData;
  EXPECT_THROW(Mean(emptyData), std::invalid_argument);

  // Test with single value
  std::vector<double> singleData = {42.0};
  double singleMean = Mean(singleData);
  EXPECT_NEAR(singleMean, 42.0, 1e-10);

  // Test with identical values
  std::vector<double> identicalData = {5.0, 5.0, 5.0, 5.0, 5.0};
  double identicalMean = Mean(identicalData);
  EXPECT_NEAR(identicalMean, 5.0, 1e-10);
}

////////////////////////////////////////////////////////////
/// @brief Check unweighted and uniformly weighted means on 10,000 values, without timing.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, UniformWeightedMeanMatchesMeanForTenThousandValues) {
  // Test with large dataset
  std::vector<double> largeData;
  for (std::size_t i = 0; i < 10000; ++i) {
    largeData.push_back(i);
  }

  double largeMean = Mean(largeData);
  EXPECT_NEAR(largeMean, 4999.5, 1e-10);

  // Compare the uniformly weighted mean with the unweighted result.
  std::vector<double> largeWeights(largeData.size(), 1.0);
  double largeWeightedMean = Mean(largeData, largeWeights);
  EXPECT_NEAR(largeWeightedMean, largeMean, 1e-10);
}

////////////////////////////////////////////////////////////
/// @brief Local helpers for comparing coordinate-labeled stabilizer generators.
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
/// @brief Serialize the global sign and sorted coordinate/axis terms.
///
/// @param p Pauli operator to serialize.
/// @return Signed canonical Pauli comparison string.
////////////////////////////////////////////////////////////
static std::string TestSimulatorSerializePauliOperator(const PauliOperator& p) {
  std::ostringstream oss;
  oss << (p.first ? '-' : '+');
  std::vector<std::pair<std::string, char>> entries;
  entries.reserve(p.second.size());
  for (const auto& [coord, ch] : p.second) {
    std::ostringstream key;
    key << '(';
    for (std::size_t i = 0; i < coord.size(); ++i) {
      if (i != 0) {
        key << ',';
      }
      key << coord[i];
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
/// @brief Canonicalize generator strings without discarding multiplicities.
///
/// @param gens Pauli generator list.
/// @return Multiset of serialized Pauli generators.
////////////////////////////////////////////////////////////
static std::multiset<std::string> TestSimulatorToMultiset(const std::vector<PauliOperator>& gens) {
  std::multiset<std::string> out;
  for (const auto& g : gens) {
    out.insert(TestSimulatorSerializePauliOperator(g));
  }
  return out;
}

////////////////////////////////////////////////////////////
/// @brief Create an empty stabilizer state and explicitly register consecutive coordinates.
///
/// @param numQubits Number of qubits in the test register.
/// @param rng Random engine used by the fixture.
/// @return All-zero state with the requested coordinate mapping.
////////////////////////////////////////////////////////////
static StabilizerState TestSimulatorMakeRegisteredState(std::size_t numQubits, std::mt19937& rng) {
  StabilizerState state(0, rng);
  for (std::size_t i = 0; i < numQubits; ++i) {
    state.AddQubits({QubitCoordinates{static_cast<std::uint16_t>(i)}});
  }
  return state;
}

////////////////////////////////////////////////////////////
/// @brief ApplyTemplatedOperation, RGHZn, and stabilizer-template dispatch
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, Rghz3MatchesManualGhzGenerators) {
  std::mt19937 rng;
  rng.seed(12345);
  StabilizerState state = TestSimulatorMakeRegisteredState(3, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("RGHZ3", {0, 1, 2}, meas);

  const auto& gens = state.GetStabilizerGenerators();
  ASSERT_EQ(gens.size(), 3u);
  PauliOperator xxx{false, {{{0}, 'X'}, {{1}, 'X'}, {{2}, 'X'}}};
  PauliOperator ziz{false, {{{0}, 'Z'}, {{2}, 'Z'}}};
  PauliOperator izz{false, {{{1}, 'Z'}, {{2}, 'Z'}}};
  EXPECT_EQ(TestSimulatorToMultiset(gens), TestSimulatorToMultiset({xxx, ziz, izz}));
}

////////////////////////////////////////////////////////////
/// @brief Grouped GHZ reset prepares two independent three-qubit GHZ states.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, Rghz3TwoGroupsHaveIndependentGhzCorrelations) {
  std::mt19937 rng;
  rng.seed(99);
  StabilizerState state = TestSimulatorMakeRegisteredState(6, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_NO_THROW(state.ApplyOperation("RGHZ3", {0, 1, 2, 3, 4, 5}, meas));
  EXPECT_EQ(state.GetStabilizerGenerators().size(), 6u);
  for (const std::uint16_t first : {0, 3}) {
    const std::uint16_t second = first + 1;
    const std::uint16_t third = first + 2;
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{first}, 'X'}, {{second}, 'X'}, {{third}, 'X'}}}), 1);
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{first}, 'Z'}, {{second}, 'Z'}}}), 1);
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{second}, 'Z'}, {{third}, 'Z'}}}), 1);
  }
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}, {{3}, 'Z'}}}), 0);
}

////////////////////////////////////////////////////////////
/// @brief Verify rghz3 bad grouping throws.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, Rghz3BadGroupingThrows) {
  StabilizerState state(3);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_THROW(state.ApplyOperation("RGHZ3", {0, 1}, meas), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verify one qubit template matches direct v.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, OneQubitTemplateMatchesDirectV) {
  std::mt19937 rng;
  rng.seed(7);
  StabilizerState viaTemplate = TestSimulatorMakeRegisteredState(1, rng);
  StabilizerState direct = TestSimulatorMakeRegisteredState(1, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  viaTemplate.ApplyTemplatedOperation(GetStabilizerChannelCircuitLayouts(1).at("V"), 1, {0}, meas);
  direct.V({0});
  EXPECT_EQ(
      TestSimulatorToMultiset(viaTemplate.GetStabilizerGenerators()),
      TestSimulatorToMultiset(direct.GetStabilizerGenerators()));
}

////////////////////////////////////////////////////////////
/// @brief Verify two qubit stabilizer label via apply operation.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, TwoQubitStabilizerLabelViaApplyOperation) {
  StabilizerState state(2);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_NO_THROW(state.ApplyOperation("RIX", {0, 1}, meas));
}

////////////////////////////////////////////////////////////
/// @brief Verify two qubit stabilizer label two groups.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, TwoQubitStabilizerLabelTwoGroups) {
  StabilizerState state(4);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_NO_THROW(state.ApplyOperation("RIX", {0, 1, 2, 3}, meas));
}

////////////////////////////////////////////////////////////
/// @brief Verify unknown operation throws.
////////////////////////////////////////////////////////////
TEST(SimulatorTemplatedOperation, UnknownOperationThrows) {
  StabilizerState state(2);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  EXPECT_THROW(state.ApplyOperation("NotARealGate", {0}, meas), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Smoke-test stabilizer gate dispatch and independently check a fixed-data mean.
////////////////////////////////////////////////////////////
TEST_F(SimulatorTest, GateDispatchAndIndependentMeanSmoke) {
  // Test integration with StabilizerState
  StabilizerState state(2);
  std::unordered_map<std::uint64_t, std::int8_t> measurementRegister;
  EXPECT_NO_THROW(state.ApplyOperation("H", {0}, measurementRegister));
  EXPECT_NO_THROW(state.ApplyOperation("CNOT", {0, 1}, measurementRegister));

  // Test integration with statistical functions
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
  double mean = Mean(data);
  EXPECT_NEAR(mean, 3.0, 1e-10);

  // Additional bounds on the independently calculated mean.
  EXPECT_TRUE(std::isfinite(mean));
  EXPECT_GE(mean, 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Selective postselection preserves probabilities, resets, and unselected randomness.
////////////////////////////////////////////////////////////
TEST(SimulatorPostselection, SelectiveChecksPreserveConditionalProbabilitiesAcrossBackends) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator state(backend, 3);
    state().Evolve({CircuitLayout{{{"H", {{0}, {1}, {2}}}}}});
    state().BeginPostselectedMeasurements({{{0}, 1}, {{1}, -1}});
    state().Evolve({CircuitLayout{{{"MZ", {{0}, {1}}}}}});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 0.25);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0, 1e-12);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{1}, 'Z'}}}), -1.0, 1e-12);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{2}, 'X'}}}), 1.0, 1e-12);

    Simulator bell(backend, 2);
    bell().Evolve({CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}}});
    bell().BeginPostselectedMeasurements({{{0}, 1}, {{1}, 1}});
    bell().Evolve({CircuitLayout{{{"MZ", {{0}, {1}}}}}});
    EXPECT_DOUBLE_EQ(bell().EndPostselectedMeasurements(), 0.5);

    Simulator reset(backend, 1);
    reset().Evolve({CircuitLayout{{{"H", {{0}}}}}});
    reset().BeginPostselectedMeasurements({{{0}, -1}});
    reset().Evolve({CircuitLayout{{{"RZ", {{0}}}}}});
    EXPECT_DOUBLE_EQ(reset().EndPostselectedMeasurements(), 1.0);
    EXPECT_NEAR(reset().PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0, 1e-12);
    reset().BeginPostselectedMeasurements({{{0}, -1}});
    reset().Evolve({CircuitLayout{{{"MZ", {{0}}}}}});
    EXPECT_DOUBLE_EQ(reset().EndPostselectedMeasurements(), 0.0);
    EXPECT_NEAR(reset().PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0, 1e-12);

    bool sawPlus = false;
    bool sawMinus = false;
    for (std::uint64_t seed = 1; seed <= 64; ++seed) {
      Simulator random(backend, 1);
      random.ReseedMeasurementRNG(seed);
      random().Evolve({CircuitLayout{{{"H", {{0}}}}}});
      random().BeginPostselectedMeasurements({{{7}, 1}});
      random().Evolve({CircuitLayout{{{"MZ", {{0}}}}}});
      EXPECT_DOUBLE_EQ(random().EndPostselectedMeasurements(), 1.0);
      const auto outcome = random().GetMeasurementRegister().rbegin()->second.at({0});
      sawPlus |= outcome > 0;
      sawMinus |= outcome < 0;
    }
    EXPECT_TRUE(sawPlus);
    EXPECT_TRUE(sawMinus);
  }
}

////////////////////////////////////////////////////////////
/// @brief Passing measurement branches affect later gates, and session misuse is rejected.
////////////////////////////////////////////////////////////
TEST(SimulatorPostselection, ConditionsBeforeLaterGatesAndKeepsSessionsSeparate) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    Simulator state(backend, 2);
    state().Evolve({CircuitLayout{{{"H", {{0}}}}}});
    EXPECT_THROW(state().EndPostselectedMeasurements(), std::logic_error);
    EXPECT_THROW(state().BeginPostselectedMeasurements({{{0}, 0}}), std::invalid_argument);
    state().BeginPostselectedMeasurements({{{0}, -1}});
    EXPECT_THROW(state().BeginConditionedMeasurements(), std::logic_error);
    EXPECT_THROW(state().BeginPostselectedMeasurements({}), std::logic_error);
    state().Evolve({CircuitLayout{{{"MZ", {{0}}}}, {{"CNOT", {{0}, {1}}}}}});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 0.5);
    EXPECT_NEAR(state().PeekPauliExpectation({false, {{{1}, 'Z'}}}), -1.0, 1e-12);
    state().BeginConditionedMeasurements();
    EXPECT_THROW(state().BeginPostselectedMeasurements({}), std::logic_error);
    EXPECT_TRUE(state().EndConditionedMeasurements().empty());
    state().BeginPostselectedMeasurements({});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 1.0);
  }
}
