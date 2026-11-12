////////////////////////////////////////////////////////////
/// @file test_operation_batch.cpp
/// @brief Ordered overlapping batches agree with complete sequential occurrences.
///
/// Compares batched gate/reset execution with complete sequential occurrences
/// on the supported simulators. Repeated targets must preserve composite-operation
/// order without interleaving the primitive steps of separate occurrences.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Simulator/PauliFrame.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/SimulatorBase.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>

#include <gtest/gtest.h>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Compares signed expectations of the complete three-qubit Pauli basis.
///
/// @param a First simulator state.
/// @param b Second simulator state to compare.
////////////////////////////////////////////////////////////
static void TestOperationBatchExpectSameState(const SimulatorBase& a, const SimulatorBase& b) {
  for (unsigned word = 0; word < 64; ++word) {
    PauliOperator p{false, {}};
    unsigned bits = word;
    for (std::uint16_t q = 0; q < 3; ++q, bits /= 4) {
      if (bits % 4) {
        p.second.emplace(QubitCoordinates{q}, "IXYZ"[bits % 4]);
      }
    }
    EXPECT_NEAR(a.PeekPauliExpectation(p), b.PeekPauliExpectation(p), ACCUMULATED_ROUNDING_TOLERANCE) << word;
  }
}

////////////////////////////////////////////////////////////
/// @brief Creates an entangled, phase-sensitive initial state in registered coordinate order.
///
/// @param backend Simulator identifier.
/// @param variant Initial-state fixture variant.
/// @return Prepared simulator for operation-order tests.
////////////////////////////////////////////////////////////
static Simulator TestOperationBatchInitialState(const std::string& backend, unsigned variant = 0) {
  Simulator state(backend, 3);
  state().RegisterQubits({{0}, {1}, {2}});
  state().H({0, 2});
  state().CNOT({0, 1});
  state().S({1});
  if (variant) {
    state().H({1});
    state().S({0, 2});
    state().CNOT({1, 2});
  }
  return state;
}

////////////////////////////////////////////////////////////
/// @brief Applies an ordered target list as complete one- or two-qubit occurrences.
///
/// @param state Simulator state used for the operation.
/// @param gate Operation identifier.
/// @param targets Physical targets in application order.
/// @param width Targets per sequential operation.
////////////////////////////////////////////////////////////
static void TestOperationBatchApplySequential(
    SimulatorBase& state,
    const std::string& gate,
    const std::vector<QubitCoordinates>& targets,
    std::size_t width) {
  for (std::size_t i = 0; i < targets.size(); i += width) {
    state.ApplyInstructionCycle(
        {{gate, std::vector<QubitCoordinates>(targets.begin() + i, targets.begin() + i + width)}});
  }
}

////////////////////////////////////////////////////////////
/// @brief Duplicate detection retains order and validates all pairs before executing any.
////////////////////////////////////////////////////////////
TEST(OperationBatchTest, DetectionAndPairValidation) {
  EXPECT_FALSE(HasRepeatedOperationTargets({}));
  EXPECT_FALSE(HasRepeatedOperationTargets({0, 1, 2, 3, 4, 5, 6, 7, 8}));
  EXPECT_TRUE(HasRepeatedOperationTargets({0, 1, 2, 3, 4, 5, 6, 7, 0}));
  std::vector<std::uint64_t> applied;
  const auto AppendGroup = [&](const auto& group) { applied.insert(applied.end(), group.begin(), group.end()); };
  EXPECT_FALSE(ApplySequentiallyIfOverlapping({0, 1}, 1, AppendGroup));
  EXPECT_TRUE(applied.empty());
  EXPECT_TRUE(ApplySequentiallyIfOverlapping({2, 0, 2}, 1, AppendGroup));
  EXPECT_EQ(applied, (std::vector<std::uint64_t>{2, 0, 2}));
  applied.clear();
  EXPECT_THROW(ApplySequentiallyIfOverlapping({0, 1, 2}, 2, AppendGroup), std::invalid_argument);
  EXPECT_THROW(ApplySequentiallyIfOverlapping({0, 1, 2, 2}, 2, AppendGroup), std::invalid_argument);
  EXPECT_TRUE(applied.empty());
}

////////////////////////////////////////////////////////////
/// @brief Every Clifford alias agrees across backends and readable/prepared ordered execution.
////////////////////////////////////////////////////////////
TEST(OperationBatchTest, CliffordBatchesMatchSequentialAcrossBackends) {
  const std::vector<std::string> singles = {"I",  "H",   "S",   "St",  "X",  "Y",   "Z",   "SqrtX", "SqrtXt", "V",
                                            "W",  "VX",  "VY",  "VZ",  "WX", "WY",  "WZ",  "HX",    "HY",     "HZ",
                                            "HV", "HVX", "HVY", "HVZ", "HW", "HWX", "HWY", "HWZ"};
  auto gates = singles;
  gates.insert(gates.end(), {"CX", "CNOT", "CZ", "CY", "XCY", "SWAP"});
  for (const auto& gate : gates) {
    const std::size_t width = ((std::find(singles.begin(), singles.end(), gate) == singles.end()) ? 2 : 1);
    const std::vector<std::vector<QubitCoordinates>> patterns =
        ((width == 1) ? std::vector<std::vector<QubitCoordinates>>{{{0}, {0}}, {{2}, {0}, {2}, {1}}, {{0}, {1}, {2}}}
                      : std::vector<std::vector<QubitCoordinates>>{
                            {{0}, {1}, {0}, {1}}, {{0}, {1}, {1}, {2}, {2}, {0}}, {{0}, {1}}});
    for (const auto& targets : patterns) {
      for (unsigned variant = 0; variant < 2; ++variant) {
        auto oracle = TestOperationBatchInitialState("StabilizerState", variant);
        TestOperationBatchApplySequential(oracle(), gate, targets, width);
        for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
          SCOPED_TRACE(backend + " " + gate + " variant=" + std::to_string(variant));
          auto batch = TestOperationBatchInitialState(backend, variant);
          auto prepared = batch;
          auto sequential = batch;
          batch().ApplyInstructionCycle({{gate, targets}});
          const CircuitLayout layout = {{{gate, targets}}};
          prepared().Evolve(*prepared().PrepareCircuit(layout));
          TestOperationBatchApplySequential(sequential(), gate, targets, width);
          TestOperationBatchExpectSameState(batch(), sequential());
          TestOperationBatchExpectSameState(prepared(), oracle());
          TestOperationBatchExpectSameState(batch(), oracle());
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Reset and measurement batches preserve state, occurrence records, and random number generator (RNG)
///        continuation.
////////////////////////////////////////////////////////////
TEST(OperationBatchTest, StochasticBatchesMatchSequentialInEveryMode) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const std::string gate : {"MX", "MY", "MZ", "RX", "RY", "RZ", "R_X", "R_Y", "R_Z"}) {
      for (unsigned mode = 0; mode < 3; ++mode) {
        for (const bool analysis : {false, true}) {
          if (analysis && backend != "StabilizerState") {
            continue;
          }
          SCOPED_TRACE(
              backend + " " + gate + " mode=" + std::to_string(mode) + " analysis=" + std::to_string(analysis));
          auto batch = TestOperationBatchInitialState(backend);
          batch.ReseedMeasurementRNG(9183);
          if (analysis) {
            static_cast<StabilizerState&>(batch()).EnableOutcomeAnalysis();
          }
          auto sequential = batch;
          SimulatorBase::ExecutionRecord batchRecord;
          SimulatorBase::ExecutionRecord sequentialRecord;
          if (mode == 1) {
            batch().BeginConditionedMeasurements({-1, 1, -1, 1, -1, 1});
            sequential().BeginConditionedMeasurements({-1, 1, -1, 1, -1, 1});
          }
          if (mode == 2) {
            batch().SetExecutionRecord(&batchRecord);
            sequential().SetExecutionRecord(&sequentialRecord);
          }
          const std::vector<QubitCoordinates> targets = {{2}, {0}, {2}, {1}, {0}};
          const CircuitLayout layout = {{{gate, targets}}};
          batch().Evolve(*batch().PrepareCircuit(layout));
          TestOperationBatchApplySequential(sequential(), gate, targets, 1);
          TestOperationBatchExpectSameState(batch(), sequential());
          if (mode == 1) {
            const auto a = batch().EndConditionedMeasurements();
            const auto b = sequential().EndConditionedMeasurements();
            ASSERT_EQ(a.size(), b.size());
            for (std::size_t i = 0; i < a.size(); ++i) {
              EXPECT_EQ(a[i].measurementEigenvalue, b[i].measurementEigenvalue);
              EXPECT_EQ(a[i].branchDecisionIndex, b[i].branchDecisionIndex);
              EXPECT_NEAR(a[i].plusProbability, b[i].plusProbability, ROUNDING_TOLERANCE);
            }
          }
          if (mode == 2) {
            ASSERT_EQ(batchRecord.measurements.size(), sequentialRecord.measurements.size());
            for (std::size_t i = 0; i < batchRecord.measurements.size(); ++i) {
              const auto& a = batchRecord.measurements[i];
              const auto& b = sequentialRecord.measurements[i];
              EXPECT_EQ(a.qubit, b.qubit);
              EXPECT_EQ(a.basis, b.basis);
              EXPECT_EQ(a.eigenvalue, b.eigenvalue);
              EXPECT_EQ(a.reset, b.reset);
              EXPECT_NEAR(a.probability, b.probability, ROUNDING_TOLERANCE);
            }
            batch().SetExecutionRecord(nullptr);
            sequential().SetExecutionRecord(nullptr);
          }
          // Repeated resets of qubit 0 must leave it in the requested signed eigenstate.
          const char axis =
              ((gate.find('X') != std::string::npos)       ? 'X'
                   : (gate.find('Y') != std::string::npos) ? 'Y'
                                                           : 'Z');
          if (gate[0] == 'R') {
            const double expected = ((gate.find('_') != std::string::npos) ? -1.0 : 1.0);
            EXPECT_NEAR(batch().PeekPauliExpectation({false, {{{0}, axis}}}), expected, ROUNDING_TOLERANCE);
          }
          if (analysis) {
            const auto& a = static_cast<StabilizerState&>(batch());
            const auto& b = static_cast<StabilizerState&>(sequential());
            EXPECT_EQ(a.GetOutcomeAnalysis()->variables, b.GetOutcomeAnalysis()->variables);
            for (const char basis : {'X', 'Y', 'Z'}) {
              EXPECT_DOUBLE_EQ(
                  a.ConditionalPauliExpectation({false, {{{1}, basis}}}),
                  b.ConditionalPauliExpectation({false, {{{1}, basis}}}));
            }
          }
          batch().H({0, 1, 2});
          sequential().H({0, 1, 2});
          EXPECT_EQ(batch().MZ({0, 1, 2}), sequential().MZ({0, 1, 2}));
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Pauli propagation across overlapping pairs agrees with ordered single-pair conjugations.
////////////////////////////////////////////////////////////
TEST(OperationBatchTest, PauliFramePairsMatchSequential) {
  for (const std::string gate : {"CX", "CY", "CZ", "XCY", "SWAP"}) {
    for (unsigned word = 0; word < 64; ++word) {
      SCOPED_TRACE(gate + " " + std::to_string(word));
      PauliFrame batch(3);
      for (std::uint16_t q = 0; q < 3; ++q) {
        batch.GetQubitID({q});
        if (word & (1u << (2 * q))) {
          batch.ToggleX({{q}});
        }
        if (word & (2u << (2 * q))) {
          batch.ToggleZ({{q}});
        }
      }
      auto sequential = batch;
      const std::vector<QubitCoordinates> targets = {{0}, {1}, {1}, {2}, {2}, {0}};
      batch.ApplyOperation(gate, targets);
      for (std::size_t i = 0; i < targets.size(); i += 2) {
        sequential.ApplyOperation(gate, {targets[i], targets[i + 1]});
      }
      EXPECT_EQ(static_cast<std::string>(batch), static_cast<std::string>(sequential));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct paired calls reject incomplete and self pairs before changing the state.
////////////////////////////////////////////////////////////
TEST(OperationBatchTest, InvalidPairsAreRejectedBeforeMutation) {
  using Gate = void (SimulatorBase::*)(const std::vector<std::uint64_t>&);
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const Gate gate :
         {&SimulatorBase::CNOT, &SimulatorBase::CZ, &SimulatorBase::CY, &SimulatorBase::XCY, &SimulatorBase::SWAP}) {
      auto state = TestOperationBatchInitialState(backend);
      auto before = state;
      EXPECT_THROW((state().*gate)({0, 1, 2}), std::invalid_argument);
      EXPECT_THROW((state().*gate)({0, 1, 2, 2}), std::invalid_argument);
      TestOperationBatchExpectSameState(state(), before());
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Repeated signed resets prepare the requested state, including Z reset from |1>.
////////////////////////////////////////////////////////////
TEST(OperationBatchTest, ResetTwicePreparesRequestedEigenstate) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (const std::string gate : {"RX", "RY", "RZ", "R_X", "R_Y", "R_Z"}) {
      Simulator state(backend, 1);
      state().RegisterQubits({{0}});
      state().X({0});
      state().ApplyInstructionCycle({{gate, {{0}, {0}}}});
      const char basis = gate.back();
      const double expected = ((gate.find('_') == std::string::npos) ? 1.0 : -1.0);
      EXPECT_NEAR(state().PeekPauliExpectation({false, {{{0}, basis}}}), expected, ROUNDING_TOLERANCE)
          << backend << gate;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Fault-template primitives use the same overlapping-batch semantics as ordinary gates.
////////////////////////////////////////////////////////////
TEST(OperationBatchTest, TemplateOccurrencesRetainOrder) {
  const CircuitLayout body = {{{"SqrtX", {{0}, {0}, {1}}}}, {{"XCY", {{0}, {1}, {1}, {0}}}}};
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    auto batch = TestOperationBatchInitialState(backend);
    auto sequential = batch;
    std::unordered_map<std::uint64_t, std::int8_t> measurements;
    batch().ApplyTemplatedOperation(body, 2, {0, 1, 1, 2}, measurements);
    for (const auto& pair : {std::vector<QubitCoordinates>{{0}, {1}}, {{1}, {2}}}) {
      TestOperationBatchApplySequential(sequential(), "SqrtX", {pair[0], pair[0], pair[1]}, 1);
      TestOperationBatchApplySequential(sequential(), "XCY", {pair[0], pair[1], pair[1], pair[0]}, 2);
    }
    TestOperationBatchExpectSameState(batch(), sequential());
  }
}
