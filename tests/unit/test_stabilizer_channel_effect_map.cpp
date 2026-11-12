////////////////////////////////////////////////////////////
/// @file test_stabilizer_channel_effect_map.cpp
/// @brief Exhaustive state-conditioned mapping of stabilizer-channel effects.
///
/// Holds one disabled diagnostic test that classifies how every one- and two-qubit stabilizer channel acts on the
/// [[4,2,2]] code's logical Pauli eigenstates and writes the table to the test results folder. Its checks cover the
/// fault-free preparation, the channel and placement counts, and the agreement of repeated reset-channel batches.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Simulator/Simulator.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <random>
#include <set>
#include <string>
#include <test_paths.hpp>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Classifies all one- and two-qubit stabilizer channels by logical input state.
///
/// The diagnostic ideally prepares each replicated [[4,2,2]] logical Pauli
/// eigenstate, inserts one channel at every data-qubit placement, and then performs
/// ideal X- and Z-check extraction. Results retain the six logical input states but
/// union over physical data locations. Reset channels use two deterministic sampling
/// batches whose aggregate classifications must agree. Running this test writes
/// Testing/Results/stabilizer_channel_effect_map.tsv.
////////////////////////////////////////////////////////////
TEST(StabilizerChannelEffectMap, DISABLED_ExhaustiveStateConditionedFourTwoTwoProbe) {
  const std::array<QubitCoordinates, 4> data = {
      QubitCoordinates{0, 0}, QubitCoordinates{1, 0}, QubitCoordinates{2, 0}, QubitCoordinates{3, 0}};
  const QubitCoordinates xAncilla{4, 0};
  const QubitCoordinates zAncilla{5, 0};

  const PauliOperator xCheck{false, {{data[0], 'X'}, {data[1], 'X'}, {data[2], 'X'}, {data[3], 'X'}}};
  const PauliOperator zCheck{false, {{data[0], 'Z'}, {data[1], 'Z'}, {data[2], 'Z'}, {data[3], 'Z'}}};
  const std::map<char, std::array<PauliOperator, 2>> internalLogicalOperators = {
      {'X',
       {PauliOperator{false, {{data[0], 'X'}, {data[1], 'X'}}},
        PauliOperator{false, {{data[0], 'X'}, {data[2], 'X'}}}}},
      {'Y',
       {PauliOperator{false, {{data[0], 'X'}, {data[1], 'Y'}, {data[3], 'Z'}}},
        PauliOperator{false, {{data[0], 'X'}, {data[2], 'Y'}, {data[3], 'Z'}}}}},
      {'Z',
       {PauliOperator{false, {{data[1], 'Z'}, {data[3], 'Z'}}},
        PauliOperator{false, {{data[2], 'Z'}, {data[3], 'Z'}}}}}};

  const std::array<std::pair<std::string, std::pair<char, bool>>, 6> logicalStates = {
      {{"+X", {'X', true}},
       {"-X", {'X', false}},
       {"+Y", {'Y', true}},
       {"-Y", {'Y', false}},
       {"+Z", {'Z', true}},
       {"-Z", {'Z', false}}}};

  const auto BuildPreparation = [&](const char axis, const bool plusEigen) {
    CircuitLayout preparation;
    if (axis == 'Y') {
      preparation.push_back({{"H", {data[0]}}});
      preparation.push_back({{"S", {data[0]}}});
      preparation.push_back({{"H", {data[1]}}});
      preparation.push_back({{"S", {data[1]}}});
      preparation.push_back({{"H", {data[2]}}});
      preparation.push_back({{"CNOT", {data[0], data[3]}}});
      preparation.push_back({{"CNOT", {data[2], data[0]}}});
      preparation.push_back({{"CNOT", {data[0], data[1]}}});
      preparation.push_back({{"CNOT", {data[1], data[3]}}});
      if (!plusEigen) {
        preparation.push_back({{"Z", {data[1], data[2]}}});
      }
      return preparation;
    }

    preparation.push_back({{"H", {data[0]}}});
    preparation.push_back({{"CNOT", {data[0], data[1]}}});
    preparation.push_back({{"CNOT", {data[0], data[2]}}});
    preparation.push_back({{"CNOT", {data[0], data[3]}}});
    if (axis == 'X') {
      preparation.push_back({{"H", {data[0], data[1], data[2], data[3]}}});
    }
    if (!plusEigen) {
      preparation.push_back({{(axis == 'Z') ? "X" : "Z", {data[1], data[2]}}});
    }
    return preparation;
  };

  CircuitLayout syndrome;
  syndrome.push_back({{"RZ", {xAncilla, zAncilla}}});
  syndrome.push_back({{"H", {xAncilla}}});
  for (const QubitCoordinates& dataQubit : data) {
    syndrome.push_back({{"CNOT", {xAncilla, dataQubit}}});
    syndrome.push_back({{"CNOT", {dataQubit, zAncilla}}});
  }
  syndrome.push_back({{"H", {xAncilla}}});
  syndrome.push_back({{"MZ", {xAncilla, zAncilla}}});

  const auto MapFaultLayout = [](const CircuitLayout& relativeLayout, const std::vector<QubitCoordinates>& targets) {
    CircuitLayout mappedLayout = relativeLayout;
    for (InstructionCycle& cycle : mappedLayout) {
      for (auto& [operation, qubits] : cycle) {
        (void)(operation);
        for (QubitCoordinates& qubit : qubits) {
          if (qubit.size() != 1 || qubit[0] >= targets.size()) {
            throw std::runtime_error("ExhaustiveStateConditionedFourTwoTwoProbe: invalid relative channel coordinate");
          }
          qubit = targets[qubit[0]];
        }
      }
    }
    return mappedLayout;
  };

  const auto JoinAxes = [](const std::set<char>& axes) {
    if (axes.empty()) {
      return std::string("-");
    }
    std::string result;
    for (const char axis : axes) {
      if (!result.empty()) {
        result += ',';
      }
      result += axis;
    }
    return result;
  };

  const auto CombineEffects = [](std::pair<std::set<char>, std::set<char>>& destination,
                                 const std::pair<std::set<char>, std::set<char>>& source) {
    destination.first.insert(source.first.begin(), source.first.end());
    destination.second.insert(source.second.begin(), source.second.end());
  };

  const auto EvaluatePlacement = [&](const CircuitLayout& preparation,
                                     const CircuitLayout& relativeFaultLayout,
                                     const std::vector<QubitCoordinates>& targets,
                                     const char logicalAxis,
                                     const bool plusEigen,
                                     const std::uint32_t seed) {
    Simulator state("StabilizerState", 6, std::mt19937(seed));
    state().Evolve({preparation});
    state().Evolve({MapFaultLayout(relativeFaultLayout, targets)});
    for (std::size_t cycleIndex = 0; cycleIndex + 1 < syndrome.size(); ++cycleIndex) {
      state().Evolve({CircuitLayout{syndrome[cycleIndex]}});
    }

    std::pair<std::set<char>, std::set<char>> effects;
    if (state().PeekPauliExpectation(PauliOperator{false, {{xAncilla, 'Z'}}}) < 1.0 - 1e-12) {
      effects.first.insert('X');
    }
    if (state().PeekPauliExpectation(PauliOperator{false, {{zAncilla, 'Z'}}}) < 1.0 - 1e-12) {
      effects.first.insert('Z');
    }

    const double expectedLogicalSign = (plusEigen ? 1.0 : -1.0);
    for (const PauliOperator& logical : internalLogicalOperators.at(logicalAxis)) {
      if (expectedLogicalSign * state().PeekPauliExpectation(logical) < 1.0 - 1e-12) {
        effects.second.insert(logicalAxis);
      }
    }
    return effects;
  };

  for (const auto& [stateLabel, stateDescription] : logicalStates) {
    (void)(stateLabel);
    const auto [axis, plusEigen] = stateDescription;
    Simulator clean("StabilizerState", 6, std::mt19937(1234));
    clean().Evolve({BuildPreparation(axis, plusEigen)});
    for (std::size_t cycleIndex = 0; cycleIndex + 1 < syndrome.size(); ++cycleIndex) {
      clean().Evolve({CircuitLayout{syndrome[cycleIndex]}});
    }
    EXPECT_DOUBLE_EQ(clean().PeekPauliExpectation(xCheck), 1.0);
    EXPECT_DOUBLE_EQ(clean().PeekPauliExpectation(zCheck), 1.0);
    EXPECT_DOUBLE_EQ(clean().PeekPauliExpectation(PauliOperator{false, {{xAncilla, 'Z'}}}), 1.0);
    EXPECT_DOUBLE_EQ(clean().PeekPauliExpectation(PauliOperator{false, {{zAncilla, 'Z'}}}), 1.0);
    const double expectedSign = (plusEigen ? 1.0 : -1.0);
    for (const PauliOperator& logical : internalLogicalOperators.at(axis)) {
      EXPECT_DOUBLE_EQ(clean().PeekPauliExpectation(logical), expectedSign);
    }
  }

  std::map<std::pair<std::string, std::string>, std::pair<std::set<char>, std::set<char>>> channelStateEffects;
  const std::array<std::size_t, 2> arities = {1, 2};
  for (const std::size_t arity : arities) {
    const auto& channelLayouts = GetStabilizerChannelCircuitLayouts(arity);
    ASSERT_EQ(channelLayouts.size(), (arity == 1) ? 30U : 11550U);
    std::vector<std::string> labels;
    labels.reserve(channelLayouts.size());
    for (const auto& [label, layout] : channelLayouts) {
      (void)(layout);
      labels.push_back(label);
    }
    std::sort(labels.begin(), labels.end());

    std::vector<std::vector<QubitCoordinates>> dataPlacements;
    if (arity == 1) {
      for (const QubitCoordinates& dataQubit : data) {
        dataPlacements.push_back({dataQubit});
      }
    } else {
      for (std::size_t first = 0; first < data.size(); ++first) {
        for (std::size_t second = 0; second < data.size(); ++second) {
          if (first != second) {
            dataPlacements.push_back({data[first], data[second]});
          }
        }
      }
    }
    ASSERT_EQ(dataPlacements.size(), (arity == 1) ? 4U : 12U);

    for (std::size_t labelIndex = 0; labelIndex < labels.size(); ++labelIndex) {
      const std::string& label = labels[labelIndex];
      const CircuitLayout& faultLayout = channelLayouts.at(label);
      const bool resetChannel = (!label.empty() && label[0] == 'R');
      const std::size_t samplesPerBatch = (resetChannel ? 64U : 1U);

      for (std::size_t stateIndex = 0; stateIndex < logicalStates.size(); ++stateIndex) {
        const auto& [stateLabel, stateDescription] = logicalStates[stateIndex];
        const auto [logicalAxis, plusEigen] = stateDescription;
        const CircuitLayout preparation = BuildPreparation(logicalAxis, plusEigen);
        std::pair<std::set<char>, std::set<char>> firstBatch;
        std::pair<std::set<char>, std::set<char>> secondBatch;

        for (std::size_t placementIndex = 0; placementIndex < dataPlacements.size(); ++placementIndex) {
          for (std::size_t batchIndex = 0; batchIndex < 2; ++batchIndex) {
            const std::size_t sampleCount = (resetChannel ? samplesPerBatch : ((batchIndex == 0) ? 1U : 0U));
            for (std::size_t sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
              std::uint64_t seed = FNV1A_64_OFFSET_BASIS;
              const std::array<std::uint64_t, 6> seedParts = {
                  arity, labelIndex, stateIndex, placementIndex, batchIndex, sampleIndex};
              for (const std::uint64_t part : seedParts) {
                seed = HashFnv1a64(std::to_string(part) + ",", seed);
              }
              const auto effects = EvaluatePlacement(
                  preparation,
                  faultLayout,
                  dataPlacements[placementIndex],
                  logicalAxis,
                  plusEigen,
                  static_cast<std::uint32_t>(seed));
              if (batchIndex == 0) {
                CombineEffects(firstBatch, effects);
              } else {
                CombineEffects(secondBatch, effects);
              }
            }
          }
        }

        if (resetChannel) {
          EXPECT_EQ(firstBatch, secondBatch) << "Reset-channel classification did not converge for " << arity
                                             << "Q:" << label << " initialized in " << stateLabel;
        }
        CombineEffects(firstBatch, secondBatch);
        channelStateEffects[{std::to_string(arity) + "Q:" + label, stateLabel}] = std::move(firstBatch);
      }
    }
  }

  ASSERT_EQ(channelStateEffects.size(), 11580U * logicalStates.size());
  for (const auto& [stateLabel, stateDescription] : logicalStates) {
    (void)(stateDescription);
    EXPECT_TRUE(channelStateEffects.at({"1Q:I", stateLabel}).first.empty());
    EXPECT_TRUE(channelStateEffects.at({"1Q:I", stateLabel}).second.empty());
    EXPECT_TRUE(channelStateEffects.at({"2Q:I", stateLabel}).first.empty());
    EXPECT_TRUE(channelStateEffects.at({"2Q:I", stateLabel}).second.empty());
  }

  const std::set<char> xCheckOnly = {'X'};
  const std::set<char> xLogicalOnly = {'X'};
  for (const std::string& stateLabel : {std::string("+Z"), std::string("-Z")}) {
    EXPECT_EQ(channelStateEffects.at({"1Q:Z", stateLabel}).first, xCheckOnly);
    EXPECT_TRUE(channelStateEffects.at({"1Q:Z", stateLabel}).second.empty());
    EXPECT_EQ(channelStateEffects.at({"1Q:HW", stateLabel}).first, xCheckOnly);
    EXPECT_TRUE(channelStateEffects.at({"1Q:HW", stateLabel}).second.empty());
  }
  for (const std::string& stateLabel : {std::string("+X"), std::string("-X")}) {
    EXPECT_EQ(channelStateEffects.at({"1Q:Z", stateLabel}).first, xCheckOnly);
    EXPECT_EQ(channelStateEffects.at({"1Q:Z", stateLabel}).second, xLogicalOnly);
  }

  const std::filesystem::path outputPath = GetTestResultsPath() / "stabilizer_channel_effect_map.tsv";
  std::filesystem::create_directories(outputPath.parent_path());
  std::ofstream output(outputPath, std::ios::trunc);
  ASSERT_TRUE(output.is_open()) << "Unable to open " << outputPath;
  output << "channel_key\tinitial_logical_state\tstabilizer_check_axes\tlogical_operator_axes\teffect_class\n";
  for (const auto& [key, effects] : channelStateEffects) {
    std::string effectClass = "check_and_logical";
    if (effects.first.empty() && effects.second.empty()) {
      effectClass = "none";
    } else if (effects.first.empty()) {
      effectClass = "logical_only";
    } else if (effects.second.empty()) {
      effectClass = "check_only";
    }
    output << key.first << '\t' << key.second << '\t' << JoinAxes(effects.first) << '\t' << JoinAxes(effects.second)
           << '\t' << effectClass << '\n';
  }
  output.close();
  ASSERT_TRUE(output.good());
}
