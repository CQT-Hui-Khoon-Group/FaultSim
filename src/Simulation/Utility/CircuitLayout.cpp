////////////////////////////////////////////////////////////
/// @file CircuitLayout.cpp
/// @brief Circuit layout transformation and inspection helpers.
///
/// Transforms and inspects the shared cycle/operation/target representation.
/// Helpers shift coordinates, compose or invert layouts, and expand circuit
/// structure for simulation, localization and visualization.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Utility/CircuitLayout.hpp>
#include <Simulation/Utility/Operations.hpp>

#include <algorithm>
#include <span>
#include <stdexcept>
#include <unordered_set>

void ValidateDisjointTargets(const InstructionCycle& cycle, std::uint64_t cycleIndex) {
  std::map<QubitCoordinates, std::string> occupied;
  for (const auto& [operation, targets] : cycle) {
    if (TWO_QUBIT_OPERATIONS.contains(operation) && targets.size() % 2 != 0) {
      throw std::invalid_argument(
          "ValidateDisjointTargets: incomplete target pair for " + operation + " in cycle " +
          std::to_string(cycleIndex));
    }
    for (const auto& target : targets) {
      const auto [it, inserted] = occupied.emplace(target, operation);
      if (!inserted) {
        std::string coordinate = "(";
        for (const auto value : target) {
          coordinate += std::to_string(value) + ",";
        }
        coordinate.back() = ')';
        throw std::invalid_argument(
            "ValidateDisjointTargets: target " + coordinate + " overlaps " + it->second + " and " + operation +
            " in cycle " + std::to_string(cycleIndex));
      }
    }
  }
}

void ValidateDisjointTargets(const std::vector<std::vector<CircuitLayout>>& circuit) {
  std::uint64_t offset = 0;
  for (const auto& batch : circuit) {
    std::size_t depth = 0;
    for (const auto& layout : batch) {
      depth = std::max(depth, layout.size());
    }
    for (std::size_t i = 0; i < depth; ++i) {
      InstructionCycle combined;
      for (const auto& layout : batch) {
        if (i >= layout.size()) {
          continue;
        }
        for (const auto& [operation, targets] : layout[i]) {
          auto& output = combined[operation];
          output.insert(output.end(), targets.begin(), targets.end());
        }
      }
      ValidateDisjointTargets(combined, offset + i);
    }
    offset += depth;
  }
}

CircuitLayout ConstructInverseCircuit(const CircuitLayout& circuitLayout) {
  CircuitLayout inverseCircuitLayout;

  for (const auto& instructionCycle : circuitLayout) {
    InstructionCycle inverseInstructionCycle;
    for (const auto& [operation, qubits] : instructionCycle) {
      if (!INVERSE_CLIFFORD_OPERATIONS.contains(operation)) {
        throw std::invalid_argument("ConstructInverseCircuit: Invalid operation: " + operation);
      }
      auto inverseOperation = INVERSE_CLIFFORD_OPERATIONS.at(operation);
      inverseInstructionCycle[inverseOperation] = qubits;
    }
    inverseCircuitLayout.push_back(inverseInstructionCycle);
  }

  std::reverse(inverseCircuitLayout.begin(), inverseCircuitLayout.end());
  return inverseCircuitLayout;
}

CircuitLayout ExpandCliffordOperationToPrimitiveExecutionLayout(
    const std::string& operation,
    const std::vector<QubitCoordinates>& qubits) {
  const auto ExtractPairControls = [&qubits]() {
    if (qubits.size() % 2 != 0) {
      throw std::invalid_argument(
          "ExpandCliffordOperationToPrimitiveExecutionLayout: two-qubit operation requires pairs");
    }
    std::vector<QubitCoordinates> controls;
    controls.reserve(qubits.size() / 2);
    for (std::size_t index = 0; index < qubits.size(); index += 2) {
      controls.push_back(qubits[index]);
    }
    return controls;
  };
  const auto ExtractPairTargets = [&qubits]() {
    if (qubits.size() % 2 != 0) {
      throw std::invalid_argument(
          "ExpandCliffordOperationToPrimitiveExecutionLayout: two-qubit operation requires pairs");
    }
    std::vector<QubitCoordinates> targets;
    targets.reserve(qubits.size() / 2);
    for (std::size_t index = 0; index < qubits.size(); index += 2) {
      targets.push_back(qubits[index + 1]);
    }
    return targets;
  };
  const auto ReversePairs = [&qubits]() {
    if (qubits.size() % 2 != 0) {
      throw std::invalid_argument("ExpandCliffordOperationToPrimitiveExecutionLayout: SWAP requires pairs");
    }
    std::vector<QubitCoordinates> reversed;
    reversed.reserve(qubits.size());
    for (std::size_t index = 0; index < qubits.size(); index += 2) {
      reversed.push_back(qubits[index + 1]);
      reversed.push_back(qubits[index]);
    }
    return reversed;
  };

  CircuitLayout expandedLayout;

  const auto allQubitExpansionIt = CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.find(operation);
  if (allQubitExpansionIt != CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.end()) {
    for (const std::string& primitiveOperation : allQubitExpansionIt->second) {
      if (!qubits.empty()) {
        expandedLayout.push_back(InstructionCycle{{primitiveOperation, qubits}});
      }
    }
    return expandedLayout;
  }

  if (qubits.size() % 2 != 0) {
    throw std::invalid_argument(
        "ExpandCliffordOperationToPrimitiveExecutionLayout: two-qubit operation requires pairs");
  }

  if (operation == "CNOT" || operation == "CX") {
    if (!qubits.empty()) {
      expandedLayout.push_back(InstructionCycle{{"CNOT", qubits}});
    }
    return expandedLayout;
  }
  if (operation == "CZ") {
    const std::vector<QubitCoordinates> targets = ExtractPairTargets();
    if (!targets.empty()) {
      expandedLayout.push_back(InstructionCycle{{"H", targets}});
      expandedLayout.push_back(InstructionCycle{{"CNOT", qubits}});
      expandedLayout.push_back(InstructionCycle{{"H", targets}});
    }
    return expandedLayout;
  }
  if (operation == "CY") {
    const std::vector<QubitCoordinates> targets = ExtractPairTargets();
    if (!targets.empty()) {
      expandedLayout.push_back(InstructionCycle{{"St", targets}});
      expandedLayout.push_back(InstructionCycle{{"CNOT", qubits}});
      expandedLayout.push_back(InstructionCycle{{"S", targets}});
    }
    return expandedLayout;
  }
  if (operation == "XCY") {
    const std::vector<QubitCoordinates> controls = ExtractPairControls();
    const std::vector<QubitCoordinates> targets = ExtractPairTargets();
    if (!controls.empty()) {
      expandedLayout.push_back(InstructionCycle{{"H", controls}});
      expandedLayout.push_back(InstructionCycle{{"St", targets}});
      expandedLayout.push_back(InstructionCycle{{"CNOT", qubits}});
      expandedLayout.push_back(InstructionCycle{{"S", targets}});
      expandedLayout.push_back(InstructionCycle{{"H", controls}});
    }
    return expandedLayout;
  }
  if (operation == "SWAP") {
    const std::vector<QubitCoordinates> reversedPairs = ReversePairs();
    if (!reversedPairs.empty()) {
      expandedLayout.push_back(InstructionCycle{{"CNOT", qubits}});
      expandedLayout.push_back(InstructionCycle{{"CNOT", reversedPairs}});
      expandedLayout.push_back(InstructionCycle{{"CNOT", qubits}});
    }
    return expandedLayout;
  }

  throw std::invalid_argument(
      "ExpandCliffordOperationToPrimitiveExecutionLayout: unsupported Clifford operation: " + operation);
}

CircuitLayout ExpandCliffordCircuitToPrimitiveExecutionLayout(const CircuitLayout& circuitLayout) {
  CircuitLayout expandedLayout;
  for (const InstructionCycle& instructionCycle : circuitLayout) {
    for (const auto& [operation, qubits] : instructionCycle) {
      CircuitLayout expandedOperation = ExpandCliffordOperationToPrimitiveExecutionLayout(operation, qubits);
      expandedLayout.insert(expandedLayout.end(), expandedOperation.begin(), expandedOperation.end());
    }
  }
  return expandedLayout;
}

std::size_t CountLeadingRegisterWidePauliResets(
    const CircuitLayout& layout,
    const std::vector<QubitCoordinates>& orderedQubits) {
  ////////////////////////////////////////////////////////////
  /// @brief Positive- and negative-eigenstate Pauli reset labels accepted as leading preparation.
  ////////////////////////////////////////////////////////////
  static const std::vector<std::string> prep = {"RZ", "RX", "RY", "R_Z", "R_X", "R_Y"};
  std::size_t index = 0;
  while (index < layout.size()) {
    const InstructionCycle& cycle = layout[index];
    bool matched = false;
    if (cycle.size() == 1) {
      const auto& [operation, qubits] = *cycle.begin();
      if (qubits.size() == orderedQubits.size()) {
        bool targetsMatch = true;
        for (std::size_t i = 0; i < orderedQubits.size(); ++i) {
          if (qubits[i] != orderedQubits[i]) {
            targetsMatch = false;
            break;
          }
        }
        if (targetsMatch) {
          for (const auto& op : prep) {
            if (operation == op) {
              matched = true;
              break;
            }
          }
        }
      }
    }
    if (!matched) {
      break;
    }
    ++index;
  }
  return index;
}

CircuitLayout ConstructInterleavedCircuit(const std::vector<CircuitLayout>& circuits) {
  std::size_t maxDepth = 0;
  for (const auto& circuit : circuits) {
    maxDepth = std::max(maxDepth, circuit.size());
  }

  CircuitLayout interleavedCircuit;
  interleavedCircuit.resize(maxDepth);

  for (const auto& circuit : circuits) {
    for (std::size_t cycle = 0; cycle < maxDepth; cycle++) {
      if (circuit.size() <= cycle) {
        continue;
      }
      const auto& instructionCycle = circuit[cycle];
      for (const auto& [operation, qubits] : instructionCycle) {
        auto& operationQubits = interleavedCircuit[cycle][operation];
        operationQubits.insert(operationQubits.end(), qubits.begin(), qubits.end());
      }
    }
  }

  return interleavedCircuit;
}

std::set<QubitCoordinates> GetQubitCoordinates(const CircuitLayout& circuitLayout) {
  std::set<QubitCoordinates> uniqueQubitCoordinates;
  for (const auto& instructionCycle : circuitLayout) {
    for (const auto& [operation, qubits] : instructionCycle) {
      for (const auto& qubit : qubits) {
        uniqueQubitCoordinates.insert(qubit);
      }
    }
  }
  return uniqueQubitCoordinates;
}

std::size_t CountCircuitGates(const CircuitLayout& circuitLayout, bool includeIdleQubits) {
  const std::set<QubitCoordinates> circuitQubits =
      (includeIdleQubits ? GetQubitCoordinates(circuitLayout) : std::set<QubitCoordinates>{});
  std::size_t gateCount = 0;

  for (const auto& instructionCycle : circuitLayout) {
    std::set<QubitCoordinates> activeQubits;
    for (const auto& [operation, qubits] : instructionCycle) {
      if (operation.empty() || operation == "I") {
        continue;
      }
      if (TWO_QUBIT_OPERATIONS.contains(operation)) {
        if (qubits.size() % 2 != 0) {
          throw std::invalid_argument("CountCircuitGates: two-qubit operation has an odd target count");
        }
        gateCount += qubits.size() / 2;
      } else {
        gateCount += qubits.size();
      }
      if (includeIdleQubits) {
        activeQubits.insert(qubits.begin(), qubits.end());
      }
    }
    if (includeIdleQubits) {
      gateCount += circuitQubits.size() - activeQubits.size();
    }
  }

  return gateCount;
}

std::vector<CircuitLayout> SplitCircuitIntoSubcircuits(
    const CircuitLayout& circuitLayout,
    std::size_t numSubcircuits,
    bool splitByDepth) {
  if (numSubcircuits == 0) {
    throw std::invalid_argument("Number of subcircuits must be positive");
  }

  if (circuitLayout.empty()) {
    return std::vector<CircuitLayout>(numSubcircuits);
  }

  std::vector<CircuitLayout> subcircuits(numSubcircuits);

  if (!splitByDepth) {
    const std::size_t gateCount = CountCircuitGates(circuitLayout);
    const std::size_t baseChunkGateCount = gateCount / numSubcircuits;
    const std::size_t numLargerChunks = gateCount % numSubcircuits;
    std::vector<std::size_t> targetGateCounts(numSubcircuits, baseChunkGateCount);
    for (std::size_t subcircuitIndex = 0; subcircuitIndex < numLargerChunks; ++subcircuitIndex) {
      ++targetGateCounts[subcircuitIndex];
    }

    std::vector<std::size_t> assignedGateCounts(numSubcircuits, 0);
    std::size_t currentSubcircuit = 0;

    for (const auto& instructionCycle : circuitLayout) {
      std::vector<bool> cycleFragmentCreated(numSubcircuits, false);

      const auto AppendGate = [&](const std::string& operation, std::span<const QubitCoordinates> targetQubits) {
        while (currentSubcircuit < numSubcircuits &&
               assignedGateCounts[currentSubcircuit] == targetGateCounts[currentSubcircuit]) {
          ++currentSubcircuit;
        }
        if (currentSubcircuit == numSubcircuits) {
          throw std::logic_error("SplitCircuitIntoSubcircuits: gate count exceeds calculated chunk targets");
        }
        if (!cycleFragmentCreated[currentSubcircuit]) {
          subcircuits[currentSubcircuit].emplace_back();
          cycleFragmentCreated[currentSubcircuit] = true;
        }
        auto& outputTargets = subcircuits[currentSubcircuit].back()[operation];
        outputTargets.insert(outputTargets.end(), targetQubits.begin(), targetQubits.end());
        ++assignedGateCounts[currentSubcircuit];
      };

      for (const auto& [operation, qubits] : instructionCycle) {
        if (operation.empty() || operation == "I") {
          continue;
        }
        const std::size_t operationArity = (TWO_QUBIT_OPERATIONS.contains(operation) ? 2 : 1);
        for (std::size_t targetIndex = 0; targetIndex < qubits.size(); targetIndex += operationArity) {
          AppendGate(operation, std::span<const QubitCoordinates>(&qubits[targetIndex], operationArity));
        }
      }
    }
  } else {
    // Split by instruction-cycle depth
    const std::size_t subcircuitSize = circuitLayout.size() / numSubcircuits;
    const std::size_t remainder = circuitLayout.size() % numSubcircuits;
    std::size_t circuitIndex = 0;

    for (std::size_t t = 0; t < numSubcircuits; t++) {
      const std::size_t currentSubcircuitSize = subcircuitSize + ((t < remainder) ? 1 : 0);
      for (std::size_t i = 0; i < currentSubcircuitSize; i++) {
        subcircuits[t].push_back(circuitLayout[circuitIndex++]);
      }
    }
  }

  return subcircuits;
}

CircuitLayout AppendQubitCoordinate(const CircuitLayout& circuitLayout, std::uint16_t value) {
  CircuitLayout newCircuitLayout = circuitLayout;
  for (auto& instructionCycle : newCircuitLayout) {
    for (auto& [operation, qubits] : instructionCycle) {
      for (auto& qubit : qubits) {
        qubit.push_back(value);
      }
    }
  }
  return newCircuitLayout;
}
