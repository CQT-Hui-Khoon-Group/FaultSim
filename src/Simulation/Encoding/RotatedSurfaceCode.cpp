////////////////////////////////////////////////////////////
/// @file RotatedSurfaceCode.cpp
/// @brief Implementation of the rotated surface-code workflow.
///
/// Constructs rotated patches, idle-memory extraction and nearest-neighbor
/// Clifford surgery. Signed Pauli flows supply detector and readout parities for
/// execution and fault calibration. Visualization derives boundary surfaces from
/// finalized stages without changing their physical operations or timing.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "RotatedSurfaceCode.hpp"

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <stim/util_top/circuit_flow_generators.h>
#include <stim/util_top/circuit_vs_tableau.h>
#include <string>
#include <unordered_map>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Smallest supported code distance.
////////////////////////////////////////////////////////////
static constexpr std::size_t ROTATED_MINIMUM_DISTANCE = 3;

////////////////////////////////////////////////////////////
/// @brief Code distance used when the encoding arguments are empty or `default`.
////////////////////////////////////////////////////////////
static constexpr std::size_t ROTATED_DEFAULT_DISTANCE = 3;

////////////////////////////////////////////////////////////
/// @brief Physical layers in one surgery syndrome round: ancilla reset, four coupling layers and ancilla measurement.
////////////////////////////////////////////////////////////
static constexpr std::size_t ROTATED_SURGERY_ROUND_LAYERS = 6;

////////////////////////////////////////////////////////////
/// @brief Physical cycles in one idle-memory syndrome round: reset, basis change, four controlled-NOT (CNOT) layers,
///        basis change and measurement.
////////////////////////////////////////////////////////////
static constexpr std::size_t ROTATED_MEMORY_ROUND_CYCLES = 8;

////////////////////////////////////////////////////////////
/// @brief Seed of the small ideal logical simulation that fixes deterministic output signs for surgery readout.
////////////////////////////////////////////////////////////
static constexpr std::uint32_t ROTATED_IDEAL_SIGN_SEED = 911;

////////////////////////////////////////////////////////////
/// @brief Largest distance from one of the total branch probability of one fault event in a memory probe.
////////////////////////////////////////////////////////////
static constexpr double ROTATED_PROBE_PROBABILITY_SUM_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Largest difference between the primary, X and Z probe probabilities of one detector pattern.
////////////////////////////////////////////////////////////
static constexpr double ROTATED_PROBE_PROBABILITY_MATCH_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief 32-bit Fowler-Noll-Vo (FNV) prime that mixes coordinates and labels into the initialization seed.
////////////////////////////////////////////////////////////
static constexpr std::uint32_t ROTATED_SEED_FNV1A_32_PRIME = 16777619U;

////////////////////////////////////////////////////////////
/// @brief 64-bit golden-ratio constant that mixes values into the second fingerprint lane and its hash.
////////////////////////////////////////////////////////////
static constexpr std::uint64_t ROTATED_FINGERPRINT_GOLDEN_RATIO = 0x9e3779b97f4a7c15ULL;

////////////////////////////////////////////////////////////
/// @brief Multiplier of the second fingerprint lane after each mix: the second 64-bit prime of the xxHash hash
///        function.
////////////////////////////////////////////////////////////
static constexpr std::uint64_t ROTATED_FINGERPRINT_SECOND_LANE_MULTIPLIER = 14029467366897019727ULL;

////////////////////////////////////////////////////////////
/// @brief Starting value of the initialization seed, before the distance, coordinates and labels are mixed in.
////////////////////////////////////////////////////////////
static constexpr std::uint32_t ROTATED_INITIALIZATION_SEED_BASE = 0x5eed5eedU;

////////////////////////////////////////////////////////////
/// @brief Multiplier that spreads the code distance over the initialization seed: the upper 16 bits of the 32-bit
///        golden-ratio constant.
////////////////////////////////////////////////////////////
static constexpr std::uint32_t ROTATED_INITIALIZATION_DISTANCE_MULTIPLIER = 0x9e37U;

RotatedSurfaceCode::RotatedSurfaceCode(const std::string& encodingArgs)
    : ErrorCorrectionCodeBase("RotatedSurfaceCode(" + NormalizeArgumentFormat(encodingArgs) + ")") {
  distance = ExtractRotatedDistanceValue(encodingArgs);
  constexpr std::size_t maxCoordinate = std::numeric_limits<std::uint16_t>::max();
  if (distance - 1U > maxCoordinate / 2U) {
    throw std::overflow_error("RotatedSurfaceCode: distance exceeds QubitCoordinates uint16 range");
  }
  codeDistances = {{'X', static_cast<std::uint16_t>(distance)}, {'Z', static_cast<std::uint16_t>(distance)}};
  supportedDecoderIdentifiers = {"MWPM"};
  distancePreservingDecoderIdentifiers = {"MWPM"};
}

std::string RotatedSurfaceCode::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const std::size_t normalizedDistance = ExtractRotatedDistanceValue(encodingArgs);
  if (normalizedDistance < ROTATED_MINIMUM_DISTANCE) {
    throw std::invalid_argument("RotatedSurfaceCode::NormalizeArgumentFormat: distance must be at least 3");
  }
  if (normalizedDistance % 2 == 0) {
    throw std::invalid_argument("RotatedSurfaceCode::NormalizeArgumentFormat: distance must be odd");
  }
  return std::to_string(normalizedDistance);
}

std::unique_ptr<EncodingBase> RotatedSurfaceCode::Clone() const {
  return std::make_unique<RotatedSurfaceCode>(*this);
}

std::size_t RotatedSurfaceCode::GetDistance() const {
  return distance;
}

bool RotatedSurfaceCode::UsesReadoutParityFaultModel() const {
  return !surgeryStages.empty();
}

void RotatedSurfaceCode::Setup(Noise& noise) {
  surgeryStages.clear();
  surgeryInputPatches.clear();
  surgeryDetectorModel = {};
  surgeryMeasurementAnchor.reset();
  surgeryByproducts.clear();
  surgeryReadoutParities.clear();
  surgeryFidelityImages.clear();
  CircuitLayout body = logicalCircuit;
  if (noisyInitalization && !body.empty()) {
    body.erase(body.begin());
  }
  if (noisyObservables && !body.empty()) {
    body.pop_back();
  }
  const bool idle = std::all_of(body.begin(), body.end(), [](const auto& layer) {
    return std::all_of(layer.begin(), layer.end(), [](const auto& operation) { return operation.first == "I"; });
  });
  const auto HasYBoundary = [](const InstructionCycle& layer) {
    return layer.contains("RY") || layer.contains("R_Y") || layer.contains("MY");
  };
  // Preserve ideal idle-memory circuits, but noisy Y boundaries require the
  // same physical preparation/readout surgery as a nontrivial logical body.
  const bool noisyYBoundary =
      (!logicalCircuit.empty() &&
       ((noisyInitalization && HasYBoundary(logicalCircuit.front())) ||
        (noisyObservables && HasYBoundary(logicalCircuit.back()))));
  if (idle && !noisyYBoundary) {
    return;
  }

  const int d = CheckedIntegerCast<int>(distance, "surface surgery distance");
  const int step = 2 * d + 2;
  for (std::size_t cell = 0; cell < logicalQubits.size(); ++cell) {
    const auto offset = CheckedIntegerCast<int>((cell + 1) * step, "surface surgery cell offset");
    surgeryInputPatches.push_back(BuildSurgeryBoundaryPatch(
        {offset + 1, offset + 2 * d - 1, offset + 1, offset + 2 * d - 1}, {'X', 'X', 'Z', 'Z'}, 2));
  }
  surgeryStages = BuildCliffordSurgery(distance, body, logicalQubits);
  for (auto& stage : surgeryStages) {
    stage.logicalCycle += (noisyInitalization ? 1 : 0);
  }
  BuildPatches();
  CircuitLayout physical;
  for (const auto& stage : surgeryStages) {
    physical.insert(physical.end(), stage.circuit.begin(), stage.circuit.end());
  }

  constexpr auto width = stim::MAX_BITWORD_WIDTH;
  auto BuildTableau = [&](const CircuitLayout& layout) {
    std::ostringstream text;
    text << "I " << logicalQubits.size() - 1 << '\n';
    for (const auto& layer : layout) {
      for (const auto& [operation, targets] : layer) {
        const auto found = CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.find(operation);
        const auto primitives =
            ((found == CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.end()) ? std::vector<std::string>{operation}
                                                                                 : found->second);
        for (const auto& primitive : primitives) {
          text << ((primitive == "St") ? "S_DAG" : (primitive == "CNOT") ? "CX" : primitive);
          for (const auto& q : targets) {
            text << ' ' << logicalQubitID.at(q);
          }
          text << '\n';
        }
      }
    }
    return stim::circuit_to_tableau<width>(stim::Circuit(text.str()), false, false, false);
  };
  const auto ideal = BuildTableau(body);
  const auto inverse = ideal.inverse();
  auto Encode = [&](const auto& pauli) {
    PauliOperator result{bool(pauli.sign), {}};
    for (std::size_t block = 0; block < logicalQubits.size(); ++block) {
      const char axis = (pauli.xs[block] ? (pauli.zs[block] ? 'Y' : 'X') : (pauli.zs[block] ? 'Z' : 'I'));
      if (axis != 'I') {
        result = MultiplyPauliOperators(result, BuildLogicalPauliOperator(block, axis));
      }
    }
    return result;
  };
  // All logical observables query the same physical schedule. Do not call
  // GetSurgeryMeasurementParity per Pauli: each call repeats the full Clifford elimination.
  const auto physicalFlows = GetSurgeryFlowBasis(physical, {});
  std::map<PauliOperator, PauliOperator> requestedFlows;
  for (const auto& q : logicalQubits) {
    const auto block = logicalQubitID.at(q);
    for (const char axis : {'X', 'Y', 'Z'}) {
      stim::PauliString<width> generator(logicalQubits.size());
      generator.xs[block] = (axis != 'Z');
      generator.zs[block] = (axis != 'X');
      const auto output = Encode(generator);
      requestedFlows.emplace(output, Encode(inverse(generator)));
      const auto fidelityOutput = Encode(ideal(generator));
      surgeryFidelityImages.emplace(std::pair{q, axis}, fidelityOutput);
      requestedFlows.emplace(fidelityOutput, Encode(inverse(ideal(generator))));
    }
  }

  std::vector<std::pair<PauliOperator, PauliOperator>> logicalQueries;
  for (const auto& [output, input] : requestedFlows) {
    logicalQueries.emplace_back(input, output);
  }
  const auto logicalParities = GetSurgeryParitiesFromBasis(physicalFlows, logicalQueries);
  for (std::size_t i = 0; i < logicalQueries.size(); ++i) {
    if (!logicalParities[i]) {
      throw std::invalid_argument("Surface surgery: requested logical Pauli flow does not exist");
    }
    surgeryByproducts.emplace(logicalQueries[i].second, *logicalParities[i]);
  }

  std::vector<RotatedSurgeryStage> prefix;
  std::map<std::size_t, bool> preparedY;
  if (noisyInitalization) {
    std::vector<std::vector<RotatedSurgeryStage>> preparations;
    for (std::size_t cell = 0; cell < surgeryInputPatches.size(); ++cell) {
      std::string reset = "RZ";
      {
        const auto& q = logicalQubits[cell];
        for (const auto& [operation, targets] : logicalCircuit.front()) {
          if (std::find(targets.begin(), targets.end(), q) != targets.end()) {
            reset = operation;
          }
        }
      }
      if (reset.empty() || reset[0] != 'R') {
        throw std::invalid_argument("Surface surgery requires a reset initialization layer");
      }
      if (reset.back() == 'Y') {
        auto stages = BuildYPreparationSurgery(distance);
        const auto shift = CheckedIntegerCast<std::uint16_t>((cell + 1) * step, "Y preparation offset");
        for (auto& stage : stages) {
          const auto Move = [shift](auto& q) {
            std::swap(q[0], q[1]);
            q[0] += shift;
            q[1] += shift;
          };
          for (auto& layer : stage.circuit) {
            for (auto& [gate, sites] : layer) {
              for (auto& q : sites) {
                Move(q);
              }
            }
          }
          for (auto& q : stage.data) {
            Move(q);
          }
          for (auto& check : stage.checks) {
            Move(check.ancilla);
            for (auto& q : check.support) {
              Move(q);
            }
          }
          for (auto& face : stage.transitions) {
            for (auto& p : face.vertices) {
              std::swap(p[0], p[1]);
              p[0] += shift;
              p[1] += shift;
            }
          }
        }
        preparedY.emplace(cell, reset == "R_Y");
        preparations.push_back(std::move(stages));
        continue;
      }
      const char axis = reset.back();
      if (axis != 'X' && axis != 'Z') {
        throw std::invalid_argument("Surface surgery initialization axis must be X, Y or Z");
      }
      const auto& patch = surgeryInputPatches[cell];
      CircuitLayout preparation(2);
      auto& targets = preparation[0][(axis == 'X') ? "RX" : "RZ"];
      targets.insert(targets.end(), patch.data.begin(), patch.data.end());
      if (reset.size() == 3) {
        auto& flips = preparation[1][(axis == 'X') ? "Z" : "X"];
        flips.insert(flips.end(), patch.data.begin(), patch.data.end());
      }
      std::vector<RotatedSurgeryStage> stages(GetRotatedRoundCount(noise, distance), patch);
      for (auto& stage : stages) {
        stage.label = "Prepare: hold code space";
      }
      stages.front().circuit.insert(stages.front().circuit.begin(), preparation.begin(), preparation.end());
      preparations.push_back(std::move(stages));
    }
    // Independent blocks prepare concurrently. Finished blocks keep checking
    // their code space while a longer neighboring preparation completes.
    std::size_t count = 0;
    for (const auto& stages : preparations) {
      count = std::max(count, stages.size());
    }
    for (std::size_t index = 0; index < count; ++index) {
      RotatedSurgeryStage combined;
      combined.label = ((index == 0 && !preparedY.empty()) ? "Y: mixed-basis preparation" : "Prepare: hold code space");
      for (std::size_t cell = 0; cell < preparations.size(); ++cell) {
        const auto& stages = preparations[cell];
        const auto& stage = ((index < stages.size()) ? stages[index] : surgeryInputPatches[cell]);
        combined.data.insert(combined.data.end(), stage.data.begin(), stage.data.end());
        combined.checks.insert(combined.checks.end(), stage.checks.begin(), stage.checks.end());
        combined.transitions.insert(combined.transitions.end(), stage.transitions.begin(), stage.transitions.end());
        combined.circuit.resize(std::max(combined.circuit.size(), stage.circuit.size()));
        for (std::size_t layer = 0; layer < stage.circuit.size(); ++layer) {
          for (const auto& [operation, sites] : stage.circuit[layer]) {
            auto& targets = combined.circuit[layer][operation];
            targets.insert(targets.end(), sites.begin(), sites.end());
          }
        }
      }
      prefix.push_back(std::move(combined));
    }
  }
  std::uint64_t prefixCycles = 0;
  for (const auto& stage : prefix) {
    prefixCycles += stage.circuit.size();
  }
  for (auto& [pauli, parity] : surgeryByproducts) {
    for (auto& [cycle, coordinate] : parity.measurements) {
      cycle += prefixCycles;
    }
  }
  if (!preparedY.empty()) {
    CircuitLayout preparation;
    for (const auto& stage : prefix) {
      preparation.insert(preparation.end(), stage.circuit.begin(), stage.circuit.end());
    }
    for (const auto& [block, negative] : preparedY) {
      // Direct preparation yields a known, measurement-dependent Y sign.
      // Interpret its correction as logical X and propagate it through the
      // body's input/output flows. No outcome is rejected or postselected.
      auto parity = GetSurgeryMeasurementParity(preparation, {false, {}}, BuildLogicalPauliOperator(block, 'Y'));
      parity.negative ^= negative;
      const auto correction = BuildLogicalPauliOperator(block, 'X');
      for (const auto& [input, output] : logicalQueries) {
        bool anticommutes = false;
        for (const auto& [q, axis] : correction.second) {
          const auto found = input.second.find(q);
          if (found != input.second.end() && found->second != axis) {
            anticommutes = !anticommutes;
          }
        }
        if (!anticommutes) {
          continue;
        }
        auto& byproduct = surgeryByproducts.at(output);
        byproduct.negative ^= parity.negative;
        byproduct.measurements.insert(
            byproduct.measurements.end(), parity.measurements.begin(), parity.measurements.end());
      }
    }
  }
  surgeryStages.insert(surgeryStages.begin(), prefix.begin(), prefix.end());

  if (noisyObservables) {
    std::uint64_t offset = prefixCycles + physical.size();
    std::set<std::size_t> measuredBlocks;
    for (const auto& [operation, targets] : logicalCircuit.back()) {
      if (operation != "MX" && operation != "MY" && operation != "MZ") {
        throw std::invalid_argument("Surface surgery requires a final Pauli readout layer");
      }
      for (const auto& q : targets) {
        const auto block = logicalQubitID.at(q);
        std::vector<RotatedSurgeryStage> readout;
        if (operation == "MY") {
          readout = BuildYReadoutSurgery(distance);
          const auto shift = CheckedIntegerCast<std::uint16_t>((block + 1) * step, "Y readout offset");
          for (auto& stage : readout) {
            auto Move = [&](auto& site) {
              const auto x = site[0];
              site[0] = CheckedIntegerCast<std::uint16_t>(site[1] + shift, "Y readout x");
              site[1] = CheckedIntegerCast<std::uint16_t>(x + shift, "Y readout y");
            };
            for (auto& layer : stage.circuit) {
              for (auto& [gate, sites] : layer) {
                for (auto& site : sites) {
                  Move(site);
                }
              }
            }
            for (auto& site : stage.data) {
              Move(site);
            }
            for (auto& check : stage.checks) {
              Move(check.ancilla);
              for (auto& site : check.support) {
                Move(site);
              }
            }
            for (auto& defect : stage.transitions) {
              for (auto& vertex : defect.vertices) {
                std::swap(vertex[0], vertex[1]);
                vertex[0] += shift;
                vertex[1] += shift;
              }
            }
          }
        } else {
          RotatedSurgeryStage finish;
          finish.label = "Read logical " + operation.substr(1);
          finish.circuit = {{{operation, GetDataQubits(block)}}};
          readout.push_back(std::move(finish));
        }
        CircuitLayout physicalReadout;
        for (auto& stage : readout) {
          stage.logicalCycle = logicalCircuit.size() - 1;
          for (std::size_t cell = 0; cell < surgeryInputPatches.size(); ++cell) {
            if (cell != block && !measuredBlocks.contains(cell)) {
              const auto& patch = surgeryInputPatches[cell];
              stage.data.insert(stage.data.end(), patch.data.begin(), patch.data.end());
              stage.checks.insert(stage.checks.end(), patch.checks.begin(), patch.checks.end());
            }
          }
          physicalReadout.insert(physicalReadout.end(), stage.circuit.begin(), stage.circuit.end());
        }
        auto parity = GetSurgeryMeasurementParity(
            physicalReadout, BuildLogicalPauliOperator(block, operation.back()), {false, {}});
        for (auto& [cycle, coordinate] : parity.measurements) {
          cycle += offset;
        }
        surgeryReadoutParities.emplace(q, std::move(parity));
        offset += physicalReadout.size();
        surgeryStages.insert(surgeryStages.end(), readout.begin(), readout.end());
        measuredBlocks.insert(block);
      }
    }
  }
  std::vector<PauliOperator> initialChecks;
  if (!noisyInitalization) {
    for (const auto& patch : surgeryInputPatches) {
      for (const auto& check : patch.checks) {
        PauliOperator pauli{false, {}};
        for (const auto& site : check.support) {
          pauli.second[site] = check.pauliType;
        }
        initialChecks.push_back(std::move(pauli));
      }
    }
  }
  surgeryDetectorModel = BuildSurgeryDetectorModel(surgeryStages, initialChecks);
  std::uint64_t cycle = 0;
  std::set<QubitCoordinates> sites;
  for (const auto& stage : surgeryStages) {
    for (const auto& layer : stage.circuit) {
      for (const auto& [operation, targets] : layer) {
        for (const auto& q : targets) {
          sites.insert(q);
          if (operation[0] == 'M' && (!surgeryMeasurementAnchor || std::pair{cycle, q} < *surgeryMeasurementAnchor)) {
            surgeryMeasurementAnchor = std::pair{cycle, q};
          }
        }
      }
      ++cycle;
    }
  }
  encodedQubitCount = sites.size();
}

CircuitLayout RotatedSurfaceCode::BuildYBoundaryTransition(const std::size_t codeDistance) {
  if (codeDistance < ROTATED_MINIMUM_DISTANCE || codeDistance % 2 == 0) {
    throw std::invalid_argument("BuildYBoundaryTransition: distance must be odd and at least three");
  }
  if (codeDistance > std::numeric_limits<std::uint16_t>::max() / 2) {
    throw std::overflow_error("BuildYBoundaryTransition: patch coordinates exceed uint16 range");
  }

  const int edge = static_cast<int>(2 * codeDistance);
  std::set<std::pair<int, int>> sites;
  for (int x = 1; x < edge; x += 2) {
    for (int y = 1; y < edge; y += 2) {
      sites.emplace(x, y);
    }
  }
  for (int x = 0; x <= edge; x += 2) {
    for (int y = 0; y <= edge; y += 2) {
      if ((x == 0 || x == edge) && (y == 0 || y == edge)) {
        continue;
      }
      const bool xCheck = ((x + y) % 4 == 2);
      const bool input = (((y != 0 && y != edge) || xCheck) && ((x != 0 && x != edge) || !xCheck));
      const bool output =
          ((y != 0 || !xCheck) && (y != edge || xCheck) && (x != 0 || !xCheck) && (x != edge || xCheck));
      if (input || output) {
        sites.emplace(x, y);
      }
    }
  }

  CircuitLayout result(8);
  auto Coordinate = [](const int x, const int y) {
    return QubitCoordinates{static_cast<std::uint16_t>(x), static_cast<std::uint16_t>(y)};
  };
  auto Couple = [&](const std::size_t layer,
                    const char* operation,
                    const int x,
                    const int y,
                    const int dx,
                    const int dy,
                    const bool reverse) {
    if (!sites.contains({x + dx, y + dy})) {
      return;
    }
    const auto check = Coordinate(x, y);
    const auto data = Coordinate(x + dx, y + dy);
    auto& targets = result[layer][operation];
    targets.push_back(reverse ? data : check);
    targets.push_back(reverse ? check : data);
  };
  for (const auto& [x, y] : sites) {
    if (x > y) {
      result[6]["H"].push_back(Coordinate(x, y));
    }
    if (x == y && x % 2 == 0) {
      result[6]["SqrtX"].push_back(Coordinate(x, y));
    }
    if (x % 2 != 0) {
      continue;
    }
    const bool xCheck = ((x + y) % 4 == 2);
    const bool top = (y == 0);
    const bool right = (x == edge);
    const bool lower = (x < y);
    const bool diagonal = (x == y || x == y + 2);
    const bool upper = (x > y + 2);

    if ((xCheck && !right) || top) {
      result[0]["RX"].push_back(Coordinate(x, y));
    }
    if ((!xCheck && !top) || right) {
      result[0]["RZ"].push_back(Coordinate(x, y));
    }
    if ((xCheck && !right) || (!xCheck && !top)) {
      Couple(1, "CNOT", x, y, -1, 1, !xCheck);
      Couple(2, "CNOT", x, y, xCheck ? 1 : -1, xCheck ? 1 : -1, !xCheck);
    }
    if (xCheck) {
      Couple(3, "CNOT", x, y, -1, -1, !lower);
      if (upper) {
        Couple(4, "CNOT", x, y, -1, 1, true);
      }
      if (lower) {
        Couple(4, "CNOT", x, y, 1, -1, false);
      }
      if (diagonal && !top) {
        Couple(5, "XCY", x, y, -1, 1, true);
      }
    } else {
      Couple(3, diagonal ? "XCY" : "CNOT", x, y, 1, 1, lower);
      if (upper) {
        Couple(4, "CNOT", x, y, -1, 1, false);
      }
      if (lower) {
        Couple(4, "CNOT", x, y, 1, -1, true);
      }
    }
    if ((xCheck && !top) || right) {
      result[7]["MX"].push_back(Coordinate(x, y));
    }
    if ((!xCheck && !right) || top) {
      result[7]["MZ"].push_back(Coordinate(x, y));
    }
  }
  result[7]["MY"].push_back(Coordinate(1, 1));
  return result;
}

std::vector<RotatedSurgeryStage> RotatedSurfaceCode::BuildYReadoutSurgery(const std::size_t codeDistance) {
  const auto transition = BuildYBoundaryTransition(codeDistance);
  const int edge = static_cast<int>(2 * codeDistance);
  auto boundary = BuildSurgeryBoundaryPatch({1, edge - 1, 1, edge - 1}, {'Z', 'X', 'Z', 'X'}, 2);
  // This primitive's Y boundary requires its own hook ordering.
  // Preserve the published orientation explicitly.
  boundary.circuit.assign(ROTATED_SURGERY_ROUND_LAYERS, {});
  for (auto& check : boundary.checks) {
    const auto order =
        ((check.pauliType == 'X') ? std::array<std::pair<int, int>, 4>{{{1, -1}, {-1, -1}, {1, 1}, {-1, 1}}}
                                  : std::array<std::pair<int, int>, 4>{{{1, -1}, {1, 1}, {-1, -1}, {-1, 1}}});
    for (std::size_t i = 0; i < check.support.size(); ++i) {
      const auto& target = check.support[i];
      const std::pair delta{
          static_cast<int>(target[0]) - check.ancilla[0], static_cast<int>(target[1]) - check.ancilla[1]};
      const auto layer = static_cast<std::size_t>(std::find(order.begin(), order.end(), delta) - order.begin());
      check.scheduleOrder[i] = layer;
      auto& targets = boundary.circuit[layer + 1]["CNOT"];
      targets.push_back((check.pauliType == 'X') ? check.ancilla : target);
      targets.push_back((check.pauliType == 'X') ? target : check.ancilla);
    }
    boundary.circuit.front()[(check.pauliType == 'X') ? "RX" : "RZ"].push_back(check.ancilla);
    boundary.circuit.back()[(check.pauliType == 'X') ? "MX" : "MZ"].push_back(check.ancilla);
  }
  std::vector<RotatedSurgeryStage> stages;
  stages.push_back(boundary);
  stages.back().label = "Y: boundary transition";
  stages.back().circuit = transition;
  // The walking upper-right region exchanges X/Z check flows, including their
  // locations. Its diagonal seam implements a spacelike twist without transversal H.
  const double extent = edge;
  const double middle = transition.size() / 2.0;
  stages.back().transitions = {
      {'H', {{0, extent, middle}, {extent, extent, middle}, {extent, 0, middle}}, false, "Y transition"},
      {'Y', {{0, extent, middle}, {extent, 0, middle}}, false, {}}};
  for (std::size_t round = 0; round < codeDistance / 2; ++round) {
    stages.push_back(boundary);
    stages.back().label = "Y: hold boundary";
  }
  stages.push_back(boundary);
  auto& readout = stages.back();
  readout.label = "Y: mixed-basis readout";
  for (const auto& target : readout.data) {
    readout.circuit.back()[(target[0] + target[1] < edge + 2) ? "MZ" : "MX"].push_back(target);
  }
  readout.data.clear();
  readout.checks.clear();
  return stages;
}

std::vector<RotatedSurgeryStage> RotatedSurfaceCode::BuildYPreparationSurgery(const std::size_t codeDistance) {
  const auto readout = BuildYReadoutSurgery(codeDistance);
  const int edge = CheckedIntegerCast<int>(2 * codeDistance, "Y preparation extent");
  const auto output = BuildSurgeryBoundaryPatch({1, edge - 1, 1, edge - 1}, {'Z', 'Z', 'X', 'X'}, 2);
  std::vector<RotatedSurgeryStage> result;
  for (std::size_t i = readout.size(); i-- > 0;) {
    auto stage = ((i == 0) ? output : readout[i - 1]);
    stage.label = ((i == readout.size() - 1) ? "Y: mixed-basis preparation" : "Y: prepare boundary");
    stage.circuit.clear();
    stage.transitions = readout[i].transitions;
    for (auto& face : stage.transitions) {
      for (auto& vertex : face.vertices) {
        vertex[2] = readout[i].circuit.size() - vertex[2];
      }
    }
    for (auto layer = readout[i].circuit.rbegin(); layer != readout[i].circuit.rend(); ++layer) {
      InstructionCycle reversed;
      for (const auto& [operation, sites] : *layer) {
        const auto inverse =
            ((operation[0] == 'M')       ? "R" + operation.substr(1)
                 : (operation[0] == 'R') ? "M" + operation.substr(1)
                                         : INVERSE_CLIFFORD_OPERATIONS.at(operation));
        reversed[inverse] = sites;
      }
      stage.circuit.push_back(std::move(reversed));
    }
    if (i == readout.size() - 1) {
      // Keep each prepared patch's cap separate when several logical blocks
      // initialize concurrently; never span the space between their patches.
      const double extent = edge;
      stage.transitions.push_back(
          {'X', {{0, 0, 0}, {extent, 0, 0}, {0, extent, 0}}, true, "Mixed-basis Y preparation"});
      stage.transitions.push_back(
          {'Z', {{extent, 0, 0}, {extent, extent, 0}, {0, extent, 0}}, true, "Mixed-basis Y preparation"});
    }
    result.push_back(std::move(stage));
  }
  return result;
}

std::vector<RotatedSurgeryStage> RotatedSurfaceCode::BuildHadamardSurgery(const std::size_t codeDistance) {
  if (codeDistance < ROTATED_MINIMUM_DISTANCE || codeDistance % 2 == 0) {
    throw std::invalid_argument("BuildHadamardSurgery: distance must be odd and at least three");
  }
  if (codeDistance > (std::numeric_limits<std::uint16_t>::max() - 2) / 4) {
    throw std::overflow_error("BuildHadamardSurgery: patch coordinates exceed uint16 range");
  }
  const int d = static_cast<int>(codeDistance);
  auto Coordinate = [](const int x, const int y) {
    return QubitCoordinates{static_cast<std::uint16_t>(x), static_cast<std::uint16_t>(y)};
  };
  // The two irregular patches move the logical corner across the extended
  // rectangle. Their coupling orders differ to keep hooks transverse to the
  // changing logical paths. A uniform order across these stages loses distance.
  auto Patch =
      [&](const int y0, const int y1, const int xParity, const char kind, const int shiftX = 0, const int shiftY = 0) {
        RotatedSurgeryStage result;
        std::set<std::pair<int, int>> data;
        for (int x = 1; x < 2 * d; x += 2) {
          for (int y = y0; y <= y1; y += 2) {
            if (kind != 'c' || x != 2 * d - 1 || y != 1) {
              data.emplace(x, y);
            }
          }
        }
        for (const auto& [x, y] : data) {
          result.data.push_back(Coordinate(x + shiftX, y + shiftY));
        }
        for (int x = 0; x <= 2 * d; x += 2) {
          for (int y = y0 - 1; y <= y1 + 1; y += 2) {
            const char axis = (((x + y) % 4 == xParity) ? 'X' : 'Z');
            if ((x == 0 || x == 2 * d) && (y == y0 - 1 || y == y1 + 1)) {
              continue;
            }
            if (kind == 'c' || kind == 'd') {
              if (x == 0 && (y == 2 * d || axis != ((y < 2 * d) ? 'X' : 'Z'))) {
                continue;
              }
              if (x == 2 * d && axis != ((kind == 'c') ? 'Z' : 'X')) {
                continue;
              }
              if ((y == y0 - 1 && axis != 'Z') || (y == y1 + 1 && axis != 'X')) {
                continue;
              }
            } else if (((x == 0 || x == 2 * d) && axis != 'X') || ((y == y0 - 1 || y == y1 + 1) && axis != 'Z')) {
              continue;
            }
            const bool flipped = ((kind == 'c') ? x + y >= 2 * d + 2 : kind == 'd' && y - x < 2 * d);
            std::array<std::pair<int, int>, 4> order =
                (((axis == 'X') != flipped) ? std::array<std::pair<int, int>, 4>{{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}}
                                            : std::array<std::pair<int, int>, 4>{{{1, 1}, {-1, 1}, {1, -1}, {-1, -1}}});
            RotatedStabilizerSpec check;
            check.pauliType = axis;
            check.ancilla = Coordinate(x + shiftX, y + shiftY);
            for (std::size_t layer = 0; layer < order.size(); ++layer) {
              auto [dx, dy] = order[layer];
              if (kind == 'd') {
                const int oldDx = dx;
                dx = -dy;
                dy = oldDx;
              }
              if (data.contains({x + dx, y + dy})) {
                check.support.push_back(Coordinate(x + dx + shiftX, y + dy + shiftY));
                check.scheduleOrder.push_back(layer);
              }
            }
            if (check.support.size() >= 2) {
              check.stabilizerId = result.checks.size();
              result.checks.push_back(std::move(check));
            }
          }
        }
        result.circuit.resize(ROTATED_SURGERY_ROUND_LAYERS);
        for (const auto& check : result.checks) {
          result.circuit.front()[(check.pauliType == 'X') ? "RX" : "RZ"].push_back(check.ancilla);
          for (std::size_t i = 0; i < check.support.size(); ++i) {
            auto& targets = result.circuit[1 + check.scheduleOrder[i]]["CNOT"];
            targets.push_back((check.pauliType == 'X') ? check.ancilla : check.support[i]);
            targets.push_back((check.pauliType == 'X') ? check.support[i] : check.ancilla);
          }
          result.circuit.back()[(check.pauliType == 'X') ? "MX" : "MZ"].push_back(check.ancilla);
        }
        return result;
      };
  auto Difference = [](const auto& first, const auto& second) {
    std::vector<QubitCoordinates> result;
    std::set_difference(first.begin(), first.end(), second.begin(), second.end(), std::back_inserter(result));
    return result;
  };
  std::vector<RotatedSurgeryStage> stages;
  auto Append = [&](const RotatedSurgeryStage& geometry, const std::string& label, const CircuitLayout& prefix) {
    stages.push_back(geometry);
    auto& stage = stages.back();
    stage.label = label;
    stage.circuit.insert(stage.circuit.begin(), prefix.begin(), prefix.end());
  };
  const auto initial = Patch(2 * d + 1, 4 * d - 1, 2, 'r');
  const auto expanded = Patch(1, 4 * d - 1, 0, 'c');
  Append(expanded, "H: extend", {{{"H", initial.data}, {"RX", Difference(expanded.data, initial.data)}}});
  stages.back().transitions.push_back(
      {'H',
       {{0, 2.0 * d, 0.5}, {2.0 * d, 2.0 * d, 0.5}, {2.0 * d, 4.0 * d, 0.5}, {0, 4.0 * d, 0.5}},
       false,
       "H + deformation"});
  for (int round = 1; round < d; ++round) {
    Append(expanded, "H: hold extension", {});
  }
  const auto switched = Patch(1, 4 * d - 1, 0, 'd');
  Append(switched, "H: move boundary", {{{"RZ", Difference(switched.data, expanded.data)}}});
  for (int round = 1; round < d; ++round) {
    Append(switched, "H: hold boundary", {});
  }
  const auto bottom = Patch(1, 2 * d - 1, 0, 'r');
  Append(bottom, "H: contract", {{{"MZ", Difference(switched.data, bottom.data)}}});
  const auto extended = Patch(1, 4 * d - 3, 0, 'r');
  Append(extended, "H: extend return", {{{"RZ", Difference(extended.data, bottom.data)}}});
  for (int round = 1; round < d; ++round) {
    Append(extended, "H: hold return", {});
  }
  auto raised = Patch(2 * d - 1, 4 * d - 3, 0, 'r');
  Append(raised, "H: contract return", {{{"MZ", Difference(extended.data, raised.data)}}});
  for (const int dx : {1, -1}) {
    const auto moved = Patch(2 * d - 1, 4 * d - 3, 0, 'r', (dx == 1) ? 1 : 0, (dx == 1) ? 1 : 2);
    CircuitLayout motion(4);
    for (const auto& source : raised.data) {
      const auto target = Coordinate(static_cast<int>(source[0]) + dx, source[1] + 1);
      motion[0]["RZ"].push_back(target);
      for (std::size_t layer = 1; layer <= 3; ++layer) {
        auto& targets = motion[layer]["CNOT"];
        targets.push_back((layer == 2) ? target : source);
        targets.push_back((layer == 2) ? source : target);
      }
    }
    Append(moved, "H: physical return swap", motion);
    raised = moved;
  }
  return stages;
}

RotatedSurgeryStage RotatedSurfaceCode::BuildSurgeryBoundaryPatch(
    const std::array<int, 4>& bounds,
    const std::array<char, 4>& boundaries,
    const int xParity) {
  const auto [left, right, bottom, top] = bounds;
  const auto Coordinate = [](const int x, const int y) {
    return QubitCoordinates{
        CheckedIntegerCast<std::uint16_t>(x, "surgery patch x"),
        CheckedIntegerCast<std::uint16_t>(y, "surgery patch y")};
  };
  std::set<std::pair<int, int>> data;
  std::map<std::pair<int, int>, char> ancillas;
  const std::array<std::pair<int, int>, 4> neighbors{{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
  for (int x = left; x <= right; x += 2) {
    for (int y = bottom; y <= top; y += 2) {
      data.emplace(x, y);
    }
  }
  for (int x = left - 1; x <= right + 1; x += 2) {
    for (int y = bottom - 1; y <= top + 1; y += 2) {
      const char axis = (((x + y) % 4 == xParity) ? 'X' : 'Z');
      if ((x == left - 1 && axis != boundaries[0]) || (x == right + 1 && axis != boundaries[1]) ||
          (y == bottom - 1 && axis != boundaries[2]) || (y == top + 1 && axis != boundaries[3])) {
        continue;
      }
      const auto count = std::count_if(neighbors.begin(), neighbors.end(), [&](const auto& offset) {
        return data.contains({x + offset.first, y + offset.second});
      });
      if (count >= 2) {
        ancillas.emplace(std::pair{x, y}, axis);
      }
    }
  }
  std::erase_if(data, [&](const auto& site) {
    return std::count_if(neighbors.begin(), neighbors.end(), [&](const auto& offset) {
             return ancillas.contains({site.first + offset.first, site.second + offset.second});
           }) < 2;
  });
  RotatedSurgeryStage result;
  result.circuit.resize(ROTATED_SURGERY_ROUND_LAYERS);
  for (const auto& [x, y] : data) {
    result.data.push_back(Coordinate(x, y));
  }
  for (const auto& [site, axis] : ancillas) {
    RotatedStabilizerSpec check;
    check.stabilizerId = result.checks.size();
    check.pauliType = axis;
    check.ancilla = Coordinate(site.first, site.second);
    const auto order =
        ((axis == 'X') ? neighbors : std::array<std::pair<int, int>, 4>{{{1, 1}, {-1, 1}, {1, -1}, {-1, -1}}});
    result.circuit.front()[(axis == 'X') ? "RX" : "RZ"].push_back(check.ancilla);
    for (std::size_t layer = 0; layer < order.size(); ++layer) {
      const auto [dx, dy] = order[layer];
      if (!data.contains({site.first + dx, site.second + dy})) {
        continue;
      }
      const auto target = Coordinate(site.first + dx, site.second + dy);
      check.support.push_back(target);
      check.scheduleOrder.push_back(layer);
      auto& targets = result.circuit[layer + 1]["CNOT"];
      targets.push_back((axis == 'X') ? check.ancilla : target);
      targets.push_back((axis == 'X') ? target : check.ancilla);
    }
    result.circuit.back()[(axis == 'X') ? "MX" : "MZ"].push_back(check.ancilla);
    result.checks.push_back(std::move(check));
  }
  return result;
}

std::vector<RotatedSurgeryStage> RotatedSurfaceCode::BuildCnotSurgery(const std::size_t codeDistance) {
  if (codeDistance < ROTATED_MINIMUM_DISTANCE || codeDistance % 2 == 0) {
    throw std::invalid_argument("BuildCnotSurgery: distance must be odd and at least three");
  }
  if (codeDistance > (std::numeric_limits<std::uint16_t>::max() - 2) / 4) {
    throw std::overflow_error("BuildCnotSurgery: patch coordinates exceed uint16 range");
  }
  const int d = static_cast<int>(codeDistance);
  const int offset = 2 * d + 2;
  auto Patch = [&](const int left, const int right, const int bottom, const int top) {
    return BuildSurgeryBoundaryPatch({left, right, bottom, top}, {'X', 'X', 'Z', 'Z'}, 2);
  };
  auto Combine = [](const std::vector<RotatedSurgeryStage>& patches) {
    RotatedSurgeryStage result;
    result.circuit.resize(ROTATED_SURGERY_ROUND_LAYERS);
    for (const auto& patch : patches) {
      result.data.insert(result.data.end(), patch.data.begin(), patch.data.end());
      for (auto check : patch.checks) {
        check.stabilizerId = result.checks.size();
        result.checks.push_back(std::move(check));
      }
      for (std::size_t layer = 0; layer < ROTATED_SURGERY_ROUND_LAYERS; ++layer) {
        for (const auto& [operation, targets] : patch.circuit[layer]) {
          result.circuit[layer][operation].insert(
              result.circuit[layer][operation].end(), targets.begin(), targets.end());
        }
      }
    }
    std::sort(result.data.begin(), result.data.end());
    return result;
  };
  auto Difference = [](const auto& first, const auto& second) {
    std::vector<QubitCoordinates> result;
    std::set_difference(first.begin(), first.end(), second.begin(), second.end(), std::back_inserter(result));
    return result;
  };
  const auto control = Patch(1, 2 * d - 1, 1, 2 * d - 1);
  const auto ancilla = Patch(offset + 1, offset + 2 * d - 1, 1, 2 * d - 1);
  const auto target = Patch(offset + 1, offset + 2 * d - 1, offset + 1, offset + 2 * d - 1);
  const auto initial = Combine({control, target});
  const auto separate = Combine({control, ancilla, target});
  const auto zz = Combine({Patch(1, 4 * d + 1, 1, 2 * d - 1), target});
  const auto xx = Combine({control, Patch(offset + 1, offset + 2 * d - 1, 1, 4 * d + 1)});
  std::vector<RotatedSurgeryStage> stages;
  auto Append = [&](const RotatedSurgeryStage& geometry, const std::string& label, const CircuitLayout& prefix) {
    stages.push_back(geometry);
    stages.back().label = label;
    stages.back().circuit.insert(stages.back().circuit.begin(), prefix.begin(), prefix.end());
  };
  Append(separate, "CNOT: prepare X ancilla", {{{"RX", ancilla.data}}});
  for (int round = 1; round < d; ++round) {
    Append(separate, "CNOT: hold preparation", {});
  }
  const auto zzBridge = Difference(zz.data, separate.data);
  Append(zz, "CNOT: merge ZZ", {{{"RX", zzBridge}}});
  for (int round = 1; round < d; ++round) {
    Append(zz, "CNOT: hold ZZ", {});
  }
  Append(separate, "CNOT: split ZZ", {{{"MX", zzBridge}}});
  const auto xxBridge = Difference(xx.data, separate.data);
  Append(xx, "CNOT: merge XX", {{{"RZ", xxBridge}}});
  for (int round = 1; round < d; ++round) {
    Append(xx, "CNOT: hold XX", {});
  }
  Append(separate, "CNOT: split XX", {{{"MZ", xxBridge}}});
  Append(initial, "CNOT: read Z ancilla", {{{"MZ", ancilla.data}}});
  return stages;
}

std::vector<RotatedSurgeryStage> RotatedSurfaceCode::BuildPhaseSurgery(const std::size_t codeDistance) {
  if (codeDistance > (std::numeric_limits<std::uint16_t>::max() - 2) / 4) {
    throw std::overflow_error("BuildPhaseSurgery: patch coordinates exceed uint16 range");
  }
  const auto readout = BuildYReadoutSurgery(codeDistance);
  const int d = static_cast<int>(codeDistance);
  const int offset = 2 * d + 2;
  const auto control = BuildSurgeryBoundaryPatch({1, 2 * d - 1, 1, 2 * d - 1}, {'X', 'X', 'Z', 'Z'}, 2);
  const auto branch =
      BuildSurgeryBoundaryPatch({offset + 1, offset + 2 * d - 1, 1, 2 * d - 1}, {'X', 'X', 'Z', 'Z'}, 2);
  const auto expanded = BuildSurgeryBoundaryPatch({1, 4 * d + 1, 1, 2 * d - 1}, {'X', 'X', 'Z', 'Z'}, 2);
  auto Difference = [](const auto& first, const auto& second) {
    std::vector<QubitCoordinates> result;
    std::set_difference(first.begin(), first.end(), second.begin(), second.end(), std::back_inserter(result));
    return result;
  };
  std::vector<RotatedSurgeryStage> stages;
  stages.push_back(expanded);
  stages.back().label = "S: extend";
  stages.back().circuit.insert(stages.back().circuit.begin(), {{"RX", Difference(expanded.data, control.data)}});
  for (int round = 1; round < d; ++round) {
    stages.push_back(expanded);
    stages.back().label = "S: hold extension";
  }
  auto separate = control;
  separate.data.insert(separate.data.end(), branch.data.begin(), branch.data.end());
  separate.checks.insert(separate.checks.end(), branch.checks.begin(), branch.checks.end());
  for (std::size_t layer = 0; layer < branch.circuit.size(); ++layer) {
    for (const auto& [operation, targets] : branch.circuit[layer]) {
      separate.circuit[layer][operation].insert(
          separate.circuit[layer][operation].end(), targets.begin(), targets.end());
    }
  }
  separate.label = "S: split";
  separate.circuit.insert(separate.circuit.begin(), {{"MX", Difference(expanded.data, separate.data)}});
  stages.push_back(std::move(separate));
  const auto Relocate = [offset](const QubitCoordinates& site) {
    return QubitCoordinates{static_cast<std::uint16_t>(site[1] + offset), site[0]};
  };
  for (auto stage : readout) {
    stage.label = "S: " + stage.label;
    for (auto& layer : stage.circuit) {
      for (auto& [operation, targets] : layer) {
        for (auto& site : targets) {
          site = Relocate(site);
        }
      }
    }
    for (auto& site : stage.data) {
      site = Relocate(site);
    }
    for (auto& check : stage.checks) {
      check.ancilla = Relocate(check.ancilla);
      for (auto& site : check.support) {
        site = Relocate(site);
      }
    }
    for (auto& defect : stage.transitions) {
      for (auto& vertex : defect.vertices) {
        std::swap(vertex[0], vertex[1]);
        vertex[0] += offset;
      }
    }
    // The surviving data patch is checked concurrently while
    // its branch is measured. The branch is never re-prepared after readout.
    const auto start = stage.circuit.size() - control.circuit.size();
    for (std::size_t layer = 0; layer < control.circuit.size(); ++layer) {
      for (const auto& [operation, targets] : control.circuit[layer]) {
        stage.circuit[start + layer][operation].insert(
            stage.circuit[start + layer][operation].end(), targets.begin(), targets.end());
      }
    }
    stage.data.insert(stage.data.end(), control.data.begin(), control.data.end());
    stage.checks.insert(stage.checks.end(), control.checks.begin(), control.checks.end());
    stages.push_back(std::move(stage));
  }
  for (auto& stage : stages) {
    std::sort(stage.data.begin(), stage.data.end());
    for (std::size_t i = 0; i < stage.checks.size(); ++i) {
      stage.checks[i].stabilizerId = i;
    }
  }
  return stages;
}

std::vector<RotatedSurgeryStage> RotatedSurfaceCode::BuildCliffordSurgery(
    const std::size_t codeDistance,
    const CircuitLayout& circuit,
    const std::vector<QubitCoordinates>& qubits) {
  if (codeDistance < ROTATED_MINIMUM_DISTANCE || codeDistance % 2 == 0 || qubits.empty()) {
    throw std::invalid_argument("BuildCliffordSurgery: invalid distance or empty register");
  }
  const auto d = CheckedIntegerCast<int>(codeDistance, "surgery distance");
  const int step = 2 * d + 2;
  const auto cells = CheckedIntegerCast<int>(qubits.size(), "surgery patch cells");
  if (static_cast<std::uint64_t>(cells + 2) * step > std::numeric_limits<std::uint16_t>::max()) {
    throw std::overflow_error("BuildCliffordSurgery: physical grid exceeds uint16 range");
  }
  std::map<QubitCoordinates, int> logicalCells;
  for (std::size_t i = 0; i < qubits.size(); ++i) {
    if (!logicalCells.emplace(qubits[i], static_cast<int>(i)).second) {
      throw std::invalid_argument("BuildCliffordSurgery: duplicate logical coordinate");
    }
  }
  auto Transform = [&](RotatedSurgeryStage stage, const auto& coordinate) {
    for (auto& layer : stage.circuit) {
      for (auto& [operation, targets] : layer) {
        for (auto& site : targets) {
          site = coordinate(site);
        }
      }
    }
    for (auto& site : stage.data) {
      site = coordinate(site);
    }
    for (auto& check : stage.checks) {
      check.ancilla = coordinate(check.ancilla);
      for (auto& site : check.support) {
        site = coordinate(site);
      }
    }
    const auto origin = coordinate(QubitCoordinates{0, 0});
    const auto xAxis = coordinate(QubitCoordinates{1, 0});
    const auto yAxis = coordinate(QubitCoordinates{0, 1});
    for (auto& defect : stage.transitions) {
      for (auto& vertex : defect.vertices) {
        const double x = vertex[0];
        const double y = vertex[1];
        for (std::size_t axis = 0; axis < 2; ++axis) {
          vertex[axis] = origin[axis] + x * (static_cast<int>(xAxis[axis]) - origin[axis]) +
              y * (static_cast<int>(yAxis[axis]) - origin[axis]);
        }
      }
    }
    return stage;
  };
  auto Coordinate = [](const int x, const int y) {
    return QubitCoordinates{
        CheckedIntegerCast<std::uint16_t>(x, "compiled surgery x"),
        CheckedIntegerCast<std::uint16_t>(y, "compiled surgery y")};
  };
  const auto canonical = BuildSurgeryBoundaryPatch({1, 2 * d - 1, 1, 2 * d - 1}, {'X', 'X', 'Z', 'Z'}, 2);
  std::vector<RotatedSurgeryStage> patches;
  for (int cell = 0; cell < cells; ++cell) {
    patches.push_back(Transform(
        canonical, [&](const auto& q) { return Coordinate(q[0] + (cell + 1) * step, q[1] + (cell + 1) * step); }));
  }
  std::vector<RotatedSurgeryStage> result;
  std::size_t logicalCycle = 0;
  auto Append = [&](RotatedSurgeryStage stage, const std::set<int>& active) {
    stage.logicalCycle = logicalCycle;
    // Idle syndrome rounds occupy the final six layers, on disjoint patches.
    // Keep every primitive layer and required hold; never squeeze its duration.
    if (stage.circuit.size() < ROTATED_SURGERY_ROUND_LAYERS) {
      stage.circuit.resize(ROTATED_SURGERY_ROUND_LAYERS);
    }
    const auto start = stage.circuit.size() - ROTATED_SURGERY_ROUND_LAYERS;
    for (int cell = 0; cell < cells; ++cell) {
      if (active.contains(cell)) {
        continue;
      }
      stage.serialIdleCycles += ROTATED_SURGERY_ROUND_LAYERS;
      const auto& idle = patches[cell];
      stage.data.insert(stage.data.end(), idle.data.begin(), idle.data.end());
      stage.checks.insert(stage.checks.end(), idle.checks.begin(), idle.checks.end());
      for (std::size_t layer = 0; layer < ROTATED_SURGERY_ROUND_LAYERS; ++layer) {
        for (const auto& [operation, targets] : idle.circuit[layer]) {
          auto& combined = stage.circuit[start + layer][operation];
          combined.insert(combined.end(), targets.begin(), targets.end());
        }
      }
    }
    std::sort(stage.data.begin(), stage.data.end());
    for (std::size_t i = 0; i < stage.checks.size(); ++i) {
      stage.checks[i].stabilizerId = i;
    }
    result.push_back(std::move(stage));
  };
  const auto cnot = BuildCnotSurgery(codeDistance);
  auto AdjacentCnot = [&](const int control, const int target) {
    if (std::abs(control - target) != 1) {
      throw std::invalid_argument("BuildCliffordSurgery: CNOT cells must be adjacent");
    }
    for (const auto& stage : cnot) {
      Append(
          Transform(
              stage,
              [&](const auto& q) {
                const int offset = (control + 1) * step;
                return (control < target) ? Coordinate(offset + q[0], offset + q[1])
                                          : Coordinate(offset + 2 * d - q[0], offset + 2 * d - q[1]);
              }),
          {control, target});
    }
  };
  auto Swap = [&](const int first, const int second) {
    AdjacentCnot(first, second);
    AdjacentCnot(second, first);
    AdjacentCnot(first, second);
  };
  auto RoutedCnot = [&](const int control, const int target) {
    if (control == target) {
      throw std::invalid_argument("BuildCliffordSurgery: CNOT cannot target its control");
    }
    std::vector<std::pair<int, int>> route;
    int position = control;
    const int direction = ((control < target) ? 1 : -1);
    while (std::abs(position - target) > 1) {
      route.emplace_back(position, position + direction);
      Swap(position, position + direction);
      position += direction;
    }
    AdjacentCnot(position, target);
    for (auto move = route.rbegin(); move != route.rend(); ++move) {
      Swap(move->first, move->second);
    }
  };
  const auto hadamard = BuildHadamardSurgery(codeDistance);
  const auto phase = BuildPhaseSurgery(codeDistance);
  auto Single = [&](const std::string& operation, const int cell) {
    for (const auto& primitive : CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.at(operation)) {
      if (primitive == "H") {
        for (const auto& stage : hadamard) {
          Append(
              Transform(
                  stage,
                  [&](const auto& q) {
                    const int offset = (cell + 1) * step;
                    return Coordinate(offset + 2 * d - q[0], offset + q[1] - 2 * d);
                  }),
              {cell});
        }
      } else if (primitive == "S" || primitive == "St") {
        for (const auto& stage : phase) {
          Append(
              Transform(
                  stage,
                  [&](const auto& q) {
                    const int offset = (cell + 1) * step;
                    return Coordinate(offset + q[0], offset + q[1]);
                  }),
              {cell});
        }
        if (primitive == "S") {
          continue;
        }
        auto correction = patches[cell];
        correction.label = "S dagger: logical Z";
        std::vector<QubitCoordinates> support;
        for (const auto& q : correction.data) {
          if (q[0] == (cell + 1) * step + 1) {
            support.push_back(q);
          }
        }
        correction.circuit.insert(correction.circuit.begin(), {{"Z", support}});
        Append(std::move(correction), {cell});
      } else {
        auto pauli = patches[cell];
        pauli.label = "Logical " + primitive;
        InstructionCycle layer;
        for (const auto& q : pauli.data) {
          const bool x = (primitive != "Z" && q[1] == (cell + 1) * step + 1);
          const bool z = (primitive != "X" && q[0] == (cell + 1) * step + 1);
          if (x || z) {
            layer[(x && z) ? "Y" : x ? "X" : "Z"].push_back(q);
          }
        }
        pauli.circuit.insert(pauli.circuit.begin(), std::move(layer));
        Append(std::move(pauli), {cell});
      }
    }
  };
  for (const auto& layer : circuit) {
    std::set<QubitCoordinates> occupied;
    for (const auto& [operation, targets] : layer) {
      for (const auto& q : targets) {
        if (!logicalCells.contains(q) || !occupied.insert(q).second) {
          throw std::invalid_argument("BuildCliffordSurgery: invalid or conflicting logical target");
        }
      }
      if (operation == "I") {
        auto idle = patches.front();
        idle.label = "Logical idle";
        Append(std::move(idle), {0});
      } else if (CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.contains(operation)) {
        for (const auto& q : targets) {
          Single(operation, logicalCells.at(q));
        }
      } else if (TWO_QUBIT_OPERATIONS.contains(operation) && targets.size() % 2 == 0) {
        for (std::size_t i = 0; i < targets.size(); i += 2) {
          const int control = logicalCells.at(targets[i]);
          const int target = logicalCells.at(targets[i + 1]);
          if (operation == "CX" || operation == "CNOT") {
            RoutedCnot(control, target);
          } else if (operation == "SWAP") {
            RoutedCnot(control, target);
            RoutedCnot(target, control);
            RoutedCnot(control, target);
          } else if (operation == "CZ") {
            Single("H", target);
            RoutedCnot(control, target);
            Single("H", target);
          } else if (operation == "CY" || operation == "XCY") {
            if (operation == "XCY") {
              Single("H", control);
            }
            Single("St", target);
            RoutedCnot(control, target);
            Single("S", target);
            if (operation == "XCY") {
              Single("H", control);
            }
          } else {
            throw std::invalid_argument("BuildCliffordSurgery: unsupported controlled Clifford");
          }
        }
      } else {
        throw std::invalid_argument("BuildCliffordSurgery: expected a unitary Clifford operation");
      }
    }
    ++logicalCycle;
  }
  return result;
}

std::vector<CircuitSpacetimeDefect> RotatedSurfaceCode::DescribeSurgerySpacetime(
    const std::vector<RotatedSurgeryStage>& stages,
    const std::vector<RotatedSurgeryStage>& inputPatches) {
  std::vector<CircuitSpacetimeDefect> result;
  if (stages.empty()) {
    return result;
  }
  using Point = std::pair<int, int>;
  std::set<Point> previous;
  std::vector<RotatedStabilizerSpec> previousChecks;
  for (const auto& patch : inputPatches) {
    for (const auto& q : patch.data) {
      previous.emplace(q[0], q[1]);
    }
    previousChecks.insert(previousChecks.end(), patch.checks.begin(), patch.checks.end());
  }
  // Omitted corner sites affect the microscopic check layout without introducing notches in
  // the conceptual volume. Fill only components missing rectangular corners;
  // never bridge separate patches or surgery arms.
  const auto CloseDisplayCorners = [](std::set<Point>& sites) {
    auto remaining = sites;
    while (!remaining.empty()) {
      std::vector<Point> component{*remaining.begin()};
      remaining.erase(component.front());
      int left = component.front().first;
      int right = left;
      int bottom = component.front().second;
      int top = bottom;
      for (std::size_t i = 0; i < component.size(); ++i) {
        const auto [x, y] = component[i];
        left = std::min(left, x);
        right = std::max(right, x);
        bottom = std::min(bottom, y);
        top = std::max(top, y);
        for (const auto& [dx, dy] : std::array<Point, 4>{{{-2, 0}, {2, 0}, {0, -2}, {0, 2}}}) {
          if (remaining.erase({x + dx, y + dy})) {
            component.emplace_back(x + dx, y + dy);
          }
        }
      }
      if (left == right || bottom == top) {
        continue;
      }
      std::vector<Point> missing;
      for (const Point& corner : {Point{left, bottom}, Point{left, top}, Point{right, bottom}, Point{right, top}}) {
        if (!sites.contains(corner)) {
          missing.push_back(corner);
        }
      }
      if (component.size() + missing.size() ==
          static_cast<std::size_t>((right - left + 2) / 2) * ((top - bottom + 2) / 2)) {
        sites.insert(missing.begin(), missing.end());
      }
    }
  };
  auto previousDisplay = previous;
  CloseDisplayCorners(previousDisplay);
  double time = 0;
  // Each entry is an oriented, typed edge. Consecutive identical edges share one
  // sheet, so syndrome holds remain their true duration without visual striping.
  std::map<std::tuple<char, int, int, int, int>, std::size_t> openSheets;
  std::vector<CircuitSpacetimeDefect> cornerWalls;
  for (const auto& stage : stages) {
    const double end = time + stage.circuit.size();
    std::set<Point> data;
    for (const auto& q : stage.data) {
      data.emplace(q[0], q[1]);
    }
    const auto outputData = data;
    if (outputData != previous) {
      cornerWalls.clear();
    }
    for (const auto& wall : stage.transitions) {
      if (wall.type == 'H' && wall.label == "H + deformation") {
        cornerWalls.push_back(wall);
      }
    }
    auto boundaryChecks = stage.checks;
    // A branch destroyed in the last layer still occupies its volume throughout
    // the readout round. Output-only geometry would leave a floating temporal cap.
    if (!stage.circuit.empty()) {
      for (const auto& [operation, targets] : stage.circuit.back()) {
        if (operation == "MX" || operation == "MZ" || operation == "MY") {
          for (const auto& q : targets) {
            if (previous.contains({q[0], q[1]}) && !outputData.contains({q[0], q[1]})) {
              data.emplace(q[0], q[1]);
            }
          }
        }
      }
    }
    // Initializing a SWAP destination and measuring its vacated source do not
    // prepare/destroy a logical boundary: the encoded state is being translated.
    std::set<Point> transferred;
    std::map<Point, Point> transfers;
    double motionEnd = time;
    for (std::size_t layer = 0; layer + 2 < stage.circuit.size(); ++layer) {
      const auto a = stage.circuit[layer].find("CNOT");
      const auto b = stage.circuit[layer + 1].find("CNOT");
      const auto c = stage.circuit[layer + 2].find("CNOT");
      if (a == stage.circuit[layer].end() || b == stage.circuit[layer + 1].end() ||
          c == stage.circuit[layer + 2].end()) {
        continue;
      }
      for (std::size_t i = 0; i + 1 < a->second.size(); i += 2) {
        const auto& first = a->second[i];
        const auto& second = a->second[i + 1];
        bool reverse = false;
        bool repeat = false;
        for (std::size_t j = 0; j + 1 < b->second.size(); j += 2) {
          reverse |= (b->second[j] == second && b->second[j + 1] == first);
        }
        for (std::size_t j = 0; j + 1 < c->second.size(); j += 2) {
          repeat |= (c->second[j] == first && c->second[j + 1] == second);
        }
        if (reverse && repeat) {
          transferred.emplace(first[0], first[1]);
          transferred.emplace(second[0], second[1]);
          const Point source{first[0], first[1]};
          const Point destination{second[0], second[1]};
          if (previous.contains(source) && outputData.contains(destination)) {
            transfers[source] = destination;
            motionEnd = std::max(motionEnd, time + layer + 3);
          }
        }
      }
    }
    // A vacated SWAP source may immediately become a measured check ancilla.
    // That measurement does not keep the old logical data footprint alive.
    for (const auto& site : transferred) {
      if (!outputData.contains(site)) {
        data.erase(site);
      }
    }
    auto outputDisplay = outputData;
    CloseDisplayCorners(outputDisplay);
    if (std::any_of(data.begin(), data.end(), [&](const auto& p) { return !outputDisplay.contains(p); })) {
      boundaryChecks.insert(boundaryChecks.end(), previousChecks.begin(), previousChecks.end());
    }
    CloseDisplayCorners(data);
    // Describe a rigid transfer as a continuous ruled surface during its reset/
    // SWAP prefix, followed by the stationary syndrome hold. Unmoved patches
    // retain their own walls and timing. This does not retime physical gates.
    Point displacement{};
    std::array<int, 2> movingLo{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()},
        movingHi{std::numeric_limits<int>::min(), std::numeric_limits<int>::min()};
    bool translation = !transfers.empty();
    if (translation) {
      displacement = {
          transfers.begin()->second.first - transfers.begin()->first.first,
          transfers.begin()->second.second - transfers.begin()->first.second};
      for (const auto& [source, destination] : transfers) {
        translation &=
            (destination.first - source.first == displacement.first &&
             destination.second - source.second == displacement.second);
        movingLo[0] = std::min(movingLo[0], destination.first - 1);
        movingLo[1] = std::min(movingLo[1], destination.second - 1);
        movingHi[0] = std::max(movingHi[0], destination.first + 1);
        movingHi[1] = std::max(movingHi[1], destination.second + 1);
      }
    }
    const auto Moves = [&](const Point& p) {
      return translation && p.first >= movingLo[0] && p.first <= movingHi[0] && p.second >= movingLo[1] &&
          p.second <= movingHi[1];
    };
    double retirement = time;
    for (std::size_t cycle = 0; cycle < stage.circuit.size(); ++cycle) {
      for (const auto& [operation, targets] : stage.circuit[cycle]) {
        if (operation == "MX" || operation == "MY" || operation == "MZ") {
          for (const auto& q : targets) {
            if (previous.contains({q[0], q[1]}) && !outputDisplay.contains({q[0], q[1]}) &&
                !transferred.contains({q[0], q[1]})) {
              retirement = std::max(retirement, time + cycle + 1);
            }
          }
        }
      }
    }
    double interfaceTime = retirement;
    for (const auto& wall : stage.transitions) {
      if (wall.type == 'H' && wall.label == "Y transition" && !wall.vertices.empty()) {
        interfaceTime = std::max(interfaceTime, time + wall.vertices.front()[2]);
      }
    }
    std::map<std::tuple<char, int, int>, std::set<int>> edgeRuns;
    std::map<std::pair<int, int>, std::map<int, char>> exposed;
    for (const auto& [x, y] : data) {
      for (const auto& [dx, dy] : std::array<Point, 4>{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}}) {
        if (data.contains({x + 2 * dx, y + 2 * dy})) {
          continue;
        }
        const int normal = ((dx != 0) ? 0 : 1);
        const int line = ((normal == 0) ? x + dx : y + dy);
        const int along = ((normal == 0) ? y : x);
        char type = 0;
        for (const auto& check : boundaryChecks) {
          // The notch at a moving corner has a weight-three boundary check.
          // Interior weight-four checks must never classify an exposed wall.
          if (check.support.size() < 2 || check.support.size() > 3 || check.ancilla[normal] != line) {
            continue;
          }
          if (std::any_of(
                  check.support.begin(), check.support.end(), [&](const auto& q) { return q[0] == x && q[1] == y; })) {
            // The absent check family is the parity absorbed at this edge.
            type = ((check.pauliType == 'X') ? 'Z' : 'X');
          }
        }
        exposed[{normal, line}][along - 1] = type;
      }
    }
    // Continue an incident boundary type only within the same connected straight
    // perimeter run. A nearby check across a notch or on another wall is irrelevant.
    for (auto& [edge, sites] : exposed) {
      auto begin = sites.begin();
      while (begin != sites.end()) {
        auto end = std::next(begin);
        while (end != sites.end() && end->first == std::prev(end)->first + 2) {
          ++end;
        }
        for (auto site = begin; site != end; ++site) {
          char type = site->second;
          int nearest = std::numeric_limits<int>::max();
          if (!type) {
            for (auto candidate = begin; candidate != end; ++candidate) {
              if (candidate->second && std::abs(candidate->first - site->first) < nearest) {
                nearest = std::abs(candidate->first - site->first);
                type = candidate->second;
              }
            }
          }
          site->second = type;
        }
        begin = end;
      }
      // A deformed corner's weight-three check can displace the typed junction
      // by one data cell. The conceptual domain-wall endpoint defines that
      // corner; omit this microscopic offset just as we omit the missing site.
      for (const auto& wall : cornerWalls) {
        if (wall.type != 'H' || wall.label != "H + deformation") {
          continue;
        }
        for (const auto& vertex : wall.vertices) {
          const int normal = edge.first;
          const int along = 1 - normal;
          if (vertex[normal] != edge.second) {
            continue;
          }
          const int corner = static_cast<int>(vertex[along]);
          const auto at = sites.find(corner);
          const auto before = sites.find(corner - 2);
          const auto after = sites.find(corner + 2);
          if (at != sites.end() && before != sites.end() && after != sites.end() && at->second == before->second &&
              at->second != after->second) {
            at->second = after->second;
          }
        }
      }
      for (const auto& [along, type] : sites) {
        if (type) {
          edgeRuns[{type, edge.first, edge.second}].insert(along);
        }
      }
    }
    std::map<std::tuple<char, int, int, int, int>, std::size_t> nextSheets;
    for (const auto& [key, starts] : edgeRuns) {
      const auto [type, normal, line] = key;
      auto begin = starts.begin();
      while (begin != starts.end()) {
        const int first = *begin;
        int last = first + 2;
        while (++begin != starts.end() && *begin == last) {
          last += 2;
        }
        const Point a = ((normal == 0) ? Point{line, first} : Point{first, line});
        const Point b = ((normal == 0) ? Point{line, last} : Point{last, line});
        const auto sheetKey = std::tuple{type, normal, line, first, last};
        const auto existing = openSheets.find(sheetKey);
        const bool moving = (Moves(a) && Moves(b));
        if (moving) {
          result.push_back(
              {type,
               {{(a.first - displacement.first) / 2.0, (a.second - displacement.second) / 2.0, time},
                {(b.first - displacement.first) / 2.0, (b.second - displacement.second) / 2.0, time},
                {b.first / 2.0, b.second / 2.0, motionEnd},
                {a.first / 2.0, a.second / 2.0, motionEnd}},
               false,
               "Physical transfer"});
        }
        if (existing != openSheets.end() && !moving) {
          auto& vertices = result[existing->second].vertices;
          vertices[2][2] = vertices[3][2] = end;
          nextSheets.emplace(sheetKey, existing->second);
        } else {
          nextSheets.emplace(sheetKey, result.size());
          result.push_back(
              {type,
               {{a.first / 2.0, a.second / 2.0, moving ? motionEnd : interfaceTime},
                {b.first / 2.0, b.second / 2.0, moving ? motionEnd : interfaceTime},
                {b.first / 2.0, b.second / 2.0, end},
                {a.first / 2.0, a.second / 2.0, end}},
               false,
               {}});
        }
      }
    }
    // Prefix readout finishes after the prior stage boundary. Carry retiring
    // walls to that measurement cap, closing the one-cycle gap.
    if (interfaceTime > time) {
      for (const auto& [key, index] : openSheets) {
        if (!nextSheets.contains(key)) {
          auto& vertices = result[index].vertices;
          vertices[2][2] = vertices[3][2] = interfaceTime;
        }
      }
    }
    std::vector<std::array<double, 3>> yWall;
    for (const auto& wall : stage.transitions) {
      if (wall.type != 'H' || wall.label != "Y transition") {
        continue;
      }
      int loX = INT_MAX;
      int loY = INT_MAX;
      int hiX = INT_MIN;
      int hiY = INT_MIN;
      for (const auto& p : wall.vertices) {
        loX = std::min(loX, int(p[0]));
        hiX = std::max(hiX, int(p[0]));
        loY = std::min(loY, int(p[1]));
        hiY = std::max(hiY, int(p[1]));
      }
      const std::array<Point, 4> corners{{{loX, loY}, {hiX, loY}, {hiX, hiY}, {loX, hiY}}};
      std::array<bool, 4> changed{};
      for (std::size_t i = 0; i < 4; ++i) {
        const auto [x, y] = corners[i];
        const auto [xx, yy] = corners[(i + 1) % 4];
        const int normal = ((x == xx) ? 0 : 1);
        const int line = ((normal == 0) ? x : y);
        const double midpoint = ((normal == 0) ? (y + yy) / 2.0 : (x + xx) / 2.0);
        char before = 0;
        char after = 0;
        for (const auto& [key, index] : openSheets) {
          const auto [type, n, l, first, last] = key;
          if (n == normal && l == line && midpoint >= first && midpoint < last) {
            before = type;
          }
        }
        for (const auto& [key, index] : nextSheets) {
          const auto [type, n, l, first, last] = key;
          if (n == normal && l == line && midpoint >= first && midpoint < last) {
            after = type;
          }
        }
        changed[i] = (before && after && before != after);
      }
      // Determine which half exchanges type from the actual incoming/outgoing
      // boundaries, including mirrored/rotated placements of the Y primitive.
      for (std::size_t i = 0; i < 4; ++i) {
        if (changed[(i + 3) % 4] && changed[i]) {
          for (const auto j : {(i + 3) % 4, i, (i + 1) % 4}) {
            yWall.push_back({double(corners[j].first), double(corners[j].second), wall.vertices.front()[2]});
          }
        }
      }
    }
    for (auto defect : stage.transitions) {
      if (defect.type == 'Y' && !defect.temporal) {
        defect.label = "Y transition";
      }
      if (defect.label == "Y transition" && yWall.size() == 3) {
        defect.vertices =
            ((defect.type == 'H') ? yWall : std::vector<std::array<double, 3>>{yWall.front(), yWall.back()});
      }
      for (auto& vertex : defect.vertices) {
        vertex[0] /= 2;
        vertex[1] /= 2;
        vertex[2] += time;
        // The conceptual type exchange is at the stage interface. The actual
        // H gate remains in its original prefix cycle; the half-cycle annotation
        // must not float away from the adjoining boundary sheets.
        if (defect.label == "H + deformation") {
          vertex[2] = time;
        }
      }
      result.push_back(std::move(defect));
    }
    openSheets = std::move(nextSheets);
    // Only data preparation/destruction creates temporal faces. Routine ancilla
    // resets and syndrome measurements must not cap the live quantum volume.
    const std::size_t temporalBegin = result.size();
    for (std::size_t cycle = 0; cycle < stage.circuit.size(); ++cycle) {
      for (const auto& [operation, targets] : stage.circuit[cycle]) {
        if (operation.size() < 2 || (operation[0] != 'R' && operation[0] != 'M')) {
          continue;
        }
        if (operation.back() != 'X' && operation.back() != 'Z') {
          continue;
        }
        std::map<int, std::set<int>> rows;
        for (const auto& q : targets) {
          const Point p{q[0], q[1]};
          if (transferred.contains(p)) {
            continue;
          }
          if (operation[0] == 'R' &&
              std::any_of(stage.transitions.begin(), stage.transitions.end(), [&](const auto& face) {
                if (!face.temporal || face.label != "Mixed-basis Y preparation") {
                  return false;
                }
                double left = std::numeric_limits<double>::max();
                double bottom = std::numeric_limits<double>::max();
                double right = std::numeric_limits<double>::lowest();
                double top = std::numeric_limits<double>::lowest();
                for (const auto& v : face.vertices) {
                  left = std::min(left, v[0]);
                  right = std::max(right, v[0]);
                  bottom = std::min(bottom, v[1]);
                  top = std::max(top, v[1]);
                }
                return q[0] >= left && q[0] <= right && q[1] >= bottom && q[1] <= top;
              })) {
            continue;
          }
          const bool preparation = (operation[0] == 'R' && outputData.contains(p) && !previousDisplay.contains(p));
          const bool readout = (operation[0] == 'M' && previous.contains(p) && !outputDisplay.contains(p));
          if (!preparation && !readout) {
            continue;
          }
          rows[q[1]].insert(q[0]);
        }
        for (const auto& [x, y] : outputDisplay) {
          if (!outputData.contains({x, y}) && !previousDisplay.contains({x, y}) && operation[0] == 'R') {
            int adjacent = 0;
            for (const auto& [dx, dy] : std::array<Point, 4>{{{-2, 0}, {2, 0}, {0, -2}, {0, 2}}}) {
              const auto row = rows.find(y + dy);
              adjacent += (row != rows.end() && row->second.contains(x + dx));
            }
            if (adjacent >= 2) {
              rows[y].insert(x);
            }
          }
        }
        // Join coplanar, same-basis neighboring data cells. This removes the
        // artificial checkerboard outline without bridging a missing site.
        std::map<std::pair<int, int>, std::set<int>> rectangles;
        for (const auto& [y, columns] : rows) {
          auto begin = columns.begin();
          while (begin != columns.end()) {
            const int first = *begin - 1;
            int last = *begin + 1;
            while (++begin != columns.end() && *begin == last + 1) {
              last += 2;
            }
            rectangles[{first, last}].insert(y);
          }
        }
        for (const auto& [span, rows] : rectangles) {
          auto begin = rows.begin();
          while (begin != rows.end()) {
            const double bottom = (*begin - 1) / 2.0;
            int last = *begin + 1;
            while (++begin != rows.end() && *begin == last + 1) {
              last += 2;
            }
            const double left = span.first / 2.0;
            const double right = span.second / 2.0;
            const double top = last / 2.0;
            const double t = time + cycle + ((operation[0] == 'M') ? 1 : 0);
            result.push_back(
                {(operation.back() == 'X') ? 'Z' : 'X',
                 {{left, bottom, t}, {right, bottom, t}, {right, top, t}, {left, top, t}},
                 true,
                 {}});
          }
        }
      }
    }
    if (stage.label.ends_with("Y: mixed-basis readout") && result.size() > temporalBegin) {
      // The mixed physical readout is a microscopic staircase with omitted
      // corner sites. Its conceptual cap is two solid triangles, meeting along
      // the remaining diagonal; measured data cells do not perforate this surface.
      double left = std::numeric_limits<double>::max();
      double bottom = std::numeric_limits<double>::max();
      double right = std::numeric_limits<double>::lowest();
      double top = std::numeric_limits<double>::lowest();
      double t = 0;
      for (std::size_t i = temporalBegin; i < result.size(); ++i) {
        for (const auto& p : result[i].vertices) {
          left = std::min(left, p[0]);
          right = std::max(right, p[0]);
          bottom = std::min(bottom, p[1]);
          top = std::max(top, p[1]);
          t = p[2];
        }
      }
      char bottomType = 0;
      char leftType = 0;
      for (const auto& [key, starts] : edgeRuns) {
        const auto [type, normal, line] = key;
        for (const int start : starts) {
          if (normal == 1 && line == 2 * bottom && start <= left + right && start + 2 > left + right) {
            bottomType = type;
          }
          if (normal == 0 && line == 2 * left && start <= bottom + top && start + 2 > bottom + top) {
            leftType = type;
          }
        }
      }
      if (bottomType && leftType) {
        const std::array<std::array<double, 3>, 4> c{
            {{left, bottom, t}, {right, bottom, t}, {right, top, t}, {left, top, t}}};
        result.resize(temporalBegin);
        result.push_back(
            {bottomType, {c[0], c[1], c[(bottomType == leftType) ? 3 : 2]}, true, "Mixed-basis Y readout"});
        result.push_back(
            {(bottomType == 'X') ? 'Z' : 'X',
             {c[(bottomType == leftType) ? 1 : 0], c[2], c[3]},
             true,
             "Mixed-basis Y readout"});
      }
    }
    previous = outputData;
    previousDisplay = std::move(outputDisplay);
    previousChecks = stage.checks;
    time = end;
  }
  RebuildCircuitSpacetimeTwists(result);
  return result;
}

RotatedSurgeryDetectorModel RotatedSurfaceCode::BuildSurgeryDetectorModel(
    const std::vector<RotatedSurgeryStage>& stages,
    const std::vector<PauliOperator>& initialChecks) {
  RotatedSurgeryDetectorModel result;
  for (const auto& check : initialChecks) {
    auto positive = check;
    positive.first = false;
    result.outputChecks[positive] = {check.first, {}};
  }
  constexpr auto width = stim::MAX_BITWORD_WIDTH;
  std::uint64_t cycleOffset = 0;
  for (const auto& stage : stages) {
    std::vector<QubitCoordinates> untouched;
    for (const auto& [pauli, parity] : result.outputChecks) {
      for (const auto& [coordinate, axis] : pauli.second) {
        untouched.push_back(coordinate);
      }
    }
    auto basis = GetSurgeryFlowBasis(stage.circuit, untouched);
    for (auto& flow : basis) {
      for (auto& [cycle, coordinate] : flow.parity.measurements) {
        cycle += cycleOffset;
      }
    }
    std::vector<RotatedSurgeryFlow> relations;
    for (const auto& [pauli, parity] : result.outputChecks) {
      relations.push_back({pauli, {false, {}}, parity});
    }
    relations.insert(relations.end(), basis.begin(), basis.end());
    std::map<QubitCoordinates, std::size_t> indices;
    std::map<std::pair<std::uint64_t, QubitCoordinates>, std::int32_t> recordIndices;
    for (const auto& relation : relations) {
      for (const auto* pauli : {&relation.input, &relation.output}) {
        for (const auto& [coordinate, axis] : pauli->second) {
          indices.try_emplace(coordinate, 0);
        }
      }
      for (const auto& record : relation.parity.measurements) {
        recordIndices.try_emplace(record, 0);
      }
    }
    std::size_t nextIndex = 0;
    for (auto& [coordinate, id] : indices) {
      id = nextIndex++;
    }
    std::vector<std::pair<std::uint64_t, QubitCoordinates>> records;
    for (auto& [record, id] : recordIndices) {
      id = CheckedIntegerCast<std::int32_t>(records.size(), "surgery detector measurement index");
      records.push_back(record);
    }
    auto Convert = [&](const PauliOperator& pauli) {
      stim::PauliString<width> converted(indices.size());
      converted.sign = pauli.first;
      for (const auto& [coordinate, axis] : pauli.second) {
        if (axis != 'I' && axis != 'X' && axis != 'Y' && axis != 'Z') {
          throw std::invalid_argument("BuildSurgeryDetectorModel: invalid check axis");
        }
        converted.xs[indices.at(coordinate)] = (axis == 'X' || axis == 'Y');
        converted.zs[indices.at(coordinate)] = (axis == 'Z' || axis == 'Y');
      }
      return converted;
    };
    stim::CircuitStats stats;
    stats.num_qubits = CheckedIntegerCast<std::uint32_t>(indices.size(), "surgery detector qubit count");
    stats.num_measurements = records.size();
    stim::CircuitFlowGeneratorSolver<width> algebra(stats);
    algebra.imag_bits.destructive_resize(relations.size() + stage.checks.size());
    for (const auto& relation : relations) {
      auto start = Convert(relation.input);
      start.sign ^= relation.parity.negative;
      std::vector<std::int32_t> measured;
      for (const auto& record : relation.parity.measurements) {
        measured.push_back(recordIndices.at(record));
      }
      std::sort(measured.begin(), measured.end());
      algebra.table.push_back({start, Convert(relation.output), measured, {}});
    }
    const auto missing = std::numeric_limits<std::size_t>::max();
    const auto columns = 4 * indices.size();
    std::vector<std::size_t> pivots(columns, missing);
    std::vector<std::size_t> candidates;
    auto Bit = [&](const auto& flow, const std::size_t column) {
      const auto& pauli = ((column < 2 * indices.size()) ? flow.output : flow.input);
      const auto offset = column % (2 * indices.size());
      return (offset % 2 == 0) ? bool(pauli.xs[offset / 2]) : bool(pauli.zs[offset / 2]);
    };
    for (std::size_t row = 0; row < algebra.table.size(); ++row) {
      bool independent = false;
      for (std::size_t column = 0; column < columns; ++column) {
        if (!Bit(algebra.table[row], column)) {
          continue;
        }
        if (pivots[column] == missing) {
          pivots[column] = row;
          independent = true;
          break;
        }
        algebra.mult_row_into(pivots[column], row);
      }
      if (!independent && !algebra.table[row].measurements.empty()) {
        candidates.push_back(row);
      }
    }
    auto SymmetricDifferenceSize = [](const auto& first, const auto& second) {
      std::vector<std::int32_t> combined;
      std::set_symmetric_difference(
          first.begin(), first.end(), second.begin(), second.end(), std::back_inserter(combined));
      return combined.size();
    };
    // Echelon rows span the correct detector space but can be long. Shorten
    // representatives before choosing an independent basis so the matching
    // decoder does not receive arbitrary elimination combinations.
    bool shortened = true;
    while (shortened) {
      shortened = false;
      for (const auto row : candidates) {
        for (const auto other : candidates) {
          if (row == other) {
            continue;
          }
          const auto size = SymmetricDifferenceSize(algebra.table[row].measurements, algebra.table[other].measurements);
          if (size > 0 && size < algebra.table[row].measurements.size()) {
            algebra.mult_row_into(other, row);
            shortened = true;
          }
        }
      }
    }
    std::sort(candidates.begin(), candidates.end(), [&](const auto a, const auto b) {
      const auto& first = algebra.table[a].measurements;
      const auto& second = algebra.table[b].measurements;
      return (first.size() != second.size()) ? first.size() < second.size() : first < second;
    });
    auto Parity = [&](const auto& row) {
      RotatedMeasurementParity converted;
      converted.negative = (bool(row.input.sign) != bool(row.output.sign));
      for (const auto record : row.measurements) {
        converted.measurements.push_back(records.at(static_cast<std::size_t>(record)));
      }
      return converted;
    };
    std::map<std::int32_t, std::set<std::int32_t>> emitted;
    for (const auto row : candidates) {
      std::set<std::int32_t> reduced(algebra.table[row].measurements.begin(), algebra.table[row].measurements.end());
      while (!reduced.empty()) {
        const auto pivot = *reduced.begin();
        const auto found = emitted.find(pivot);
        if (found == emitted.end()) {
          emitted.emplace(pivot, reduced);
          result.detectors.push_back(Parity(algebra.table[row]));
          break;
        }
        std::set<std::int32_t> combined;
        std::set_symmetric_difference(
            reduced.begin(),
            reduced.end(),
            found->second.begin(),
            found->second.end(),
            std::inserter(combined, combined.end()));
        reduced = std::move(combined);
      }
    }
    std::vector<std::pair<PauliOperator, PauliOperator>> outputQueries;
    for (const auto& check : stage.checks) {
      PauliOperator output{false, {}};
      for (const auto& coordinate : check.support) {
        output.second.emplace(coordinate, check.pauliType);
      }
      outputQueries.emplace_back(PauliOperator{false, {}}, std::move(output));
    }
    const auto localParities = GetSurgeryParitiesFromBasis(basis, outputQueries);
    result.outputChecks.clear();
    for (std::size_t i = 0; i < outputQueries.size(); ++i) {
      const auto& output = outputQueries[i].second;
      // Prefer a reference within this physical stage. Reducing it with earlier
      // closed detectors can replace a recent syndrome by its initial value,
      // creating long temporal error strings that span multiple rounds.
      if (localParities[i]) {
        result.outputChecks.emplace(output, *localParities[i]);
        continue;
      }
      // An untouched neighboring patch has no preparation flow. Its existing
      // check reference is propagated by the full input/output elimination.
      const auto target = algebra.table.size();
      algebra.table.push_back({stim::PauliString<width>(indices.size()), Convert(output), {}, {}});
      for (std::size_t column = 0; column < columns; ++column) {
        if (!Bit(algebra.table[target], column)) {
          continue;
        }
        if (pivots[column] == missing) {
          throw std::invalid_argument("BuildSurgeryDetectorModel: output check has no physical flow");
        }
        algebra.mult_row_into(pivots[column], target);
      }
      result.outputChecks.emplace(std::move(output), Parity(algebra.table[target]));
    }
    cycleOffset += stage.circuit.size();
  }
  return result;
}

std::vector<RotatedSurgeryFlow> RotatedSurfaceCode::GetSurgeryFlowBasis(
    const CircuitLayout& circuit,
    const std::vector<QubitCoordinates>& untouched) {
  std::map<QubitCoordinates, std::size_t> indices;
  std::vector<std::pair<std::uint64_t, QubitCoordinates>> measurements;
  const std::map<std::string, std::string> operations{{"I", "I"},      {"X", "X"},          {"Y", "Y"},
                                                      {"Z", "Z"},      {"H", "H"},          {"S", "S"},
                                                      {"St", "S_DAG"}, {"SqrtX", "SQRT_X"}, {"SqrtXt", "SQRT_X_DAG"},
                                                      {"RX", "RX"},    {"RY", "RY"},        {"RZ", "R"},
                                                      {"MX", "MX"},    {"MY", "MY"},        {"MZ", "M"},
                                                      {"CNOT", "CX"},  {"CX", "CX"},        {"CY", "CY"},
                                                      {"CZ", "CZ"},    {"XCY", "XCY"},      {"SWAP", "SWAP"}};
  for (const auto& layer : circuit) {
    std::set<QubitCoordinates> occupied;
    for (const auto& [operation, targets] : layer) {
      if (!operations.contains(operation) || (TWO_QUBIT_OPERATIONS.contains(operation) && targets.size() % 2 != 0)) {
        throw std::invalid_argument("GetSurgeryMeasurementParity: unsupported physical instruction");
      }
      for (const auto& target : targets) {
        if (!occupied.insert(target).second) {
          throw std::invalid_argument("GetSurgeryMeasurementParity: conflicting physical layer");
        }
        indices.try_emplace(target, 0);
      }
    }
  }
  for (const auto& coordinate : untouched) {
    indices.try_emplace(coordinate, 0);
  }
  std::size_t index = 0;
  for (auto& [coordinate, id] : indices) {
    id = index++;
  }

  std::ostringstream text;
  if (!indices.empty()) {
    text << "I " << indices.size() - 1 << '\n';
  }
  for (std::size_t cycle = 0; cycle < circuit.size(); ++cycle) {
    for (const auto& [operation, targets] : circuit[cycle]) {
      if (targets.empty()) {
        continue;
      }
      text << operations.at(operation);
      for (const auto& target : targets) {
        text << ' ' << indices.at(target);
        if (operation[0] == 'M') {
          measurements.emplace_back(cycle, target);
        }
      }
      text << '\n';
    }
  }
  constexpr auto width = stim::MAX_BITWORD_WIDTH;
  const stim::Circuit physical(text.str());
  auto basis = stim::circuit_flow_generators<width>(physical);
  std::vector<RotatedSurgeryFlow> result;
  for (auto& flow : basis) {
    flow.input.ensure_num_qubits(indices.size(), 1);
    flow.output.ensure_num_qubits(indices.size(), 1);
    RotatedSurgeryFlow converted;
    for (const auto& [coordinate, id] : indices) {
      const auto Letter = [](const auto& pauli, const std::size_t qubit) {
        return pauli.xs[qubit] ? (pauli.zs[qubit] ? 'Y' : 'X') : (pauli.zs[qubit] ? 'Z' : 'I');
      };
      const char start = Letter(flow.input, id);
      const char end = Letter(flow.output, id);
      if (start != 'I') {
        converted.input.second.emplace(coordinate, start);
      }
      if (end != 'I') {
        converted.output.second.emplace(coordinate, end);
      }
    }
    converted.parity.negative = (bool(flow.input.sign) != bool(flow.output.sign));
    for (const auto record : flow.measurements) {
      converted.parity.measurements.push_back(measurements.at(static_cast<std::size_t>(record)));
    }
    result.push_back(std::move(converted));
  }
  return result;
}

RotatedMeasurementParity RotatedSurfaceCode::GetSurgeryMeasurementParity(
    const CircuitLayout& circuit,
    const PauliOperator& input,
    const PauliOperator& output) {
  std::vector<QubitCoordinates> untouched;
  for (const auto* pauli : {&input, &output}) {
    for (const auto& [coordinate, axis] : pauli->second) {
      untouched.push_back(coordinate);
    }
  }
  const auto result = GetSurgeryParitiesFromBasis(GetSurgeryFlowBasis(circuit, untouched), {{input, output}});
  if (!result.front()) {
    throw std::invalid_argument("GetSurgeryMeasurementParity: requested Pauli flow does not exist");
  }
  return *result.front();
}

std::vector<std::optional<RotatedMeasurementParity>> RotatedSurfaceCode::GetSurgeryParitiesFromBasis(
    const std::vector<RotatedSurgeryFlow>& basis,
    const std::vector<std::pair<PauliOperator, PauliOperator>>& queries) {
  if (queries.empty()) {
    return {};
  }
  std::map<QubitCoordinates, std::size_t> indices;
  std::map<std::pair<std::uint64_t, QubitCoordinates>, std::int32_t> recordIndices;
  for (const auto& [input, output] : queries) {
    for (const auto* pauli : {&input, &output}) {
      for (const auto& [coordinate, axis] : pauli->second) {
        if (axis != 'I' && axis != 'X' && axis != 'Y' && axis != 'Z') {
          throw std::invalid_argument("GetSurgeryMeasurementParity: invalid Pauli axis");
        }
        indices.try_emplace(coordinate, 0);
      }
    }
  }
  for (const auto& flow : basis) {
    for (const auto* pauli : {&flow.input, &flow.output}) {
      for (const auto& [coordinate, axis] : pauli->second) {
        indices.try_emplace(coordinate, 0);
      }
    }
    for (const auto& record : flow.parity.measurements) {
      recordIndices.try_emplace(record, 0);
    }
  }
  std::size_t index = 0;
  for (auto& [coordinate, id] : indices) {
    id = index++;
  }
  std::vector<std::pair<std::uint64_t, QubitCoordinates>> measurements;
  for (auto& [record, id] : recordIndices) {
    id = CheckedIntegerCast<std::int32_t>(measurements.size(), "surgery measurement index");
    measurements.push_back(record);
  }
  constexpr auto width = stim::MAX_BITWORD_WIDTH;
  auto Convert = [&](const PauliOperator& pauli) {
    stim::PauliString<width> result(indices.size());
    result.sign = pauli.first;
    for (const auto& [coordinate, axis] : pauli.second) {
      result.xs[indices.at(coordinate)] = (axis == 'X' || axis == 'Y');
      result.zs[indices.at(coordinate)] = (axis == 'Z' || axis == 'Y');
    }
    return result;
  };
  stim::CircuitStats stats;
  stats.num_qubits = indices.size();
  stats.num_measurements = measurements.size();
  stim::CircuitFlowGeneratorSolver<width> algebra(stats);
  algebra.imag_bits.destructive_resize(basis.size() + 1);
  for (const auto& flow : basis) {
    auto start = Convert(flow.input);
    start.sign ^= flow.parity.negative;
    std::vector<std::int32_t> records;
    for (const auto& record : flow.parity.measurements) {
      records.push_back(recordIndices.at(record));
    }
    std::sort(records.begin(), records.end());
    algebra.table.push_back({start, Convert(flow.output), records, {}});
  }
  const auto columns = 4 * indices.size();
  auto Bit = [&](const auto& flow, const std::size_t column) {
    const auto& pauli = ((column < 2 * indices.size()) ? flow.input : flow.output);
    const auto offset = column % (2 * indices.size());
    return (offset % 2 == 0) ? bool(pauli.xs[offset / 2]) : bool(pauli.zs[offset / 2]);
  };
  const auto missing = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> pivots(columns, missing);
  for (std::size_t row = 0; row < algebra.table.size(); ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      if (!Bit(algebra.table[row], column)) {
        continue;
      }
      if (pivots[column] == missing) {
        pivots[column] = row;
        break;
      }
      algebra.mult_row_into(pivots[column], row);
    }
  }
  std::vector<std::optional<RotatedMeasurementParity>> results;
  results.reserve(queries.size());
  // Reduce only the appended query row. The basis rows and pivots are immutable
  // across queries, preserving the same signed result as independent solves.
  for (const auto& [input, output] : queries) {
    const auto target = algebra.table.size();
    algebra.table.push_back({Convert(input), Convert(output), {}, {}});
    bool exists = true;
    for (std::size_t column = 0; column < columns; ++column) {
      if (!Bit(algebra.table[target], column)) {
        continue;
      }
      if (pivots[column] == missing) {
        exists = false;
        break;
      }
      algebra.mult_row_into(pivots[column], target);
    }
    if (exists) {
      const auto& reduced = algebra.table[target];
      RotatedMeasurementParity result;
      result.negative = (bool(reduced.input.sign) != bool(reduced.output.sign));
      for (const auto record : reduced.measurements) {
        result.measurements.push_back(measurements.at(static_cast<std::size_t>(record)));
      }
      results.emplace_back(std::move(result));
    } else {
      results.emplace_back(std::nullopt);
    }
    algebra.table.pop_back();
  }
  return results;
}

const RotatedPatchGeometry& RotatedSurfaceCode::GetPatchGeometry(const std::size_t logicalBlockId) const {
  const auto patchIt = patchGeometries.find(logicalBlockId);
  if (patchIt == patchGeometries.end()) {
    throw std::out_of_range("RotatedSurfaceCode::GetPatchGeometry: unknown logical block");
  }
  return patchIt->second;
}

const std::vector<RotatedStabilizerSpec>& RotatedSurfaceCode::GetStabilizerSpecs(
    const std::size_t logicalBlockId) const {
  const auto stabilizerIt = stabilizerSpecsByBlock.find(logicalBlockId);
  if (stabilizerIt == stabilizerSpecsByBlock.end()) {
    throw std::out_of_range("RotatedSurfaceCode::GetStabilizerSpecs: unknown logical block");
  }
  return stabilizerIt->second;
}

void RotatedSurfaceCode::BuildPatches() {
  patchGeometries.clear();
  stabilizerSpecsByBlock.clear();
  if (!surgeryInputPatches.empty()) {
    for (const auto& q : logicalQubits) {
      const auto block = logicalQubitID.at(q);
      const auto& input = surgeryInputPatches.at(block);
      RotatedPatchGeometry patch;
      patch.dataQubits = input.data;
      const auto origin = (block + 1) * (2 * distance + 2) + 1;
      for (const auto& site : input.data) {
        if (site[1] == origin) {
          patch.logicalXRepresentative.push_back(site);
        }
        if (site[0] == origin) {
          patch.logicalZRepresentative.push_back(site);
        }
      }
      for (const auto& check : input.checks) {
        patch.syndromeQubits.push_back(check.ancilla);
      }
      patchGeometries.emplace(block, std::move(patch));
      stabilizerSpecsByBlock.emplace(block, input.checks);
    }
    return;
  }
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    RotatedPatchGeometry patchGeometry = BuildPatchGeometry(blockId);
    stabilizerSpecsByBlock[blockId] = BuildStabilizerSpecs(patchGeometry);
    patchGeometries.emplace(blockId, std::move(patchGeometry));
  }
}

RotatedPatchGeometry RotatedSurfaceCode::BuildPatchGeometry(const std::size_t logicalBlockId) const {
  const std::uint16_t blockCoordinate =
      CheckedIntegerCast<std::uint16_t>(logicalBlockId, "RotatedSurfaceCode::BuildPatchGeometry logical block id");
  RotatedPatchGeometry patchGeometry;

  patchGeometry.dataQubits.reserve(distance * distance);
  for (std::size_t row = 0; row < distance; ++row) {
    for (std::size_t col = 0; col < distance; ++col) {
      QubitCoordinates dataQubit = {
          static_cast<std::uint16_t>(col), static_cast<std::uint16_t>(row), blockCoordinate, 0};
      patchGeometry.dataQubits.push_back(dataQubit);
      if (row == distance / 2) {
        patchGeometry.logicalXRepresentative.push_back(dataQubit);
      }
      if (col == distance / 2) {
        patchGeometry.logicalZRepresentative.push_back(dataQubit);
      }
    }
  }

  patchGeometry.syndromeQubits.reserve((distance * distance) - 1U);
  const auto AppendSyndromeQubit = [&patchGeometry, blockCoordinate](const std::size_t x, const std::size_t y) {
    patchGeometry.syndromeQubits.push_back(
        {static_cast<std::uint16_t>(x), static_cast<std::uint16_t>(y), blockCoordinate, 1});
  };
  for (std::size_t row = 0; row < distance - 1; ++row) {
    for (std::size_t col = 0; col < distance - 1; ++col) {
      AppendSyndromeQubit((2 * col) + 1, (2 * row) + 1);
    }
  }
  for (std::size_t col = 1; col < distance - 1; col += 2) {
    AppendSyndromeQubit((2 * col) + 1, 0);
  }
  for (std::size_t col = 0; col < distance - 1; col += 2) {
    AppendSyndromeQubit((2 * col) + 1, 2 * (distance - 1));
  }
  for (std::size_t row = 0; row < distance - 1; row += 2) {
    AppendSyndromeQubit(0, (2 * row) + 1);
  }
  for (std::size_t row = 1; row < distance - 1; row += 2) {
    AppendSyndromeQubit(2 * (distance - 1), (2 * row) + 1);
  }
  return patchGeometry;
}

std::vector<RotatedStabilizerSpec> RotatedSurfaceCode::BuildStabilizerSpecs(
    const RotatedPatchGeometry& patchGeometry) const {
  std::vector<RotatedStabilizerSpec> specs;
  specs.reserve(patchGeometry.syndromeQubits.size());
  std::size_t stabilizerId = 0;
  const auto AppendSpec = [&specs, &patchGeometry, &stabilizerId, this](
                              const char pauliType,
                              const std::vector<std::pair<std::size_t, std::size_t>>& supportCells,
                              const std::vector<std::size_t>& scheduleOrder) {
    if (supportCells.size() != scheduleOrder.size()) {
      throw std::invalid_argument("RotatedSurfaceCode::BuildStabilizerSpecs: support/schedule size mismatch.");
    }
    RotatedStabilizerSpec spec;
    spec.stabilizerId = stabilizerId;
    spec.pauliType = pauliType;
    spec.ancilla = patchGeometry.syndromeQubits.at(stabilizerId);
    for (std::size_t supportIndex = 0; supportIndex < supportCells.size(); ++supportIndex) {
      const auto& [supportRow, supportCol] = supportCells[supportIndex];
      const std::size_t dataIndex = (supportRow * distance) + supportCol;
      spec.support.push_back(patchGeometry.dataQubits.at(dataIndex));
      spec.scheduleOrder.push_back(scheduleOrder[supportIndex]);
    }
    specs.push_back(std::move(spec));
    ++stabilizerId;
  };

  // Interior support is listed northwest (NW), northeast (NE), southwest (SW), southeast (SE). scheduleOrder stores
  // the CNOT layer assigned to each entry, so Z executes SE, SW, NE, NW while X executes SE, NE, SW, NW. These mirrored
  // N/Z paths orient propagated ancilla hooks toward the compatible rough/smooth boundary.
  for (std::size_t row = 0; row < distance - 1; ++row) {
    for (std::size_t col = 0; col < distance - 1; ++col) {
      AppendSpec(
          ((row + col) % 2 == 0) ? 'Z' : 'X',
          {{row, col}, {row, col + 1}, {row + 1, col}, {row + 1, col + 1}},
          ((row + col) % 2 == 0) ? std::vector<std::size_t>{3, 2, 1, 0} : std::vector<std::size_t>{3, 1, 2, 0});
    }
  }
  // The top/bottom boundaries contain Z checks and the left/right boundaries contain X checks.
  // Each weight-two check keeps the two layers it would occupy in the adjacent interior pattern:
  // top/left use layers 0-1, while bottom/right use layers 2-3.
  for (std::size_t col = 1; col < distance - 1; col += 2) {
    AppendSpec('Z', {{0, col}, {0, col + 1}}, {1, 0});
  }
  for (std::size_t col = 0; col < distance - 1; col += 2) {
    AppendSpec('Z', {{distance - 1, col}, {distance - 1, col + 1}}, {3, 2});
  }
  for (std::size_t row = 0; row < distance - 1; row += 2) {
    AppendSpec('X', {{row, 0}, {row + 1, 0}}, {1, 0});
  }
  for (std::size_t row = 1; row < distance - 1; row += 2) {
    AppendSpec('X', {{row, distance - 1}, {row + 1, distance - 1}}, {3, 2});
  }
  if (stabilizerId != patchGeometry.syndromeQubits.size()) {
    throw std::runtime_error("RotatedSurfaceCode::BuildStabilizerSpecs: stabilizer/syndrome count mismatch.");
  }
  return specs;
}

const std::vector<QubitCoordinates>& RotatedSurfaceCode::GetDataQubits(const std::size_t logicalBlockId) const {
  return GetPatchGeometry(logicalBlockId).dataQubits;
}

std::vector<QubitCoordinates> RotatedSurfaceCode::GetLogicalRepresentative(
    const std::size_t logicalBlockId,
    const char axis) const {
  const RotatedPatchGeometry& patchGeometry = GetPatchGeometry(logicalBlockId);
  if (axis == 'X') {
    return patchGeometry.logicalXRepresentative;
  }
  if (axis == 'Z') {
    return patchGeometry.logicalZRepresentative;
  }
  return patchGeometry.logicalXRepresentative;
}

PauliOperator RotatedSurfaceCode::BuildLogicalPauliOperator(const std::size_t logicalBlockId, const char axis) const {
  if (axis != 'X' && axis != 'Y' && axis != 'Z') {
    throw std::invalid_argument("RotatedSurfaceCode::BuildLogicalPauliOperator: unsupported Pauli axis");
  }
  if (axis == 'Y') {
    return MultiplyPauliOperators(
        BuildLogicalPauliOperator(logicalBlockId, 'Z'), BuildLogicalPauliOperator(logicalBlockId, 'X'));
  }
  PauliOperator blockPauli{false, {}};
  for (const QubitCoordinates& supportQubit : GetLogicalRepresentative(logicalBlockId, axis)) {
    blockPauli.second[supportQubit] = axis;
  }
  return blockPauli;
}

void RotatedSurfaceCode::ApplyLogicalPauliOperation(Simulator& state, const std::size_t logicalBlockId, const char axis)
    const {
  InstructionCycle correctionCycle;
  for (const auto& [qubit, letter] : BuildLogicalPauliOperator(logicalBlockId, axis).second) {
    correctionCycle[std::string(1, letter)].push_back(qubit);
  }
  if (!correctionCycle.empty()) {
    state().Evolve(CircuitLayout{correctionCycle});
  }
}

std::int8_t RotatedSurfaceCode::MeasureLogicalPauliSign(
    Simulator& state,
    const std::size_t logicalBlockId,
    const PauliOperator& pauli) const {
  const RotatedPatchGeometry& patchGeometry = GetPatchGeometry(logicalBlockId);
  if (patchGeometry.syndromeQubits.empty()) {
    throw std::runtime_error("RotatedSurfaceCode::MeasureLogicalPauliSign: no syndrome ancilla available");
  }
  const QubitCoordinates& ancilla = patchGeometry.syndromeQubits.front();

  CircuitLayout measurementCircuit;
  measurementCircuit.push_back({{"RZ", {ancilla}}});

  InstructionCycle yPreBasisCycle;
  InstructionCycle xAndYPreBasisCycle;
  for (const auto& [qubit, letter] : pauli.second) {
    if (letter == 'Y') {
      yPreBasisCycle["St"].push_back(qubit);
    }
    if (letter == 'X' || letter == 'Y') {
      xAndYPreBasisCycle["H"].push_back(qubit);
    }
  }
  if (!yPreBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(yPreBasisCycle));
  }
  if (!xAndYPreBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(xAndYPreBasisCycle));
  }

  for (const auto& [qubit, letter] : pauli.second) {
    (void)(letter);
    InstructionCycle parityCycle;
    parityCycle["CNOT"].push_back(qubit);
    parityCycle["CNOT"].push_back(ancilla);
    measurementCircuit.push_back(std::move(parityCycle));
  }

  InstructionCycle xAndYPostBasisCycle;
  InstructionCycle yPostBasisCycle;
  for (const auto& [qubit, letter] : pauli.second) {
    if (letter == 'X' || letter == 'Y') {
      xAndYPostBasisCycle["H"].push_back(qubit);
    }
    if (letter == 'Y') {
      yPostBasisCycle["S"].push_back(qubit);
    }
  }
  if (!xAndYPostBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(xAndYPostBasisCycle));
  }
  if (!yPostBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(yPostBasisCycle));
  }

  measurementCircuit.push_back({{"MZ", {ancilla}}});
  state().Evolve(measurementCircuit);

  const auto& measurementRegister = state().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    throw std::runtime_error("RotatedSurfaceCode::MeasureLogicalPauliSign: measurement register is empty");
  }
  const auto latestMeasurementIt = measurementRegister.rbegin()->second.find(ancilla);
  if (latestMeasurementIt == measurementRegister.rbegin()->second.end()) {
    throw std::runtime_error("RotatedSurfaceCode::MeasureLogicalPauliSign: missing ancilla measurement");
  }

  std::int8_t sign = RotatedMeasurementSign(latestMeasurementIt->second);
  if (pauli.first) {
    sign = static_cast<std::int8_t>(-sign);
  }
  return sign;
}

CircuitLayout RotatedSurfaceCode::BuildSyndromeMeasurementCircuit(
    const std::size_t logicalBlockId,
    std::size_t rounds,
    const bool registerDetectors) {
  if (rounds == 0) {
    rounds = 1;
  }
  const auto& specs = GetStabilizerSpecs(logicalBlockId);
  CircuitLayout syndromeCircuit;
  syndromeCircuit.reserve(rounds * ROTATED_MEMORY_ROUND_CYCLES);
  for (std::size_t round = 0; round < rounds; ++round) {
    syndromeCircuit.emplace_back();
    for (const RotatedStabilizerSpec& spec : specs) {
      syndromeCircuit.back()["RZ"].push_back(spec.ancilla);
    }

    syndromeCircuit.emplace_back();
    for (const RotatedStabilizerSpec& spec : specs) {
      if (spec.pauliType == 'X') {
        syndromeCircuit.back()["H"].push_back(spec.ancilla);
      }
    }

    constexpr std::size_t rotatedSyndromeCnotCycles = 4;
    for (std::size_t scheduleIndex = 0; scheduleIndex < rotatedSyndromeCnotCycles; ++scheduleIndex) {
      syndromeCircuit.emplace_back();
      for (const RotatedStabilizerSpec& spec : specs) {
        for (std::size_t supportIndex = 0; supportIndex < spec.support.size(); ++supportIndex) {
          if (spec.scheduleOrder[supportIndex] != scheduleIndex) {
            continue;
          }
          if (spec.pauliType == 'X') {
            syndromeCircuit.back()["CNOT"].push_back(spec.ancilla);
            syndromeCircuit.back()["CNOT"].push_back(spec.support[supportIndex]);
          } else {
            syndromeCircuit.back()["CNOT"].push_back(spec.support[supportIndex]);
            syndromeCircuit.back()["CNOT"].push_back(spec.ancilla);
          }
        }
      }
    }

    syndromeCircuit.emplace_back();
    for (const RotatedStabilizerSpec& spec : specs) {
      if (spec.pauliType == 'X') {
        syndromeCircuit.back()["H"].push_back(spec.ancilla);
      }
    }

    syndromeCircuit.emplace_back();
    for (const RotatedStabilizerSpec& spec : specs) {
      syndromeCircuit.back()["MZ"].push_back(spec.ancilla);
      if (!registerDetectors) {
        continue;
      }
      RotatedMeasurementRecord record;
      record.logicalBlockId = logicalBlockId;
      record.stabilizerId = spec.stabilizerId;
      record.roundIndex = round;
      record.ancilla = spec.ancilla;
      record.predictedSign = spec.expectedSign;
      record.detectorIdentity.family = ((spec.pauliType == 'X') ? DetectorFamily::X_CHECK : DetectorFamily::Z_CHECK);
      record.detectorIdentity[spec.ancilla] = {static_cast<std::uint64_t>(record.roundIndex)};
      measurementRecords.push_back(record);
      detectors.push_back(record.detectorIdentity);
    }
  }
  return syndromeCircuit;
}

CircuitLayout RotatedSurfaceCode::EncodeReset(
    const std::string& resetOperation,
    const std::size_t logicalBlockId,
    const Noise& noise) {
  CircuitLayout resetCircuit(1);
  resetCircuit.back()[resetOperation] = GetDataQubits(logicalBlockId);
  AppendRotatedCircuitLayouts(
      resetCircuit, BuildSyndromeMeasurementCircuit(logicalBlockId, GetRotatedRoundCount(noise, distance), true));
  return resetCircuit;
}

CircuitLayout RotatedSurfaceCode::EncodeMeasurement(
    const std::string& measurementOperation,
    const std::size_t logicalBlockId) const {
  const char axis = (measurementOperation.empty() ? 'Z' : measurementOperation.back());
  CircuitLayout measurementCircuit(1);
  const PauliOperator readoutPauli = BuildLogicalPauliOperator(logicalBlockId, axis);
  for (const auto& [qubit, letter] : readoutPauli.second) {
    measurementCircuit.back()["M" + std::string(1, letter)].push_back(qubit);
  }
  return measurementCircuit;
}

std::vector<CircuitLayout> RotatedSurfaceCode::EncodeLogicalOperation(
    const std::string& logicalOperation,
    const std::vector<QubitCoordinates>& logicalOperationQubits,
    const int logicalCycleIndex,
    const Noise& noise) {
  std::vector<CircuitLayout> encodedOperationCircuits;
  std::vector<std::size_t> blockIds;
  blockIds.reserve(logicalOperationQubits.size());
  for (const QubitCoordinates& logicalQubit : logicalOperationQubits) {
    blockIds.push_back(logicalQubitID.at(logicalQubit));
  }

  if (logicalOperation.empty()) {
    return encodedOperationCircuits;
  }
  if (logicalOperation[0] == 'M') {
    for (const std::size_t blockId : blockIds) {
      encodedOperationCircuits.push_back(EncodeMeasurement(logicalOperation, blockId));
    }
    return encodedOperationCircuits;
  }
  if (logicalOperation[0] == 'R') {
    for (const std::size_t blockId : blockIds) {
      encodedOperationCircuits.push_back(EncodeReset(logicalOperation, blockId, noise));
    }
    return encodedOperationCircuits;
  }
  if (logicalOperation == "I") {
    for (const std::size_t blockId : blockIds) {
      CircuitLayout idle;
      if (logicalCycleIndex > 0) {
        idle = BuildSyndromeMeasurementCircuit(blockId, GetRotatedRoundCount(noise, distance), true);
      }
      encodedOperationCircuits.push_back(std::move(idle));
    }
    return encodedOperationCircuits;
  }
  throw std::invalid_argument("RotatedSurfaceCode::EncodeLogicalOperation: unsupported operation: " + logicalOperation);
}

CircuitLayout RotatedSurfaceCode::BuildLogicalReadoutCircuit(const QubitCoordinates& logicalQubit, const char axis)
    const {
  const std::size_t blockId = logicalQubitID.at(logicalQubit);
  CircuitLayout readoutCircuit(1);
  const PauliOperator readoutPauli = BuildLogicalPauliOperator(blockId, axis);
  for (const auto& [qubit, letter] : readoutPauli.second) {
    const std::string measurementOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter);
    readoutCircuit.back()[measurementOperation].push_back(qubit);
  }
  return readoutCircuit;
}

void RotatedSurfaceCode::EncodeCircuit(Noise& noise) {
  detectorIdentitiesAssigned = false;
  measurementRecords.clear();
  decodedShotRecordCycles.clear();
  detectors.clear();
  cleanDetectorBaselineByInitKey.clear();
  encodedCircuit.clear();
  encodedIdealObservableCircuits.clear();
  fidelityReadoutPaulis.clear();
  BuildPatches();

  if (!surgeryStages.empty()) {
    encodedCircuit.resize(logicalCircuit.size());
    for (auto& batch : encodedCircuit) {
      batch.emplace_back();
    }
    for (const auto& stage : surgeryStages) {
      auto& layout = encodedCircuit.at(stage.logicalCycle).front();
      layout.insert(layout.end(), stage.circuit.begin(), stage.circuit.end());
    }
    for (const auto& parity : surgeryDetectorModel.detectors) {
      Detector detector;
      for (const auto& [cycle, q] : parity.measurements) {
        detector[q].push_back(cycle);
      }
      detectors.push_back(std::move(detector));
    }
    std::uint64_t terminalCycle = 0;
    for (const auto& stage : surgeryStages) {
      terminalCycle += stage.circuit.size();
    }
    for (const auto& [pauli, parity] : surgeryDetectorModel.outputChecks) {
      Detector terminal;
      for (const auto& [site, axis] : pauli.second) {
        terminal[site] = {terminalCycle};
      }
      detectors.push_back(std::move(terminal));
    }
    for (const auto& [initialization, observables] : circuitConfigurations) {
      for (const auto& [observable, id] : observables) {
        (void)id;
        if (!noisyObservables) {
          std::vector<CircuitLayout> terminalRounds;
          for (const auto& patch : surgeryInputPatches) {
            terminalRounds.push_back(patch.circuit);
          }
          encodedIdealObservableCircuits.emplace(
              std::pair{initialization, observable},
              std::vector<std::vector<CircuitLayout>>{{ConstructInterleavedCircuit(terminalRounds)}});
        }
        if (observable.second.empty()) {
          for (const auto& q : logicalQubits) {
            const auto prepared = initialization.find(q);
            const char axis = ((prepared == initialization.end()) ? 'Z' : prepared->second.first);
            fidelityReadoutPaulis[initialization][q] = surgeryFidelityImages.at({q, axis});
          }
        }
      }
    }
    return;
  }

  QubitSet encodedQubits;
  for (const auto& [blockId, patchGeometry] : patchGeometries) {
    (void)(blockId);
    encodedQubits.insert(patchGeometry.dataQubits.begin(), patchGeometry.dataQubits.end());
    encodedQubits.insert(patchGeometry.syndromeQubits.begin(), patchGeometry.syndromeQubits.end());
  }

  int logicalCycleIndex = (noisyInitalization ? 0 : 1);
  for (const InstructionCycle& logicalInstructionCycle : logicalCircuit) {
    encodedCircuit.emplace_back();
    for (const auto& [logicalOperation, logicalOperationQubits] : logicalInstructionCycle) {
      const std::vector<CircuitLayout> operationCircuits =
          EncodeLogicalOperation(logicalOperation, logicalOperationQubits, logicalCycleIndex, noise);
      for (const CircuitLayout& operationCircuit : operationCircuits) {
        encodedCircuit.back().push_back(operationCircuit);
        const auto operationQubits = GetQubitCoordinates(operationCircuit);
        encodedQubits.insert(operationQubits.begin(), operationQubits.end());
      }
    }
    ++logicalCycleIndex;
  }

  encodedQubitCount = encodedQubits.size();
  if (encodedQubitCount == 0) {
    const std::uint64_t qubitsPerBlock = (2ULL * distance * distance) - 1ULL;
    encodedQubitCount = logicalQubits.size() * qubitsPerBlock;
  }

  if (!noisyObservables) {
    CircuitLayout bodyLogical = logicalCircuit;
    if (noisyInitalization && !bodyLogical.empty()) {
      bodyLogical.erase(bodyLogical.begin());
    }
    const bool isIdleLogicalCircuit =
        std::all_of(bodyLogical.begin(), bodyLogical.end(), [](const InstructionCycle& instructionCycle) {
          return std::all_of(instructionCycle.begin(), instructionCycle.end(), [](const auto& operation) {
            return operation.first == "I";
          });
        });
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      for (const auto& [observable, circuitId] : observableConfigs) {
        (void)(circuitId);
        const std::pair<PauliEigenstate, PauliOperator> observableKey = {initialization, observable};
        if (encodedIdealObservableCircuits.contains(observableKey)) {
          continue;
        }

        CircuitLayout observableLayout;
        if (observable.second.empty()) {
          // Nontrivial bodies use propagated Pauli readout in the surgery path.
          // This branch is exclusively the unchanged ideal idle-memory readout.
          for (const QubitCoordinates& logicalQubit : logicalQubits) {
            char axis = 'Z';
            const auto initIt = initialization.find(logicalQubit);
            if (initIt != initialization.end()) {
              axis = initIt->second.first;
            }
            fidelityReadoutPaulis[initialization][logicalQubit] =
                BuildLogicalPauliOperator(logicalQubitID.at(logicalQubit), axis);
            AppendRotatedCircuitLayouts(observableLayout, BuildLogicalReadoutCircuit(logicalQubit, axis));
          }
        } else if (isIdleLogicalCircuit) {
          for (const QubitCoordinates& logicalQubit : logicalQubits) {
            AppendRotatedCircuitLayouts(
                observableLayout, BuildSyndromeMeasurementCircuit(logicalQubitID.at(logicalQubit), 1, false));
          }
        }
        encodedIdealObservableCircuits.emplace(
            observableKey, std::vector<std::vector<CircuitLayout>>{{observableLayout}});
      }
    }
  }
}

EncodingRunResult RotatedSurfaceCode::Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier) {
  const Noise* previousActiveDecodeNoise = activeDecodeNoise;
  activeDecodeNoise = &noise;
  try {
    auto results = ErrorCorrectionCodeBase::Run(noise, decoding, simulatorIdentifier);
    activeDecodeNoise = previousActiveDecodeNoise;
    return results;
  } catch (...) {
    activeDecodeNoise = previousActiveDecodeNoise;
    throw;
  }
}

CircuitExecutionTrace RotatedSurfaceCode::TraceFaultConfiguration(
    const std::string& circuitConfig,
    const SampledFaultConfiguration& faults,
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> seed) {
  const Noise* previousActiveDecodeNoise = activeDecodeNoise;
  activeDecodeNoise = &noise;
  try {
    auto trace = ErrorCorrectionCodeBase::TraceFaultConfiguration(
        circuitConfig, faults, noise, decoding, simulatorIdentifier, seed);
    activeDecodeNoise = previousActiveDecodeNoise;
    return trace;
  } catch (...) {
    activeDecodeNoise = previousActiveDecodeNoise;
    throw;
  }
}

CircuitDiagramDescription RotatedSurfaceCode::DescribeCircuit(
    const std::string& circuitConfig,
    Noise& noise,
    const std::string& simulatorIdentifier) const {
  auto description = EncodingBase::DescribeCircuit(circuitConfig, noise, simulatorIdentifier);
  if (!surgeryStages.empty()) {
    description.spacetimeDefects = DescribeSurgerySpacetime(
        surgeryStages, noisyInitalization ? std::vector<RotatedSurgeryStage>{} : surgeryInputPatches);
    std::uint64_t depth = 0;
    std::uint64_t serialDepth = 0;
    std::uint64_t volume = 0;
    std::uint64_t serialVolume = 0;
    std::uint64_t peak = 0;
    std::uint64_t rounds = 0;
    std::set<QubitCoordinates> footprint;
    for (const auto& stage : surgeryStages) {
      std::set<QubitCoordinates> live(stage.data.begin(), stage.data.end());
      for (const auto& check : stage.checks) {
        live.insert(check.ancilla);
      }
      for (const auto& layer : stage.circuit) {
        bool checksMeasured = false;
        for (const auto& [operation, targets] : layer) {
          live.insert(targets.begin(), targets.end());
          if (!operation.empty() && operation[0] == 'M') {
            for (const auto& check : stage.checks) {
              checksMeasured |= (std::find(targets.begin(), targets.end(), check.ancilla) != targets.end());
            }
          }
        }
        rounds += checksMeasured;
      }
      footprint.insert(live.begin(), live.end());
      peak = std::max(peak, static_cast<std::uint64_t>(live.size()));
      depth += stage.circuit.size();
      serialDepth += stage.circuit.size() + stage.serialIdleCycles;
      volume += live.size() * stage.circuit.size();
      serialVolume += live.size() * (stage.circuit.size() + stage.serialIdleCycles);
    }
    auto& notes = description.spacetimeNotes;
    notes.push_back("Compiled schedule (d=" + std::to_string(distance) + ")");
    notes.push_back("Physical depth: " + std::to_string(depth) + " cycles");
    notes.push_back(
        "Peak occupied sites: " + std::to_string(peak) + "; layout sites: " + std::to_string(footprint.size()));
    notes.push_back("Syndrome-readout layers: " + std::to_string(rounds));
    notes.push_back("Occupied qubit-cycles: " + std::to_string(volume));
    notes.push_back("Serial idle-check baseline:");
    notes.push_back(std::to_string(serialDepth) + " cycles; " + std::to_string(serialVolume) + " qubit-cycles");
    notes.push_back("Disjoint checks overlap; required holds unchanged.");
    notes.push_back("Count: stage-live sites x its full duration.");
    notes.push_back("This is not conceptual patch-round volume.");
    notes.push_back("Patch map (physical x,y centers):");
    for (std::size_t cell = 0; cell < surgeryInputPatches.size(); ++cell) {
      const auto& data = surgeryInputPatches[cell].data;
      double x = 0;
      double y = 0;
      for (const auto& q : data) {
        x += q[0];
        y += q[1];
      }
      std::ostringstream line;
      line << "Logical " << cell << ": (" << x / (2 * data.size()) << ", " << y / (2 * data.size()) << ")";
      notes.push_back(line.str());
    }
    notes.push_back("Classical output-frame dependencies:");
    for (std::size_t block = 0; block < logicalQubits.size(); ++block) {
      for (const char axis : {'X', 'Z'}) {
        const auto& parity = surgeryByproducts.at(BuildLogicalPauliOperator(block, axis));
        std::ostringstream line;
        line << "L" << block << ' ' << axis << ": ";
        if (parity.measurements.empty()) {
          line << "fixed sign " << (parity.negative ? '-' : '+');
        } else {
          const auto bounds = std::minmax_element(parity.measurements.begin(), parity.measurements.end());
          line << "XOR " << parity.measurements.size() << " records, cycles " << bounds.first->first << ".."
               << bounds.second->first;
          if (parity.negative) {
            line << ", inverted";
          }
        }
        notes.push_back(line.str());
      }
    }
    notes.push_back("Parity products update readout signs, not extra gates.");
  }
  for (const auto& qubit : description.wires) {
    if (!surgeryStages.empty() && qubit.size() == 2) {
      description.positions[qubit] = {qubit[0] / 2.0, qubit[1] / 2.0};
      for (const auto& [block, patch] : patchGeometries) {
        if (std::find(patch.dataQubits.begin(), patch.dataQubits.end(), qubit) != patch.dataQubits.end()) {
          description.recoveryWires.push_back(qubit);
        }
      }
      continue;
    }
    if (qubit.size() != 4) {
      continue;
    }
    const double scale = ((qubit[3] == 0) ? 1.0 : 0.5);
    double x = qubit[0] * scale;
    double y = qubit[1] * scale;
    if (qubit[3] != 0) {
      // Boundary identifiers use unsigned edge coordinates; display the checks outside the patch.
      if (x == 0) {
        x -= 0.5;
      } else if (x == distance - 1) {
        x += 0.5;
      }
      if (y == 0) {
        y -= 0.5;
      } else if (y == distance - 1) {
        y += 0.5;
      }
    }
    description.positions[qubit] = {x + qubit[2] * (distance + 2.0), y};
    if (qubit[3] == 0) {
      description.recoveryWires.push_back(qubit);
    }
  }
  for (const auto& [block, specs] : stabilizerSpecsByBlock) {
    (void)block;
    for (const auto& spec : specs) {
      CircuitTopologyRegion region{spec.support, {spec.ancilla}, spec.pauliType};
      // Scheduling order is not polygon order; sort around the true support centroid.
      std::pair<double, double> center{};
      for (const auto& q : region.boundary) {
        const auto xy = description.positions.at(q);
        center.first += xy.first / region.boundary.size();
        center.second += xy.second / region.boundary.size();
      }
      std::sort(region.boundary.begin(), region.boundary.end(), [&](const auto& a, const auto& b) {
        const auto p = description.positions.at(a);
        const auto q = description.positions.at(b);
        return std::atan2(p.second - center.second, p.first - center.first) <
            std::atan2(q.second - center.second, q.first - center.first);
      });
      description.topologyRegions.push_back(std::move(region));
    }
  }
  for (const auto& [initialization, observables] : circuitConfigurations) {
    for (const auto& [observable, identifier] : observables) {
      if (identifier == circuitConfig) {
        DescribeExperimentSpacetime(description, initialization, observable);
        return description;
      }
    }
  }
  return description;
}

void RotatedSurfaceCode::DescribeExperimentSpacetime(
    CircuitDiagramDescription& description,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) const {
  description.spacetimeCodeDistance = distance;
  description.spacetimeReferenceRoundCycles = static_cast<double>(ROTATED_MEMORY_ROUND_CYCLES);
  description.spacetimeNotes.push_back(
      "Display units: x/d, y/d; time/(8d physical cycles). One reference memory round = 8 cycles.");
  const double preparation = (noisyInitalization ? 0 : description.preparation.size());
  double body = 0;
  for (const auto& batch : description.batches) {
    body += MaxDepth(batch);
  }
  const double readout = (noisyObservables ? 0 : description.readout.size());
  description.spacetimeNotes.push_back(
      "Ideal endpoint heights use preparation/readout definition layers, not fault-tolerant syndrome repetitions: "
      "preparation=" +
      std::to_string(static_cast<std::size_t>(preparation)) +
      ", readout=" + std::to_string(static_cast<std::size_t>(readout)) + ".");
  std::vector<RotatedSurgeryStage> patches = surgeryInputPatches;
  if (patches.empty()) {
    // Idle-memory coordinates are not the surgery grid. Convert only this
    // disposable description, leaving stored gates, qubit identifiers and caches alone.
    for (std::size_t block = 0; block < logicalQubits.size(); ++block) {
      RotatedSurgeryStage patch;
      const auto Convert = [&](const auto& q) {
        const auto xy = description.positions.at(q);
        return QubitCoordinates{
            CheckedIntegerCast<std::uint16_t>(std::llround(2 * xy.first + 2), "spacetime x"),
            CheckedIntegerCast<std::uint16_t>(std::llround(2 * xy.second + 2), "spacetime y")};
      };
      for (const auto& q : patchGeometries.at(block).dataQubits) {
        patch.data.push_back(Convert(q));
      }
      for (const auto& spec : stabilizerSpecsByBlock.at(block)) {
        auto check = spec;
        check.support.clear();
        for (const auto& q : spec.support) {
          check.support.push_back(Convert(q));
        }
        double x = 0;
        double y = 0;
        for (const auto& q : check.support) {
          x += double(q[0]) / check.support.size();
          y += double(q[1]) / check.support.size();
        }
        if (check.support.size() == 2) {
          const double left = 2 * block * (distance + 2) + 2;
          if (check.support[0][0] == check.support[1][0]) {
            x += ((x == left) ? -1 : 1);
          } else {
            y += ((y == 2) ? -1 : 1);
          }
        }
        check.ancilla = {static_cast<std::uint16_t>(x), static_cast<std::uint16_t>(y)};
        patch.checks.push_back(std::move(check));
      }
      patches.push_back(std::move(patch));
    }
  }
  const auto AppendInterval =
      [&](const std::vector<RotatedSurgeryStage>& geometry, double start, double duration, bool ideal) {
        if (duration <= 0) {
          return;
        }
        RotatedSurgeryStage stage;
        for (const auto& patch : geometry) {
          stage.data.insert(stage.data.end(), patch.data.begin(), patch.data.end());
          stage.checks.insert(stage.checks.end(), patch.checks.begin(), patch.checks.end());
        }
        stage.circuit.resize(static_cast<std::size_t>(duration));
        auto faces = DescribeSurgerySpacetime({stage}, geometry);
        for (auto& face : faces) {
          face.ideal = ideal;
          for (auto& vertex : face.vertices) {
            vertex[2] += start;
          }
          description.spacetimeDefects.push_back(std::move(face));
        }
      };
  if (surgeryStages.empty()) {
    description.spacetimeDefects.clear();
  } else {
    for (auto& face : description.spacetimeDefects) {
      for (auto& vertex : face.vertices) {
        vertex[2] += preparation;
      }
    }
  }
  AppendInterval(patches, 0, preparation, true);
  if (surgeryStages.empty()) {
    AppendInterval(patches, preparation, body, false);
  }
  const auto output = (surgeryStages.empty() ? patches : std::vector<RotatedSurgeryStage>{surgeryStages.back()});
  AppendInterval(output, preparation + body, readout, true);

  const auto Cap = [&](std::size_t block, char axis, bool positive, double time, bool ideal, const std::string& label) {
    const auto& data = patches.at(block).data;
    double left = std::numeric_limits<double>::max();
    double bottom = left;
    double right = -left;
    double top = -left;
    for (const auto& q : data) {
      left = std::min(left, (q[0] - 1.0) / 2);
      right = std::max(right, (q[0] + 1.0) / 2);
      bottom = std::min(bottom, (q[1] - 1.0) / 2);
      top = std::max(top, (q[1] + 1.0) / 2);
    }
    const std::string annotation = label + " L" + std::to_string(block) + " " +
        ((label.starts_with("Joint") || label.starts_with("Fidelity")) ? ""
             : positive                                                ? "+"
                                                                       : "-") +
        axis;
    if (axis == 'Y' && ideal) {
      // A Y endpoint pairs opposite corners, unlike the adjacent pairs of
      // X/Z readout. Show its topology inside the existing ideal interval: an
      // H half-sheet joins one diagonal; the mixed cap joins the other. This is
      // an ideal projector schematic with no additional noisy surgery schedule.
      const bool initial = (time == 0);
      const double inner = (initial ? preparation : preparation + body);
      const double middle = (time + inner) / 2;
      char bottomType = 'X';
      for (const auto& face : description.spacetimeDefects) {
        if (face.ideal && (face.type == 'X' || face.type == 'Z') && !face.temporal &&
            std::all_of(face.vertices.begin(), face.vertices.end(), [&](const auto& p) {
              return p[1] == bottom && p[0] >= left && p[0] <= right && p[2] >= std::min(time, inner) &&
                  p[2] <= std::max(time, inner);
            })) {
          bottomType = face.type;
        }
      }
      std::vector<CircuitSpacetimeDefect> split;
      for (auto& face : description.spacetimeDefects) {
        if (!face.ideal || face.temporal || (face.type != 'X' && face.type != 'Z')) {
          continue;
        }
        const bool selected =
            (std::all_of(
                 face.vertices.begin(),
                 face.vertices.end(),
                 [&](const auto& p) {
                   return p[0] >= left && p[0] <= right && p[1] >= bottom && p[1] <= top &&
                       p[2] >= std::min(time, inner) && p[2] <= std::max(time, inner);
                 }) &&
             (std::all_of(face.vertices.begin(), face.vertices.end(), [&](const auto& p) { return p[0] == right; }) ||
              std::all_of(face.vertices.begin(), face.vertices.end(), [&](const auto& p) { return p[1] == top; })));
        if (!selected) {
          continue;
        }
        auto outer = face;
        outer.type = ((face.type == 'X') ? 'Z' : 'X');
        for (auto& p : face.vertices) {
          if (p[2] == time) {
            p[2] = middle;
          }
        }
        for (auto& p : outer.vertices) {
          if (p[2] == inner) {
            p[2] = middle;
          }
        }
        split.push_back(std::move(outer));
      }
      description.spacetimeDefects.insert(description.spacetimeDefects.end(), split.begin(), split.end());
      description.spacetimeDefects.push_back(
          {'H', {{right, bottom, middle}, {right, top, middle}, {left, top, middle}}, false, annotation, true});
      description.spacetimeDefects.push_back(
          {'Y', {{right, bottom, middle}, {left, top, middle}}, false, "Y transition", true});
      description.spacetimeDefects.push_back(
          {bottomType, {{left, bottom, time}, {right, bottom, time}, {right, top, time}}, true, annotation, true});
      description.spacetimeDefects.push_back(
          {(bottomType == 'X') ? 'Z' : 'X',
           {{left, bottom, time}, {right, top, time}, {left, top, time}},
           true,
           annotation,
           true});
      description.spacetimeNotes.push_back(
          annotation +
          ": ideal diagonal-pairing topology within the existing ideal interval, not extra physical surgery.");
      return;
    }
    // X preparation/readout absorbs Z detection parity, and vice versa.
    description.spacetimeDefects.push_back(
        {(axis == 'X')       ? 'Z'
             : (axis == 'Z') ? 'X'
                             : axis,
         {{left, bottom, time}, {right, bottom, time}, {right, top, time}, {left, top, time}},
         true,
         annotation,
         ideal});
  };
  for (std::size_t block = 0; block < logicalQubits.size(); ++block) {
    const auto& q = logicalQubits[block];
    const auto it = initialization.find(q);
    const char axis = ((it == initialization.end()) ? 'Z' : it->second.first);
    const bool positive = (it == initialization.end() || it->second.second);
    description.spacetimeNotes.push_back("Initial L" + std::to_string(block) + " " + (positive ? "+" : "-") + axis);
    if (!noisyInitalization || surgeryStages.empty()) {
      Cap(block, axis, positive, 0, !noisyInitalization, "Preparation");
    }
  }
  if (!noisyObservables) {
    if (!observable.second.empty()) {
      description.spacetimeNotes.push_back(std::string("Observable product sign: ") + (observable.first ? "-" : "+"));
      for (const auto& [q, axis] : observable.second) {
        if (axis == 'I') {
          continue;
        }
        Cap(logicalQubitID.at(q),
            axis,
            !observable.first,
            preparation + body + readout,
            true,
            (observable.second.size() > 1) ? "Joint Pauli observation factor" : "Observation");
      }
    } else {
      // A survival probability can be a joint projector onto an entangled state.
      // Do not misrepresent its generators as independent local Y measurements.
      std::map<std::size_t, std::set<char>> axes;
      for (const auto& [q, pauli] : fidelityReadoutPaulis.at(initialization)) {
        std::string note = "Fidelity projector generator";
        for (std::size_t block = 0; block < logicalQubits.size(); ++block) {
          const auto Anti = [&](char axis) {
            bool parity = false;
            for (const auto& [site, p] : BuildLogicalPauliOperator(block, axis).second) {
              const auto found = pauli.second.find(site);
              if (found != pauli.second.end() && found->second != p) {
                parity = !parity;
              }
            }
            return parity;
          };
          const bool x = Anti('Z');
          const bool z = Anti('X');
          if (x || z) {
            const char axis = (x ? (z ? 'Y' : 'X') : 'Z');
            axes[block].insert(axis);
            note += " L" + std::to_string(block) + axis;
          }
        }
        const auto initial = initialization.find(q);
        const bool negative = (pauli.first != (initial != initialization.end() && !initial->second.second));
        description.spacetimeNotes.push_back(note + (negative ? " (-)" : " (+)"));
      }
      for (const auto& [block, types] : axes) {
        Cap(block,
            (types.size() == 1) ? *types.begin() : 'P',
            true,
            preparation + body + readout,
            true,
            "Fidelity projector");
      }
    }
  } else if (surgeryStages.empty() && !logicalCircuit.empty()) {
    for (const auto& [operation, targets] : logicalCircuit.back()) {
      if (operation == "MX" || operation == "MY" || operation == "MZ") {
        for (const auto& q : targets) {
          Cap(logicalQubitID.at(q), operation.back(), true, body, false, "Physical readout");
        }
      }
    }
  }
  if (surgeryStages.empty()) {
    for (auto& face : description.spacetimeDefects) {
      for (auto& vertex : face.vertices) {
        vertex[0] -= 1;
        vertex[1] -= 1;
      }
    }
  }
  RebuildCircuitSpacetimeTwists(description.spacetimeDefects);
}

Simulator RotatedSurfaceCode::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  BuildPatches();
  const std::uint64_t qubitsPerBlock = (2ULL * distance * distance) - 1ULL;
  const std::uint64_t numEncodedQubits = std::max(encodedQubitCount, logicalQubits.size() * qubitsPerBlock);
  Simulator encodedState(
      simulatorIdentifier, numEncodedQubits, std::mt19937(RotatedInitializationSeed(initializationState, distance)));
  if (preparationRecord) {
    encodedState().SetExecutionRecord(preparationRecord);
  }
  encodedState().BeginConditionedMeasurements(std::vector<std::int8_t>(2 * numEncodedQubits, 1));
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = initializationState.find(logicalQubit);
    if (initIt != initializationState.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }
    const char resetAxis = ((axis == 'Y') ? 'Z' : axis);
    const bool resetPlusEigen = ((axis == 'Y') ? true : plusEigen);
    const std::string label = (resetPlusEigen ? std::string("+") : std::string("-")) + std::string(1, resetAxis);
    const std::string resetOperation = INITIALIZATION_OPERATIONS.at(label);
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    CircuitLayout resetCircuit(1);
    resetCircuit.back()[resetOperation] = GetDataQubits(blockId);
    encodedState().Evolve(resetCircuit);
    CircuitLayout idealProjectionRound = BuildSyndromeMeasurementCircuit(blockId, 1, false);
    encodedState().Evolve(idealProjectionRound);
    const std::int8_t expectedSign = (plusEigen ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1));
    const PauliOperator logicalPauli = BuildLogicalPauliOperator(blockId, axis);
    if (axis == 'Y') {
      const std::int8_t measuredSign = MeasureLogicalPauliSign(encodedState, blockId, logicalPauli);
      if (measuredSign != expectedSign) {
        ApplyLogicalPauliOperation(encodedState, blockId, 'X');
      }
      continue;
    }
    const double preparedSign = encodedState().PeekPauliExpectation(logicalPauli);
    if (std::abs(preparedSign) >= 1.0 - DETERMINISTIC_EXPECTATION_TOLERANCE &&
        ((preparedSign > 0.0) ? 1 : -1) != expectedSign) {
      const char correctionAxis = ((axis == 'X') ? 'Z' : 'X');
      ApplyLogicalPauliOperation(encodedState, blockId, correctionAxis);
    }
  }
  (void)encodedState().EndConditionedMeasurements();
  AdvanceRotatedSimulatorCycleIndexPastMeasurements(encodedState);
  return encodedState;
}

std::int8_t RotatedSurfaceCode::ReadSurgeryParity(
    const Simulator& state,
    const RotatedMeasurementParity& parity,
    const PauliEigenstate& initialization,
    AffineBit* expression) const {
  std::int8_t result = (parity.negative ? -1 : 1);
  if (expression) {
    *expression = {parity.negative, {}};
  }
  if (parity.measurements.empty()) {
    return result;
  }
  if (!surgeryMeasurementAnchor) {
    throw std::logic_error("Surface surgery has measurement parities but no measurement schedule");
  }
  const auto& anchor = *surgeryMeasurementAnchor;
  std::size_t skip = 0;
  if (!noisyInitalization) {
    const auto* reference = GetDetectorReferenceState(initialization);
    if (reference == nullptr) {
      throw std::runtime_error("Surface surgery is missing its ideal preparation reference");
    }
    for (const auto& [cycle, measurements] : (*reference)().GetMeasurementRegister()) {
      skip += measurements.contains(anchor.second);
    }
  }
  const auto& registerData = state().GetMeasurementRegister();
  std::optional<std::uint64_t> offset;
  for (const auto& [cycle, measurements] : registerData) {
    if (!measurements.contains(anchor.second)) {
      continue;
    }
    if (skip > 0) {
      --skip;
      continue;
    }
    if (cycle < anchor.first) {
      throw std::runtime_error("Surface surgery measurement precedes its compiled location");
    }
    offset = cycle - anchor.first;
    break;
  }
  if (!offset) {
    throw std::runtime_error("Surface surgery body measurement anchor is absent");
  }
  for (const auto& [cycle, q] : parity.measurements) {
    const auto found = registerData.find(*offset + cycle);
    if (found == registerData.end() || !found->second.contains(q)) {
      throw std::runtime_error("Surface surgery required measurement is absent");
    }
    result *= RotatedMeasurementSign(found->second.at(q));
    if (expression) {
      *expression ^= static_cast<const StabilizerState&>(state()).RegisteredSymbolicOutcome(*offset + cycle, q);
    }
  }
  return result;
}

std::vector<RotatedRecordCycles> RotatedSurfaceCode::MatchSyndromeMeasurementCycles(
    const Simulator& state,
    const PauliEigenstate* referenceInitialization) const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  std::unordered_map<QubitCoordinates, std::vector<std::uint64_t>, ProjectHash<QubitCoordinates>> cyclesByAncilla;
  for (const auto& [cycleIndex, measurementRound] : measurementRegister) {
    for (const auto& [measuredQubit, sign] : measurementRound) {
      (void)(sign);
      cyclesByAncilla[measuredQubit].push_back(cycleIndex);
    }
  }
  for (auto& [ancilla, cycles] : cyclesByAncilla) {
    (void)(ancilla);
    std::sort(cycles.begin(), cycles.end());
  }

  RotatedSurfaceCode* mutableThis = const_cast<RotatedSurfaceCode*>(this);
  std::unordered_map<QubitCoordinates, std::size_t, ProjectHash<QubitCoordinates>> recordCountByAncilla;
  for (const RotatedMeasurementRecord& record : measurementRecords) {
    ++recordCountByAncilla[record.ancilla];
  }

  std::unordered_map<QubitCoordinates, std::size_t, ProjectHash<QubitCoordinates>> initializationCycleCountByAncilla;
  if (!noisyInitalization && referenceInitialization != nullptr) {
    const auto* idealState = GetDetectorReferenceState(*referenceInitialization);
    if (idealState != nullptr) {
      for (const auto& [cycleIndex, measurementRound] : (*idealState)().GetMeasurementRegister()) {
        (void)(cycleIndex);
        for (const auto& [measuredQubit, sign] : measurementRound) {
          (void)(sign);
          if (cyclesByAncilla.contains(measuredQubit)) {
            ++initializationCycleCountByAncilla[measuredQubit];
          }
        }
      }
    }
  }

  std::unordered_map<QubitCoordinates, std::size_t, ProjectHash<QubitCoordinates>> nextCycleByAncilla;
  if (!detectorIdentitiesAssigned) {
    mutableThis->detectors.clear();
  }
  std::unordered_map<std::string, std::size_t> maxRoundByStabilizer;
  for (const RotatedMeasurementRecord& record : measurementRecords) {
    const std::string recordKey = std::to_string(record.logicalBlockId) + ":" + std::to_string(record.stabilizerId);
    maxRoundByStabilizer[recordKey] = std::max(maxRoundByStabilizer[recordKey], record.roundIndex);
  }
  std::vector<RotatedRecordCycles> matchedCycles(measurementRecords.size());
  for (std::size_t recordIndex = 0; recordIndex < measurementRecords.size(); ++recordIndex) {
    RotatedMeasurementRecord& record = mutableThis->measurementRecords[recordIndex];
    const auto cyclesIt = cyclesByAncilla.find(record.ancilla);
    if (cyclesIt == cyclesByAncilla.end() || cyclesIt->second.empty()) {
      if (!detectorIdentitiesAssigned) {
        record.detectorIdentity.clear();
      }
      continue;
    }
    const std::vector<std::uint64_t>& cycles = cyclesIt->second;
    const std::size_t recordCount = recordCountByAncilla[record.ancilla];
    const std::size_t preBodyCycleCount =
        ((referenceInitialization != nullptr) ? initializationCycleCountByAncilla[record.ancilla]
                                              : ((cycles.size() > recordCount) ? cycles.size() - recordCount : 0));
    std::size_t& nextCycleIndex = nextCycleByAncilla[record.ancilla];
    const std::size_t cycleIndex = preBodyCycleCount + nextCycleIndex;
    if (cycleIndex < cycles.size()) {
      matchedCycles[recordIndex].measurement = cycles[cycleIndex];
      if (cycleIndex > 0) {
        matchedCycles[recordIndex].previous = cycles[cycleIndex - 1];
      }
      if (!detectorIdentitiesAssigned) {
        record.detectorIdentity.clear();
        record.detectorIdentity[record.ancilla] = {static_cast<std::uint64_t>(record.roundIndex)};
        mutableThis->detectors.push_back(record.detectorIdentity);
      }
      ++nextCycleIndex;
    } else if (!detectorIdentitiesAssigned) {
      record.detectorIdentity.clear();
    }
  }
  if (!detectorIdentitiesAssigned) {
    for (const RotatedMeasurementRecord& record : measurementRecords) {
      const std::string recordKey = std::to_string(record.logicalBlockId) + ":" + std::to_string(record.stabilizerId);
      const auto maxRoundIt = maxRoundByStabilizer.find(recordKey);
      if (maxRoundIt == maxRoundByStabilizer.end() || record.roundIndex != maxRoundIt->second) {
        continue;
      }
      Detector terminalDetector;
      terminalDetector.family = record.detectorIdentity.family;
      terminalDetector[record.ancilla] = {static_cast<std::uint64_t>(record.roundIndex + 1)};
      mutableThis->detectors.push_back(std::move(terminalDetector));
    }
  }
  mutableThis->detectorIdentitiesAssigned = true;
  return matchedCycles;
}

std::int8_t RotatedSurfaceCode::ReadSyndromeSign(
    const Simulator& state,
    const RotatedMeasurementRecord& record,
    const std::optional<std::uint64_t> cycle) const {
  if (!cycle) {
    return record.predictedSign;
  }
  const auto& measurementRegister = state().GetMeasurementRegister();
  const auto cycleIt = measurementRegister.find(*cycle);
  if (cycleIt == measurementRegister.end()) {
    return record.predictedSign;
  }
  const auto outcomeIt = cycleIt->second.find(record.ancilla);
  if (outcomeIt == cycleIt->second.end()) {
    return record.predictedSign;
  }
  return RotatedMeasurementSign(outcomeIt->second);
}

std::int8_t RotatedSurfaceCode::ReadTerminalSyndromeSign(const Simulator& state, const RotatedStabilizerSpec& spec)
    const {
  PauliOperator stabilizer{false, {}};
  for (const QubitCoordinates& dataQubit : spec.support) {
    stabilizer.second[dataQubit] = spec.pauliType;
  }
  const double expectation = state().PeekPauliExpectation(stabilizer);
  return (expectation < 0.0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1);
}

std::vector<Detector> RotatedSurfaceCode::ExtractDetectorFlips(const Simulator& state) const {
  return ExtractDetectorFlipsForInitialization(state, nullptr);
}

void RotatedSurfaceCode::CompleteCircuitTrace(CircuitExecutionTrace& trace) const {
  if (!surgeryStages.empty()) {
    std::map<std::string, std::uint64_t> cycles;
    for (std::size_t index = 0; index < surgeryDetectorModel.detectors.size(); ++index) {
      std::uint64_t cycle = 0;
      for (const auto& [local, site] : surgeryDetectorModel.detectors[index].measurements) {
        cycle = std::max(cycle, local);
      }
      cycles.emplace(FaultOutcomeDetectorKey(detectors.at(index)), trace.execution.firstCycle + cycle);
    }
    for (std::size_t index = surgeryDetectorModel.detectors.size(); index < detectors.size(); ++index) {
      cycles.emplace(FaultOutcomeDetectorKey(detectors[index]), trace.execution.endCycle);
    }
    for (auto& [decoder, diagnostic] : trace.decoders) {
      diagnostic.executionCycles.resize(diagnostic.detectors.size());
      for (std::size_t row = 0; row < diagnostic.detectors.size(); ++row) {
        const auto found = cycles.find(FaultOutcomeDetectorKey(diagnostic.detectors[row]));
        if (found != cycles.end()) {
          diagnostic.executionCycles[row] = found->second;
        }
      }
    }
    return;
  }
  for (auto& [decoder, diagnostic] : trace.decoders) {
    (void)decoder;
    diagnostic.executionCycles.resize(diagnostic.detectors.size());
    for (std::size_t row = 0; row < diagnostic.detectors.size(); ++row) {
      const auto& detector = diagnostic.detectors[row];
      for (std::size_t index = 0; index < measurementRecords.size() && index < decodedShotRecordCycles.size();
           ++index) {
        if (measurementRecords[index].detectorIdentity == detector && decodedShotRecordCycles[index].measurement) {
          diagnostic.executionCycles[row] = decodedShotRecordCycles[index].measurement;
        }
      }
      if (diagnostic.executionCycles[row]) {
        continue;
      }
      std::set<QubitCoordinates> terminalAncillas;
      for (auto record = measurementRecords.rbegin(); record != measurementRecords.rend(); ++record) {
        if (!terminalAncillas.insert(record->ancilla).second) {
          continue;
        }
        Detector terminal;
        terminal.family = record->detectorIdentity.family;
        terminal[record->ancilla] = {record->roundIndex + 1};
        if (terminal == detector) {
          diagnostic.executionCycles[row] = trace.execution.endCycle;
        }
      }
    }
  }
}

std::vector<Detector> RotatedSurfaceCode::ExtractDetectorFlipsForInitialization(
    const Simulator& state,
    const PauliEigenstate* referenceInitialization,
    std::vector<RotatedRecordCycles>* matchedCycles) const {
  if (!surgeryStages.empty()) {
    if (referenceInitialization == nullptr) {
      throw std::invalid_argument("Surface surgery detector extraction requires its preparation key");
    }
    std::vector<Detector> result;
    std::size_t index = 0;
    for (const auto& parity : surgeryDetectorModel.detectors) {
      if (ReadSurgeryParity(state, parity, *referenceInitialization) < 0) {
        result.push_back(detectors.at(index));
      }
      ++index;
    }
    for (const auto& [check, parity] : surgeryDetectorModel.outputChecks) {
      const auto sign = ReadSurgeryParity(state, parity, *referenceInitialization);
      const double expectation = state().PeekPauliExpectation(check);
      if (std::abs(expectation) < 1.0 - DETERMINISTIC_EXPECTATION_TOLERANCE) {
        throw std::runtime_error("Surface surgery terminal check was not projected before decoding");
      }
      if (((expectation < 0) ? -1 : 1) != sign) {
        result.push_back(detectors.at(index));
      }
      ++index;
    }
    return result;
  }
  std::vector<RotatedRecordCycles> recordCycles = MatchSyndromeMeasurementCycles(state, referenceInitialization);
  std::vector<Detector> flippedDetectors;
  std::unordered_map<std::string, std::int8_t> previousSyndromeSigns;
  std::unordered_map<std::string, const RotatedMeasurementRecord*> lastRecordByStabilizer;
  for (std::size_t recordIndex = 0; recordIndex < measurementRecords.size(); ++recordIndex) {
    const RotatedMeasurementRecord& record = measurementRecords[recordIndex];
    if (record.detectorIdentity.empty()) {
      continue;
    }
    const RotatedRecordCycles& cycles = recordCycles[recordIndex];
    const std::int8_t measuredSign = ReadSyndromeSign(state, record, cycles.measurement);
    const std::string recordKey = std::to_string(record.logicalBlockId) + ":" + std::to_string(record.stabilizerId);
    const auto previousIt = previousSyndromeSigns.find(recordKey);
    std::int8_t referenceSign = record.predictedSign;
    if (previousIt != previousSyndromeSigns.end()) {
      referenceSign = previousIt->second;
    } else if (cycles.previous) {
      referenceSign = ReadSyndromeSign(state, record, cycles.previous);
    }
    if (measuredSign != referenceSign) {
      flippedDetectors.push_back(record.detectorIdentity);
    }
    previousSyndromeSigns[recordKey] = measuredSign;
    lastRecordByStabilizer[recordKey] = &record;
  }
  for (const auto& [recordKey, record] : lastRecordByStabilizer) {
    const auto specsIt = stabilizerSpecsByBlock.find(record->logicalBlockId);
    if (specsIt == stabilizerSpecsByBlock.end()) {
      continue;
    }
    const auto& specs = specsIt->second;
    if (record->stabilizerId >= specs.size()) {
      continue;
    }
    const std::int8_t terminalSign = ReadTerminalSyndromeSign(state, specs[record->stabilizerId]);
    const auto previousIt = previousSyndromeSigns.find(recordKey);
    const std::int8_t referenceSign =
        ((previousIt != previousSyndromeSigns.end()) ? previousIt->second : record->predictedSign);
    if (terminalSign != referenceSign) {
      Detector terminalDetector;
      terminalDetector.family = record->detectorIdentity.family;
      terminalDetector[record->ancilla] = {static_cast<std::uint64_t>(record->roundIndex + 1)};
      flippedDetectors.push_back(std::move(terminalDetector));
    }
  }
  if (matchedCycles != nullptr) {
    *matchedCycles = std::move(recordCycles);
  }
  return flippedDetectors;
}

std::vector<Detector> RotatedSurfaceCode::CleanDetectorBaseline(const PauliEigenstate& referenceInitialization) const {
  const std::string baselineKey = BuildInitializationCacheKey(referenceInitialization);
  const auto cachedBaselineIt = cleanDetectorBaselineByInitKey.find(baselineKey);
  if (cachedBaselineIt != cleanDetectorBaselineByInitKey.end()) {
    return cachedBaselineIt->second;
  }

  const auto* referenceState = GetDetectorReferenceState(referenceInitialization);
  if (referenceState == nullptr) {
    cleanDetectorBaselineByInitKey[baselineKey] = {};
    return {};
  }

  Simulator cleanState(*referenceState);
  const auto& priorMeasurements = cleanState().GetMeasurementRegister();
  if (!priorMeasurements.empty()) {
    cleanState().SetCycleIndex(priorMeasurements.rbegin()->first + 1);
  }

  std::size_t endingCycleIndex = encodedCircuit.size();
  if (noisyObservables && endingCycleIndex > 0) {
    --endingCycleIndex;
  }
  for (std::size_t cycle = 0; cycle < endingCycleIndex; ++cycle) {
    cleanState().Evolve(encodedCircuit[cycle]);
  }

  std::vector<Detector> baseline = ExtractDetectorFlipsForInitialization(cleanState, &referenceInitialization);
  cleanDetectorBaselineByInitKey[baselineKey] = baseline;
  return baseline;
}

std::vector<Detector> RotatedSurfaceCode::ExtractDecoderDetectorFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  const std::vector<Detector> rawDefects = ExtractDetectorFlipsForInitialization(state, &referenceInitialization);
  if (!surgeryStages.empty()) {
    return rawDefects;
  }
  const std::vector<Detector> cleanBaseline = CleanDetectorBaseline(referenceInitialization);
  return SymmetricDifferenceRotatedDetectors(rawDefects, cleanBaseline);
}

PauliOperator RotatedSurfaceCode::EncodeObservable(const PauliOperator& observable) const {
  PauliOperator jointPauli{false, {}};
  for (const auto& [logicalQubit, letter] : observable.second) {
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    const auto readout =
        ((activeFaultOutcomeReadout != nullptr && activeFaultOutcomeReadout->second.second.empty() &&
          (surgeryStages.empty() || !noisyObservables))
             ? fidelityReadoutPaulis.find(activeFaultOutcomeReadout->first)
             : fidelityReadoutPaulis.end());
    jointPauli = MultiplyPauliOperators(
        jointPauli,
        (readout != fidelityReadoutPaulis.end()) ? readout->second.at(logicalQubit)
                                                 : BuildLogicalPauliOperator(blockId, letter));
  }
  return jointPauli;
}

std::int8_t RotatedSurfaceCode::ReadLogicalSign(
    const Simulator& state,
    const QubitCoordinates& logicalQubit,
    const char axis,
    const PauliOperator* readout,
    const PauliEigenstate* initialization,
    AffineBit* expression) const {
  if (!surgeryStages.empty()) {
    if (initialization == nullptr) {
      throw std::invalid_argument("Surface surgery logical readout requires its preparation key");
    }
    const auto physical = (readout ? *readout : BuildLogicalPauliOperator(logicalQubitID.at(logicalQubit), axis));
    const auto correction = ReadSurgeryParity(state, surgeryByproducts.at(physical), *initialization, expression);
    if (noisyObservables) {
      AffineBit readoutExpression;
      const auto sign = ReadSurgeryParity(
          state, surgeryReadoutParities.at(logicalQubit), *initialization, expression ? &readoutExpression : nullptr);
      if (expression) {
        *expression ^= readoutExpression;
      }
      return correction * sign;
    }
    const double expectation = (physical.first ? -1.0 : 1.0) * state().PeekPauliExpectation(physical);
    if (std::abs(expectation) < 1.0 - DETERMINISTIC_EXPECTATION_TOLERANCE) {
      throw std::runtime_error("Surface surgery logical observable was not measured before register readout");
    }
    if (expression) {
      *expression ^= static_cast<const StabilizerState&>(state()).SymbolicPauliSign(physical);
    }
    return correction * ((expectation < 0) ? -1 : 1);
  }
  const auto& measurementRegister = state().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    throw std::runtime_error("RotatedSurfaceCode::ReadLogicalSign: measurement register is empty");
  }
  const std::size_t blockId = logicalQubitID.at(logicalQubit);
  const PauliOperator logicalPauli = (readout ? *readout : BuildLogicalPauliOperator(blockId, axis));
  std::vector<QubitCoordinates> representative;
  representative.reserve(logicalPauli.second.size());
  for (const auto& [qubit, letter] : logicalPauli.second) {
    (void)(letter);
    representative.push_back(qubit);
  }
  for (auto roundIt = measurementRegister.rbegin(); roundIt != measurementRegister.rend(); ++roundIt) {
    if (RotatedRoundContainsSupport(roundIt->second, representative)) {
      if (expression) {
        *expression = {logicalPauli.first, {}};
        for (const auto& q : representative) {
          *expression ^= static_cast<const StabilizerState&>(state()).RegisteredSymbolicOutcome(roundIt->first, q);
        }
      }
      std::int8_t logicalSign = ProductRotatedMeasurementSigns(roundIt->second, representative);
      if (logicalPauli.first) {
        logicalSign = static_cast<std::int8_t>(-logicalSign);
      }
      return logicalSign;
    }
  }
  const double expectation = (logicalPauli.first ? -1.0 : 1.0) * state().PeekPauliExpectation(logicalPauli);
  if (expression) {
    *expression = static_cast<const StabilizerState&>(state()).SymbolicPauliSign(logicalPauli);
  }
  if (expectation >= 1.0 - DETERMINISTIC_EXPECTATION_TOLERANCE) {
    return 1;
  }
  if (expectation <= -1.0 + DETERMINISTIC_EXPECTATION_TOLERANCE) {
    return -1;
  }
  throw std::runtime_error(
      "RotatedSurfaceCode::ReadLogicalSign: missing terminal readout for a nondeterministic logical Pauli");
}

char RotatedSurfaceCode::ResolveReadoutAxis(
    const PauliEigenstate& initialization,
    const QubitCoordinates& logicalQubit,
    const PauliOperator& observable) const {
  if (!observable.second.empty()) {
    const auto letterIt = observable.second.find(logicalQubit);
    if (letterIt != observable.second.end()) {
      return letterIt->second;
    }
  }
  const auto prepared = initialization.find(logicalQubit);
  return (prepared == initialization.end()) ? 'Z' : prepared->second.first;
}

QubitPauliCorrections RotatedSurfaceCode::ExtractObservableFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  QubitPauliCorrections observableFlips;
  const auto& preparation =
      ((!surgeryStages.empty() && activeFaultOutcomeReadout != nullptr) ? activeFaultOutcomeReadout->first
                                                                        : referenceInitialization);
  std::map<QubitCoordinates, std::pair<char, std::int8_t>> outputReference;
  if (!surgeryStages.empty() && activeFaultOutcomeReadout != nullptr &&
      !activeFaultOutcomeReadout->second.second.empty()) {
    // Fault labels describe the requested output Pauli basis.
    // A tiny ideal logical simulation fixes deterministic signs; for entangled
    // outputs the joint sign is retained even when individual marginals vanish.
    Simulator ideal("StabilizerState", logicalQubits.size(), std::mt19937(ROTATED_IDEAL_SIGN_SEED));
    for (const auto& q : logicalQubits) {
      const auto prepared = preparation.find(q);
      const auto axis = ((prepared == preparation.end()) ? std::pair{'Z', true} : prepared->second);
      ideal().Evolve(
          CircuitLayout{{{INITIALIZATION_OPERATIONS.at(std::string(axis.second ? "+" : "-") + axis.first), {q}}}});
    }
    for (std::size_t cycle = 0; cycle < logicalCircuit.size() - (noisyObservables ? 1 : 0); ++cycle) {
      ideal().Evolve(CircuitLayout{logicalCircuit[cycle]});
    }
    int product = 1;
    for (const auto& [q, axis] : activeFaultOutcomeReadout->second.second) {
      const auto sign = ((ideal().PeekPauliExpectation({false, {{q, axis}}}) < 0) ? -1 : 1);
      outputReference[q] = {axis, sign};
      product *= sign;
    }
    const double joint = ideal().PeekPauliExpectation(activeFaultOutcomeReadout->second);
    if (std::abs(joint) > 1.0 - DETERMINISTIC_EXPECTATION_TOLERANCE && product != ((joint < 0) ? -1 : 1)) {
      outputReference.begin()->second.second *= -1;
    }
  }
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    if (!outputReference.empty() && !outputReference.contains(logicalQubit)) {
      continue;
    }
    char axis = 'Z';
    const auto initIt = preparation.find(logicalQubit);
    if (initIt != preparation.end()) {
      axis = initIt->second.first;
    }
    if (!outputReference.empty()) {
      axis = outputReference.at(logicalQubit).first;
    }
    const auto representative = EncodeObservable({false, {{logicalQubit, axis}}});
    const std::int8_t measuredSign = ReadLogicalSign(state, logicalQubit, axis, &representative, &preparation);
    const std::int8_t expectedSign =
        (outputReference.empty() ? RotatedExpectedSign(preparation, logicalQubit)
                                 : outputReference.at(logicalQubit).second);
    if (measuredSign != expectedSign) {
      observableFlips[logicalQubit] = RotatedCorrectionLettersForAxis(axis);
    }
  }
  return observableFlips;
}

std::vector<std::pair<FaultOutcome, AffineBit>> RotatedSurfaceCode::ExtractSymbolicFaultParities(
    const Simulator& state,
    const PauliEigenstate& initialization,
    const FaultOutcome& reference) const {
  const auto& analyzed = static_cast<const StabilizerState&>(state());
  std::vector<std::pair<FaultOutcome, AffineBit>> result;
  std::set<std::string> referenceDetectors;
  for (const auto& detector : reference.detectors) {
    referenceDetectors.insert(FaultOutcomeDetectorKey(detector));
  }
  std::map<std::string, std::size_t> detectorRows;
  const auto AddDetector = [&](const Detector& detector, AffineBit expression) {
    // Concrete and symbolic extraction share the same reference trajectory. Use
    // its normalized sign, including the memory baseline and preparation signs.
    const auto key = FaultOutcomeDetectorKey(detector);
    // Repeated records can name the same detector. The concrete extractor
    // combines these by parity, so combine their dependencies before assigning
    // the already-normalized reference sign once.
    const auto existing = detectorRows.find(key);
    if (existing != detectorRows.end()) {
      expression.constant = false;
      result[existing->second].second ^= expression;
      return;
    }
    expression.constant = referenceDetectors.contains(key);
    FaultOutcome atom;
    atom.detectors.push_back(detector);
    detectorRows.emplace(key, result.size());
    result.emplace_back(std::move(atom), std::move(expression));
  };
  const auto ReadRecorded = [&](const std::optional<std::uint64_t> matchedCycle, const QubitCoordinates& q)
      -> AffineBit {
    if (!matchedCycle) {
      throw std::runtime_error("Missing symbolic syndrome measurement occurrence.");
    }
    const std::uint64_t cycle = *matchedCycle;
    const auto& registered = analyzed.GetOutcomeAnalysis()->registered;
    if (registered.contains(cycle)) {
      return analyzed.RegisteredSymbolicOutcome(cycle, q);
    }
    // Preparation preceding analysis is fixed, including the memory
    // calibration prelude. Only records strictly before the analyzed body may
    // be treated as constants; missing body occurrences remain an error.
    const auto& records = state().GetMeasurementRegister();
    if (!registered.empty() && cycle < registered.begin()->first && records.contains(cycle) &&
        records.at(cycle).contains(q)) {
      return {RotatedMeasurementSign(records.at(cycle).at(q)) < 0, {}};
    }
    throw std::runtime_error("Missing symbolic syndrome measurement occurrence.");
  };
  if (!surgeryStages.empty()) {
    std::size_t index = 0;
    for (const auto& parity : surgeryDetectorModel.detectors) {
      AffineBit expression;
      ReadSurgeryParity(state, parity, initialization, &expression);
      AddDetector(detectors.at(index++), std::move(expression));
    }
    for (const auto& [check, parity] : surgeryDetectorModel.outputChecks) {
      AffineBit expression;
      ReadSurgeryParity(state, parity, initialization, &expression);
      expression ^= analyzed.SymbolicPauliSign(check);
      AddDetector(detectors.at(index++), std::move(expression));
    }
  } else {
    std::map<std::pair<std::size_t, std::size_t>, AffineBit> previous;
    std::map<std::pair<std::size_t, std::size_t>, const RotatedMeasurementRecord*> last;
    const std::vector<RotatedRecordCycles> recordCycles = MatchSyndromeMeasurementCycles(state, &initialization);
    for (std::size_t recordIndex = 0; recordIndex < measurementRecords.size(); ++recordIndex) {
      const auto& record = measurementRecords[recordIndex];
      if (record.detectorIdentity.empty()) {
        continue;
      }
      const auto key = std::pair{std::size_t(record.logicalBlockId), std::size_t(record.stabilizerId)};
      auto expression = ReadRecorded(recordCycles[recordIndex].measurement, record.ancilla);
      AffineBit prior{record.predictedSign < 0, {}};
      if (previous.contains(key)) {
        prior = previous.at(key);
      } else if (recordCycles[recordIndex].previous) {
        prior = ReadRecorded(recordCycles[recordIndex].previous, record.ancilla);
      }
      AddDetector(record.detectorIdentity, expression ^ prior);
      previous[key] = std::move(expression);
      last[key] = &record;
    }
    for (const auto& [key, record] : last) {
      const auto& spec = stabilizerSpecsByBlock.at(record->logicalBlockId).at(record->stabilizerId);
      PauliOperator check{false, {}};
      for (const auto& q : spec.support) {
        check.second[q] = spec.pauliType;
      }
      Detector terminal;
      terminal.family = record->detectorIdentity.family;
      terminal[record->ancilla] = {static_cast<std::uint64_t>(record->roundIndex + 1)};
      // Memory's existing terminal rule maps a zero expectation to a positive
      // sign (e.g. checks erased by destructive readout). Zero remains zero in
      // every relative-Pauli history; do not invent an additional measurement.
      const auto terminalSign =
          ((state().PeekPauliExpectation(check) == 0.0) ? AffineBit{} : analyzed.SymbolicPauliSign(check));
      AddDetector(terminal, terminalSign ^ previous.at(key));
    }
  }
  const auto& preparation =
      ((!surgeryStages.empty() && activeFaultOutcomeReadout) ? activeFaultOutcomeReadout->first : initialization);
  for (const auto& q : logicalQubits) {
    char axis = (preparation.contains(q) ? preparation.at(q).first : 'Z');
    if (!surgeryStages.empty() && activeFaultOutcomeReadout && !activeFaultOutcomeReadout->second.second.empty()) {
      if (!activeFaultOutcomeReadout->second.second.contains(q)) {
        continue;
      }
      axis = activeFaultOutcomeReadout->second.second.at(q);
    }
    const auto physical = EncodeObservable({false, {{q, axis}}});
    AffineBit expression;
    ReadLogicalSign(state, q, axis, &physical, &preparation, &expression);
    expression.constant = (reference.observables.contains(q) && !reference.observables.at(q).empty());
    FaultOutcome atom;
    atom.observables[q] = RotatedCorrectionLettersForAxis(axis);
    result.emplace_back(std::move(atom), std::move(expression));
  }
  return result;
}

void RotatedSurfaceCode::ApplyLogicalCorrections(
    std::unordered_map<std::string, QubitOutcomes>& registers,
    const std::unordered_map<std::string, QubitPauliCorrections>& decodedFlipsByDecoder,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) const {
  for (const auto& [decoderIdentifier, decodedFlips] : decodedFlipsByDecoder) {
    auto registerIt = registers.find(decoderIdentifier);
    if (registerIt == registers.end()) {
      continue;
    }
    for (const auto& [logicalQubit, pauliLetters] : decodedFlips) {
      const char observableAxis = ResolveReadoutAxis(initialization, logicalQubit, observable);
      for (const char pauliLetter : pauliLetters) {
        const bool anticommutes =
            ((observableAxis == 'X' && pauliLetter == 'Z') || (observableAxis == 'Z' && pauliLetter == 'X') ||
             (observableAxis == 'Y' && (pauliLetter == 'X' || pauliLetter == 'Z')));
        if (anticommutes && registerIt->second.contains(logicalQubit)) {
          registerIt->second[logicalQubit] = static_cast<std::int8_t>(-registerIt->second[logicalQubit]);
        }
      }
    }
  }
}

std::unordered_map<std::string, QubitOutcomes> RotatedSurfaceCode::DecodeLogicalRegisters(
    Decoding& decoding,
    const Simulator& state,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) {
  const std::vector<Detector> defects =
      (surgeryStages.empty() ? ExtractDetectorFlipsForInitialization(state, nullptr, &decodedShotRecordCycles)
                             : ExtractDecoderDetectorFlips(state, initialization));
  std::optional<Simulator> measured;
  if (!surgeryStages.empty() && !noisyObservables) {
    // Joint commuting logical products must be measured on one shared copy.
    // Multiplying independent marginal expectations would lose correlations.
    measured.emplace(state);
    for (const auto& q : logicalQubits) {
      if (!observable.second.empty() && !observable.second.contains(q)) {
        continue;
      }
      const auto axis = ResolveReadoutAxis(initialization, q, observable);
      const auto physical =
          (observable.second.empty() ? fidelityReadoutPaulis.at(initialization).at(q)
                                     : BuildLogicalPauliOperator(logicalQubitID.at(q), axis));
      MeasureLogicalPauliSign(*measured, logicalQubitID.at(q), physical);
    }
  }
  const Simulator& readoutState = (measured ? *measured : state);

  std::unordered_map<std::string, QubitPauliCorrections> decodedFlipsByDecoder;
  for (const auto& [decoderIdentifier, correctionFlips] :
       DecodeReadoutContext(decoding, defects, initialization, observable)) {
    decodedFlipsByDecoder[decoderIdentifier] = correctionFlips;
  }

  std::unordered_map<std::string, QubitOutcomes> registers;
  for (const auto& [decoderIdentifier, decodedFlips] : decodedFlipsByDecoder) {
    (void)(decodedFlips);
    for (const QubitCoordinates& logicalQubit : logicalQubits) {
      if (!observable.second.empty() && !observable.second.contains(logicalQubit)) {
        continue;
      }
      const char axis = ResolveReadoutAxis(initialization, logicalQubit, observable);
      const auto readout = fidelityReadoutPaulis.find(initialization);
      const PauliOperator* representative =
          ((observable.second.empty() && readout != fidelityReadoutPaulis.end() &&
            (surgeryStages.empty() || !noisyObservables))
               ? &readout->second.at(logicalQubit)
               : nullptr);
      registers[decoderIdentifier][logicalQubit] =
          ReadLogicalSign(readoutState, logicalQubit, axis, representative, &initialization);
    }
  }
  ApplyLogicalCorrections(registers, decodedFlipsByDecoder, observable, initialization);
  return registers;
}

std::unordered_map<std::string, double> RotatedSurfaceCode::DecodeObservableExpectations(
    Decoding& decoding,
    const Simulator& state,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  Simulator workState(state);
  const auto& observableMeasurmentCircuits = encodedIdealObservableCircuits.at({initialization, observable});
  for (const auto& observableMeasurmentCircuit : observableMeasurmentCircuits) {
    workState().Evolve(observableMeasurmentCircuit);
  }

  std::vector<Detector> defects =
      ExtractDetectorFlipsForInitialization(workState, &initialization, &decodedShotRecordCycles);
  if (surgeryStages.empty()) {
    defects = SymmetricDifferenceRotatedDetectors(defects, CleanDetectorBaseline(initialization));
  }

  std::unordered_map<std::string, QubitPauliCorrections> decodedFlipsByDecoder;
  const std::string decoderCircuitIdentifier = FindDecoderCircuitIdentifier(initialization, observable);
  if (activeDecodeNoise != nullptr && !decoderCircuitIdentifier.empty()) {
    for (const auto& [decoderIdentifier, correctionFlips] :
         decoding.DecodeWithContext(*this, *activeDecodeNoise, decoderCircuitIdentifier, defects)) {
      decodedFlipsByDecoder[decoderIdentifier] = correctionFlips;
    }
  } else {
    for (const auto& [decoderIdentifier, correctionFlips] : decoding.Decode(defects)) {
      decodedFlipsByDecoder[decoderIdentifier] = correctionFlips;
    }
  }

  double pauliExpectation = workState().PeekPauliExpectation(EncodeObservable(observable));
  if (!surgeryStages.empty()) {
    for (const auto& [q, axis] : observable.second) {
      const auto physical = BuildLogicalPauliOperator(logicalQubitID.at(q), axis);
      pauliExpectation *= ReadSurgeryParity(workState, surgeryByproducts.at(physical), initialization);
    }
  }
  std::unordered_map<std::string, double> expectationsByDecoder;
  for (const auto& [decoderIdentifier, decodedFlips] : decodedFlipsByDecoder) {
    double correctedExpectation = pauliExpectation;
    for (const auto& [logicalQubit, pauliLetters] : decodedFlips) {
      const auto observableIt = observable.second.find(logicalQubit);
      if (observableIt == observable.second.end()) {
        continue;
      }
      const char observableAxis = observableIt->second;
      for (const char pauliLetter : pauliLetters) {
        const bool anticommutes =
            ((observableAxis == 'X' && pauliLetter == 'Z') || (observableAxis == 'Z' && pauliLetter == 'X') ||
             (observableAxis == 'Y' && (pauliLetter == 'X' || pauliLetter == 'Z')));
        if (anticommutes) {
          correctedExpectation = -correctedExpectation;
        }
      }
    }
    expectationsByDecoder[decoderIdentifier] = correctedExpectation;
  }
  return expectationsByDecoder;
}

std::vector<FaultEvent> RotatedSurfaceCode::CombineMemoryProbeOutcomes(
    const std::vector<FaultEvent>& primaryFaults,
    const std::vector<FaultEvent>& xFaults,
    const std::vector<FaultEvent>& zFaults,
    const PauliEigenstate& primaryInitialization) {
  const auto IsBoundary = [](const FaultEvent& event) { return event.synthetic; };
  const auto EventKey = [](const FaultEvent& event) {
    return FaultOutcomeLocationKey(event.circuitLocation) + "|" + event.faultOperationType;
  };
  const auto DetectorPattern = [](const FaultOutcome& outcome) {
    std::set<std::string> pattern;
    for (const auto& detector : outcome.detectors) {
      const auto [it, inserted] = pattern.insert(FaultOutcomeDetectorKey(detector));
      if (!inserted) {
        pattern.erase(it);
      }
    }
    return pattern;
  };
  const auto LogicalParity =
      [](const FaultOutcome& outcome, const PauliEigenstate& initialization, const char defaultAxis) {
        std::set<QubitCoordinates> flipped;
        for (const auto& [qubit, corrections] : outcome.observables) {
          const auto prepared = initialization.find(qubit);
          const char axis = ((prepared == initialization.end()) ? defaultAxis : prepared->second.first);
          if (axis != 'X' && axis != 'Y' && axis != 'Z') {
            throw std::runtime_error("CombineMemoryProbeOutcomes: invalid logical preparation axis.");
          }
          bool parity = false;
          for (const char correction : corrections) {
            if (correction != 'X' && correction != 'Z') {
              throw std::runtime_error("CombineMemoryProbeOutcomes: invalid logical correction component.");
            }
            parity ^= (correction != axis);
          }
          if (parity) {
            flipped.insert(qubit);
          }
        }
        return flipped;
      };
  const auto IndexEvents = [&](const std::vector<FaultEvent>& events) {
    std::map<std::string, const FaultEvent*> indexed;
    for (const auto& event : events) {
      if (!IsBoundary(event) && !indexed.emplace(EventKey(event), &event).second) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: duplicate physical fault.");
      }
    }
    return indexed;
  };
  const auto GroupOutcomes = [&](const FaultEvent& event,
                                 const PauliEigenstate& initialization,
                                 const char defaultAxis) {
    std::map<std::set<std::string>, std::pair<double, std::set<QubitCoordinates>>> groups;
    double total = 0.0;
    for (const auto& outcome : event.outcomes) {
      const double probability = outcome.probability;
      if (!IsFiniteDistributionDouble(probability) || probability < 0.0 || probability > 1.0) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: invalid probability for " + EventKey(event));
      }
      if (probability == 0.0) {
        continue;
      }
      const auto parity = LogicalParity(outcome, initialization, defaultAxis);
      auto [it, inserted] = groups.try_emplace(DetectorPattern(outcome), std::make_pair(0.0, parity));
      if (!inserted && it->second.second != parity) {
        throw std::runtime_error(
            "CombineMemoryProbeOutcomes: ambiguous logical parity at fixed detector pattern for " + EventKey(event));
      }
      it->second.first += probability;
      total += probability;
    }
    if (std::abs(total - 1.0) > ROTATED_PROBE_PROBABILITY_SUM_TOLERANCE) {
      throw std::runtime_error("CombineMemoryProbeOutcomes: unnormalized fault distribution for " + EventKey(event));
    }
    return groups;
  };

  const auto primaryEvents = IndexEvents(primaryFaults);
  const auto xEvents = IndexEvents(xFaults);
  const auto zEvents = IndexEvents(zFaults);
  if (primaryEvents.size() != xEvents.size() || primaryEvents.size() != zEvents.size()) {
    throw std::runtime_error("CombineMemoryProbeOutcomes: different physical-fault counts.");
  }
  auto combined = primaryFaults;
  for (auto& event : combined) {
    if (IsBoundary(event)) {
      continue;
    }
    const auto key = EventKey(event);
    const auto xEvent = xEvents.find(key);
    const auto zEvent = zEvents.find(key);
    if (xEvent == xEvents.end() || zEvent == zEvents.end()) {
      throw std::runtime_error("CombineMemoryProbeOutcomes: missing physical fault " + key);
    }
    const auto primaryGroups = GroupOutcomes(event, primaryInitialization, 'Z');
    const auto xGroups = GroupOutcomes(*xEvent->second, {}, 'X');
    const auto zGroups = GroupOutcomes(*zEvent->second, {}, 'Z');
    if (primaryGroups.size() != xGroups.size() || primaryGroups.size() != zGroups.size()) {
      throw std::runtime_error("CombineMemoryProbeOutcomes: different detector patterns for " + key);
    }
    for (auto& outcome : event.outcomes) {
      if (outcome.probability == 0.0) {
        continue;
      }
      const auto pattern = DetectorPattern(outcome);
      const auto x = xGroups.find(pattern);
      const auto z = zGroups.find(pattern);
      if (x == xGroups.end() || z == zGroups.end()) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: missing detector pattern for " + key);
      }
      const auto& [probability, measuredParity] = primaryGroups.at(pattern);
      if (std::abs(probability - x->second.first) > ROTATED_PROBE_PROBABILITY_MATCH_TOLERANCE ||
          std::abs(probability - z->second.first) > ROTATED_PROBE_PROBABILITY_MATCH_TOLERANCE) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: incompatible detector probabilities for " + key);
      }
      outcome.observables.clear();
      for (const auto& qubit : x->second.second) {
        outcome.observables[qubit].push_back('Z');
      }
      for (const auto& qubit : z->second.second) {
        outcome.observables[qubit].push_back('X');
      }
      if (LogicalParity(outcome, primaryInitialization, 'Z') != measuredParity) {
        throw std::runtime_error(
            "CombineMemoryProbeOutcomes: reconstructed logical parity disagrees with the primary probe for " + key);
      }
    }
  }
  return combined;
}

const std::vector<FaultEvent>& RotatedSurfaceCode::GetFaultOutcomes(
    const Noise& noise,
    const std::string& circuitIdentifier,
    DecoderFaultModelMode mode) const {
  const auto contexts = ResolveFaultOutcomeCacheContexts(*this, circuitIdentifier);
  if (contexts.empty()) {
    return ErrorCorrectionCodeBase::GetFaultOutcomes(noise, circuitIdentifier, mode);
  }

  if (!noisyInitalization && !noisyObservables && BuildDecodingCircuitCacheKey(circuitIdentifier) == "Memory") {
    // Ideal memory readout supplies one physical syndrome trajectory but two independent logical
    // probes. The primary context provides detector effects; +X/X and the default +Z/Z context
    // determine the Z and X logical-frame components conditional on the full detector pattern.
    // Probe-local branch indices cannot identify the same outcome across readout bases.
    // An empty PauliEigenstate is the encoding convention for
    // the default +Z logical initialization.
    PauliEigenstate xInitialization;
    PauliEigenstate zInitialization;
    PauliOperator xObservable{false, {}};
    PauliOperator zObservable{false, {}};
    for (const QubitCoordinates& logicalQubit : logicalQubits) {
      xInitialization[logicalQubit] = {'X', true};
      xObservable.second[logicalQubit] = 'X';
      zObservable.second[logicalQubit] = 'Z';
    }

    const auto& [primaryInitialization, primaryObservable, configuredCircuitIdentifier] = contexts.front();
    EnsureDecoderTrainingInitialization(noise, primaryInitialization);
    EnsureDecoderTrainingInitialization(noise, xInitialization);
    EnsureDecoderTrainingInitialization(noise, zInitialization);
    const auto primaryObservableCircuitsIt =
        encodedIdealObservableCircuits.find({primaryInitialization, primaryObservable});
    if (primaryObservableCircuitsIt == encodedIdealObservableCircuits.end()) {
      throw std::runtime_error("RotatedSurfaceCode::GetFaultOutcomes: missing ideal memory observable circuit.");
    }
    const auto primaryObservableCircuits = primaryObservableCircuitsIt->second;
    auto* mutableThis = const_cast<RotatedSurfaceCode*>(this);
    mutableThis->encodedIdealObservableCircuits.try_emplace(
        std::make_pair(xInitialization, xObservable), primaryObservableCircuits);
    mutableThis->encodedIdealObservableCircuits.try_emplace(
        std::make_pair(zInitialization, zObservable), primaryObservableCircuits);
    const std::vector<FaultEvent> primaryFaultOutcomes =
        GetFaultOutcomesForContext(noise, configuredCircuitIdentifier, primaryInitialization, primaryObservable, mode);
    const std::vector<FaultEvent> xFaultOutcomes =
        GetFaultOutcomesForContext(noise, configuredCircuitIdentifier, xInitialization, xObservable, mode);
    const std::vector<FaultEvent> zFaultOutcomes =
        GetFaultOutcomesForContext(noise, configuredCircuitIdentifier, zInitialization, zObservable, mode);

    faultOutcomes =
        CombineMemoryProbeOutcomes(primaryFaultOutcomes, xFaultOutcomes, zFaultOutcomes, primaryInitialization);
    return faultOutcomes;
  }

  std::vector<FaultEvent> combinedFaultOutcomes;
  std::unordered_set<RotatedFaultEventFingerprint, RotatedFaultEventFingerprintHash> combinedFaultOutcomeKeys;
  for (const auto& [initialization, observable, configuredCircuitIdentifier] : contexts) {
    EnsureDecoderTrainingInitialization(noise, initialization);
    const std::vector<FaultEvent>& contextFaultOutcomes =
        GetFaultOutcomesForContext(noise, configuredCircuitIdentifier, initialization, observable, mode);
    for (const FaultEvent& contextFaultOutcome : contextFaultOutcomes) {
      const RotatedFaultEventFingerprint contextFaultOutcomeFingerprint =
          BuildRotatedFaultEventFingerprint(contextFaultOutcome);
      if (combinedFaultOutcomeKeys.insert(contextFaultOutcomeFingerprint).second) {
        combinedFaultOutcomes.push_back(contextFaultOutcome);
      }
    }
  }

  faultOutcomes = std::move(combinedFaultOutcomes);
  return faultOutcomes;
}

std::string RotatedSurfaceCode::FindDecoderCircuitIdentifier(
    const PauliEigenstate& initialization,
    const PauliOperator& observable) const {
  const auto exactInitializationIt = circuitConfigurations.find(initialization);
  if (exactInitializationIt != circuitConfigurations.end()) {
    for (const auto& [configuredObservable, circuitConfig] : exactInitializationIt->second) {
      if (configuredObservable == observable) {
        return circuitConfig;
      }
    }
  }
  return {};
}

void RotatedSurfaceCode::EnsureDecoderTrainingInitialization(const Noise& noise, const PauliEigenstate& initialization)
    const {
  if (noisyInitalization || encodedIdealInitalizationStates.contains(initialization)) {
    return;
  }

  auto* mutableThis = const_cast<RotatedSurfaceCode*>(this);
  Noise& mutableNoise = const_cast<Noise&>(noise);
  mutableThis->encodedIdealInitalizationStates.emplace(
      initialization, mutableThis->EncodeState(initialization, mutableNoise, "StabilizerState"));
}

void AppendRotatedCircuitLayouts(CircuitLayout& destination, const CircuitLayout& source) {
  destination.insert(destination.end(), source.begin(), source.end());
}

std::int8_t RotatedMeasurementSign(const std::int8_t measurement) {
  return (measurement < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1);
}

std::uint32_t RotatedInitializationSeed(const PauliEigenstate& initializationState, const std::size_t distance) {
  std::uint32_t seed = ROTATED_INITIALIZATION_SEED_BASE ^
      static_cast<std::uint32_t>(distance * ROTATED_INITIALIZATION_DISTANCE_MULTIPLIER);
  std::vector<QubitCoordinates> sortedQubits;
  sortedQubits.reserve(initializationState.size());
  for (const auto& [logicalQubit, axisPlus] : initializationState) {
    (void)axisPlus;
    sortedQubits.push_back(logicalQubit);
  }
  std::sort(sortedQubits.begin(), sortedQubits.end());

  for (const QubitCoordinates& logicalQubit : sortedQubits) {
    for (const std::uint16_t coordinate : logicalQubit) {
      seed = (seed * ROTATED_SEED_FNV1A_32_PRIME) ^ static_cast<std::uint32_t>(coordinate);
    }
    const auto& [axis, plusEigen] = initializationState.at(logicalQubit);
    seed = (seed * ROTATED_SEED_FNV1A_32_PRIME) ^ static_cast<std::uint32_t>(axis);
    seed = (seed * ROTATED_SEED_FNV1A_32_PRIME) ^ static_cast<std::uint32_t>(plusEigen ? 1U : 0U);
  }
  return seed;
}

void ToggleRotatedDetector(std::unordered_map<std::string, Detector>& activeDetectors, const Detector& detector) {
  const std::string key = FaultOutcomeDetectorKey(detector);
  const auto detectorIt = activeDetectors.find(key);
  if (detectorIt != activeDetectors.end()) {
    activeDetectors.erase(detectorIt);
    return;
  }
  activeDetectors[key] = detector;
}

std::vector<Detector> SymmetricDifferenceRotatedDetectors(
    const std::vector<Detector>& first,
    const std::vector<Detector>& second) {
  std::unordered_map<std::string, Detector> activeDetectors;
  for (const Detector& detector : first) {
    ToggleRotatedDetector(activeDetectors, detector);
  }
  for (const Detector& detector : second) {
    ToggleRotatedDetector(activeDetectors, detector);
  }

  std::vector<std::pair<std::string, Detector>> orderedDetectors(activeDetectors.begin(), activeDetectors.end());
  std::sort(orderedDetectors.begin(), orderedDetectors.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.first < rhs.first;
  });

  std::vector<Detector> defects;
  defects.reserve(orderedDetectors.size());
  for (auto& [detectorKey, detector] : orderedDetectors) {
    (void)(detectorKey);
    defects.push_back(std::move(detector));
  }
  return defects;
}

std::string TrimRotatedArgument(const std::string& value) {
  std::size_t first = 0;
  while (first < value.size() && std::isspace(static_cast<unsigned char>(value[first]))) {
    ++first;
  }
  std::size_t last = value.size();
  while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) {
    --last;
  }
  return value.substr(first, last - first);
}

std::size_t ExtractRotatedDistanceValue(const std::string& encodingArgs) {
  const std::string trimmedArgs = TrimRotatedArgument(encodingArgs);
  if (trimmedArgs.empty() || trimmedArgs == "default") {
    return ROTATED_DEFAULT_DISTANCE;
  }
  if (trimmedArgs.find_first_of("=,:|") == std::string::npos) {
    return ParsePositiveSize(trimmedArgs, "RotatedSurfaceCode::NormalizeArgumentFormat distance");
  }

  const std::string distanceKey = "distance=";
  if (trimmedArgs.starts_with(distanceKey)) {
    return ParsePositiveSize(
        TrimRotatedArgument(trimmedArgs.substr(distanceKey.size())),
        "RotatedSurfaceCode::NormalizeArgumentFormat distance");
  }

  throw std::invalid_argument("RotatedSurfaceCode::NormalizeArgumentFormat: invalid argument format: " + encodingArgs);
}

std::size_t GetRotatedRoundCount(const Noise& noise, const std::size_t distance) {
  return noise.localization().RequiresFaultTolerance() ? distance : 1;
}

std::int8_t ProductRotatedMeasurementSigns(
    const QubitOutcomes& measurementRound,
    const std::vector<QubitCoordinates>& support) {
  std::int8_t sign = 1;
  for (const QubitCoordinates& qubit : support) {
    const auto outcomeIt = measurementRound.find(qubit);
    if (outcomeIt == measurementRound.end()) {
      throw std::runtime_error("RotatedSurfaceCode: missing logical readout measurement");
    }
    sign = static_cast<std::int8_t>(sign * RotatedMeasurementSign(outcomeIt->second));
  }
  return sign;
}

bool RotatedRoundContainsSupport(const QubitOutcomes& measurementRound, const std::vector<QubitCoordinates>& support) {
  for (const QubitCoordinates& qubit : support) {
    if (!measurementRound.contains(qubit)) {
      return false;
    }
  }
  return true;
}

std::int8_t RotatedExpectedSign(const PauliEigenstate& initializationState, const QubitCoordinates& logicalQubit) {
  const auto initIt = initializationState.find(logicalQubit);
  if (initIt == initializationState.end()) {
    return 1;
  }
  return initIt->second.second ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1);
}

std::vector<char> RotatedCorrectionLettersForAxis(const char axis) {
  if (axis == 'X') {
    return {'Z'};
  }
  if (axis == 'Z') {
    return {'X'};
  }
  return {'X'};
}

void AdvanceRotatedSimulatorCycleIndexPastMeasurements(Simulator& simulator) {
  const auto& measurementRegister = simulator().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    simulator().SetCycleIndex(0);
    return;
  }
  simulator().SetCycleIndex(measurementRegister.rbegin()->first + 1);
}

bool RotatedFaultEventFingerprint::operator==(const RotatedFaultEventFingerprint& rhs) const {
  return first == rhs.first && second == rhs.second;
}

std::size_t RotatedFaultEventFingerprintHash::operator()(const RotatedFaultEventFingerprint& fingerprint) const {
  return static_cast<std::size_t>(
      fingerprint.first ^
      (fingerprint.second + ROTATED_FINGERPRINT_GOLDEN_RATIO + (fingerprint.first << 6) + (fingerprint.first >> 2)));
}

void MixRotatedFingerprint(RotatedFaultEventFingerprint& fingerprint, std::uint64_t value) {
  fingerprint.first = (fingerprint.first ^ value) * FNV1A_64_PRIME;
  fingerprint.second ^=
      value + ROTATED_FINGERPRINT_GOLDEN_RATIO + (fingerprint.second << 6) + (fingerprint.second >> 2);
  fingerprint.second *= ROTATED_FINGERPRINT_SECOND_LANE_MULTIPLIER;
}

void MixRotatedFingerprint(RotatedFaultEventFingerprint& fingerprint, const std::string& value) {
  MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(value.size()));
  for (const unsigned char character : value) {
    MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(character));
  }
}

void MixRotatedFingerprint(RotatedFaultEventFingerprint& fingerprint, const QubitCoordinates& qubit) {
  MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(qubit.size()));
  for (const std::uint16_t coordinate : qubit) {
    MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(coordinate));
  }
}

RotatedFaultEventFingerprint BuildRotatedDetectorFingerprint(const Detector& detector) {
  RotatedFaultEventFingerprint fingerprint;
  MixRotatedFingerprint(fingerprint, DetectorFamilyToString(detector.family));
  std::vector<QubitCoordinates> qubits;
  qubits.reserve(detector.size());
  for (const auto& [qubit, cycles] : detector) {
    (void)cycles;
    qubits.push_back(qubit);
  }
  std::sort(qubits.begin(), qubits.end());
  for (const QubitCoordinates& qubit : qubits) {
    MixRotatedFingerprint(fingerprint, qubit);
    std::vector<std::uint64_t> cycles = detector.at(qubit);
    std::sort(cycles.begin(), cycles.end());
    MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(cycles.size()));
    for (const std::uint64_t cycle : cycles) {
      MixRotatedFingerprint(fingerprint, cycle);
    }
  }
  return fingerprint;
}

FidelityPredictor RotatedSurfaceCode::GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request) {
  (void)args;
  FidelityFitRequest bounded = request;
  bounded.tailFidelity = 0.5;
  return GetBoundedStretchedFidelityPredictor(bounded);
}

RotatedFaultEventFingerprint BuildRotatedFaultEventFingerprint(const FaultEvent& faultEvent) {
  RotatedFaultEventFingerprint fingerprint;
  MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(faultEvent.synthetic));
  MixRotatedFingerprint(fingerprint, faultEvent.circuitLocation.cycleIndex);
  MixRotatedFingerprint(fingerprint, faultEvent.circuitLocation.operationType);
  MixRotatedFingerprint(fingerprint, faultEvent.faultOperationType);

  std::vector<QubitCoordinates> locationQubits = faultEvent.circuitLocation.qubits;
  std::sort(locationQubits.begin(), locationQubits.end());
  for (const QubitCoordinates& qubit : locationQubits) {
    MixRotatedFingerprint(fingerprint, qubit);
  }

  std::vector<RotatedFaultEventFingerprint> outcomeFingerprints;
  outcomeFingerprints.reserve(faultEvent.outcomes.size());
  for (const FaultOutcome& outcome : faultEvent.outcomes) {
    RotatedFaultEventFingerprint outcomeFingerprint;
    MixRotatedFingerprint(
        outcomeFingerprint,
        ((outcome.probability == 0.0) ? std::uint64_t{0} : std::bit_cast<std::uint64_t>(outcome.probability)));
    MixRotatedFingerprint(outcomeFingerprint, outcome.branchId);

    std::vector<RotatedFaultEventFingerprint> detectorFingerprints;
    detectorFingerprints.reserve(outcome.detectors.size());
    for (const Detector& detector : outcome.detectors) {
      detectorFingerprints.push_back(BuildRotatedDetectorFingerprint(detector));
    }
    std::sort(detectorFingerprints.begin(), detectorFingerprints.end(), [](const auto& lhs, const auto& rhs) {
      return std::tie(lhs.first, lhs.second) < std::tie(rhs.first, rhs.second);
    });
    for (const RotatedFaultEventFingerprint& detectorFingerprint : detectorFingerprints) {
      MixRotatedFingerprint(outcomeFingerprint, detectorFingerprint.first);
      MixRotatedFingerprint(outcomeFingerprint, detectorFingerprint.second);
    }

    std::vector<QubitCoordinates> observableQubits;
    observableQubits.reserve(outcome.observables.size());
    for (const auto& [qubit, observables] : outcome.observables) {
      (void)observables;
      observableQubits.push_back(qubit);
    }
    std::sort(observableQubits.begin(), observableQubits.end());
    for (const QubitCoordinates& qubit : observableQubits) {
      MixRotatedFingerprint(outcomeFingerprint, qubit);
      std::vector<char> observables = outcome.observables.at(qubit);
      std::sort(observables.begin(), observables.end());
      MixRotatedFingerprint(outcomeFingerprint, static_cast<std::uint64_t>(observables.size()));
      for (const char observable : observables) {
        MixRotatedFingerprint(outcomeFingerprint, static_cast<std::uint64_t>(observable));
      }
    }
    outcomeFingerprints.push_back(outcomeFingerprint);
  }
  std::sort(outcomeFingerprints.begin(), outcomeFingerprints.end(), [](const auto& lhs, const auto& rhs) {
    return std::tie(lhs.first, lhs.second) < std::tie(rhs.first, rhs.second);
  });
  for (const RotatedFaultEventFingerprint& outcomeFingerprint : outcomeFingerprints) {
    MixRotatedFingerprint(fingerprint, outcomeFingerprint.first);
    MixRotatedFingerprint(fingerprint, outcomeFingerprint.second);
  }
  return fingerprint;
}
