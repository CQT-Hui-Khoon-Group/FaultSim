////////////////////////////////////////////////////////////
/// @file test_rotated_surface_code.cpp
/// @brief Unit tests for RotatedSurfaceCode geometry, encoding, and decoding.
///
/// Validates rotated patch geometry, syndrome scheduling, logical readout and
/// minimum-weight perfect matching (MWPM) integration. Fault-outcome and cache tests check detector labels
/// and correction behavior for supported memory experiments.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Encoding/RotatedSurfaceCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Operations.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <future>
#include <gtest/gtest.h>
#include <iomanip>
#include <latch>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stim/search/graphlike/algo.h>
#include <stim/simulators/error_analyzer.h>
#include <stim/util_top/circuit_vs_tableau.h>
#include <stim/util_top/has_flow.h>
#include <stim/util_top/stabilizers_to_tableau.h>
#include <test_paths.hpp>
#include <unordered_map>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Squared-area Gram determinant at or below which a wall triangle counts as degenerate and is skipped.
////////////////////////////////////////////////////////////
constexpr double DEGENERATE_TRIANGLE_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Slack on the barycentric coordinates of a cap corner inside a wall triangle.
////////////////////////////////////////////////////////////
constexpr double BARYCENTRIC_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Largest squared distance between a cap corner and a wall triangle's plane counted as lying on the wall.
////////////////////////////////////////////////////////////
constexpr double PLANE_RESIDUAL_SQUARED_TOLERANCE = 1e-18;

////////////////////////////////////////////////////////////
/// @brief Y-boundary construction rejects unsupported or unrepresentable patch sizes.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, YTransitionValidatesDistance) {
  EXPECT_THROW(RotatedSurfaceCode::BuildYBoundaryTransition(1), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::BuildYBoundaryTransition(4), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::BuildYBoundaryTransition(65535), std::overflow_error);
}

////////////////////////////////////////////////////////////
/// @brief Ideal memory endpoints retain basis/sign and do not mutate any physical layer.
///
/// Concrete context determines boundaries independently of the display name. Ideal analytical
/// readout must terminate the volume even without a terminal physical M gate.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSpacetime, IdealMemoryBoundaries) {
  for (char axis : {'X', 'Y', 'Z'}) {
    for (bool positive : {false, true}) {
      SCOPED_TRACE(std::string(positive ? "+" : "-") + axis);
      const PauliEigenstate initial{{{0}, {axis, positive}}};
      const PauliOperator observable{false, {{{0}, axis}}};
      Noise noise("Depolarizing[CircuitLevel(0)]", {.001, .001, 1});
      Encoding encoding("RotatedSurfaceCode(3)");
      encoding().Initialize(
          {{"arbitrary-name", {{{"I", {{0}}}}}}},
          {{initial, {{observable, "arbitrary-name"}}}},
          noise,
          false,
          false,
          "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      noise.localization().ConstructNoiseMap(encoding, noise);
      const auto before = encoding().GetEncodedCircuit();
      const auto first = encoding().DescribeCircuit("arbitrary-name", noise, "StabilizerState");
      const auto second = encoding().DescribeCircuit("arbitrary-name", noise, "StabilizerState");
      EXPECT_EQ(before, encoding().GetEncodedCircuit());
      EXPECT_EQ(first.preparation, second.preparation);
      EXPECT_EQ(first.readout, second.readout);
      EXPECT_EQ(first.spacetimeCodeDistance, 3U);
      EXPECT_EQ(first.spacetimeReferenceRoundCycles, 8);
      EXPECT_EQ(first.circuitConfig, "arbitrary-name");
      EXPECT_EQ(first.noiseIdentifier, noise.GetNoiseIdentifier());
      EXPECT_EQ(first.noisePlacementIdentifier, noise.GetNoisePlacementIdentifier());
      EXPECT_TRUE(first.cachedPreparation);
      EXPECT_TRUE(first.idealReadout);
      std::size_t caps = 0;
      std::size_t idealSides = 0;
      double last = 0;
      for (const auto& face : first.spacetimeDefects) {
        caps += face.temporal;
        idealSides += (face.ideal && !face.temporal);
        if (face.temporal) {
          EXPECT_TRUE(face.ideal);
          if (axis == 'Y') {
            EXPECT_TRUE(face.type == 'X' || face.type == 'Z');
          } else {
            EXPECT_EQ(face.type, (axis == 'X') ? 'Z' : 'X');
          }
          if (face.label.starts_with("Preparation")) {
            EXPECT_NE(face.label.find(std::string(positive ? "+" : "-") + axis), std::string::npos);
          }
        }
        for (const auto& p : face.vertices) {
          last = std::max(last, p[2]);
        }
      }
      EXPECT_EQ(caps, (axis == 'Y') ? 4U : 2U);
      EXPECT_GT(idealSides, 0U);
      double depth = first.preparation.size() + first.readout.size();
      for (const auto& batch : first.batches) {
        depth += MaxDepth(batch);
      }
      EXPECT_EQ(last, depth);
      // Endpoint wrapping closes all corner lines without branches, including
      // the two diagonal pairings of ideal Y preparation/observation.
      std::map<std::array<double, 3>, std::set<std::array<double, 3>>> graph;
      for (const auto& face : first.spacetimeDefects) {
        if (face.type == 'Y' && !face.temporal) {
          for (std::size_t i = 1; i < face.vertices.size(); ++i) {
            graph[face.vertices[i - 1]].insert(face.vertices[i]);
            graph[face.vertices[i]].insert(face.vertices[i - 1]);
          }
        }
      }
      ASSERT_FALSE(graph.empty());
      for (const auto& [point, neighbors] : graph) {
        EXPECT_EQ(neighbors.size(), 2U);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Hadamard has four unbranched corner paths, including cap rims and transfers.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSpacetime, HadamardHasFourContinuousCornerPaths) {
  for (const int distance : {3, 5, 7}) {
    SCOPED_TRACE(distance);
    Noise noise("Depolarizing[CircuitLevel(0)]", {.001, .001, 1});
    Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
    const PauliEigenstate initial{{{0}, {'Z', true}}};
    const PauliOperator observable{false, {{{0}, 'X'}}};
    encoding().Initialize(
        {{"H", {{{"H", {{0}}}}}}}, {{initial, {{observable, "H"}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    const auto description = encoding().DescribeCircuit("H", noise, "StabilizerState");
    using Point = std::array<double, 3>;
    std::map<Point, std::set<Point>> graph;
    for (const auto& face : description.spacetimeDefects) {
      if (face.type == 'Y' && !face.temporal && !face.ideal) {
        for (std::size_t i = 1; i < face.vertices.size(); ++i) {
          graph[face.vertices[i - 1]].insert(face.vertices[i]);
          graph[face.vertices[i]].insert(face.vertices[i - 1]);
        }
      }
    }
    const double start = description.preparation.size();
    double end = start;
    for (const auto& batch : description.batches) {
      end += MaxDepth(batch);
    }
    std::set<Point> visited;
    std::size_t components = 0;
    for (const auto& [point, neighbors] : graph) {
      if (visited.contains(point)) {
        continue;
      }
      ++components;
      std::vector<Point> pending{point};
      std::size_t initialEnds = 0;
      std::size_t finalEnds = 0;
      while (!pending.empty()) {
        const auto p = pending.back();
        pending.pop_back();
        if (!visited.insert(p).second) {
          continue;
        }
        const auto& adjacent = graph.at(p);
        if (adjacent.size() == 1) {
          initialEnds += (p[2] == start);
          finalEnds += (p[2] == end);
        } else {
          EXPECT_EQ(adjacent.size(), 2U);
        }
        pending.insert(pending.end(), adjacent.begin(), adjacent.end());
      }
      EXPECT_EQ(initialEnds, 1U);
      EXPECT_EQ(finalEnds, 1U);
    }
    EXPECT_EQ(components, 4U);
  }
}

////////////////////////////////////////////////////////////
/// @brief Noisy memory boundaries use their physical schedule, with no invented ideal interval.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSpacetime, NoisyMemoryBoundaries) {
  for (char axis : {'X', 'Y', 'Z'}) {
    const PauliEigenstate initial{{{0}, {axis, true}}};
    const PauliOperator observable{false, {{{0}, axis}}};
    const CircuitLayout body{{{std::string("R") + axis, {{0}}}}, {{"I", {{0}}}}, {{std::string("M") + axis, {{0}}}}};
    Noise noise("Depolarizing[CircuitLevel(0)]", {.001, .001, 1});
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{"memory", body}}, {{initial, {{observable, "memory"}}}}, noise, true, true, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    const auto before = encoding().GetEncodedCircuit();
    const auto description = encoding().DescribeCircuit("memory", noise, "StabilizerState");
    EXPECT_EQ(before, encoding().GetEncodedCircuit());
    EXPECT_TRUE(description.preparation.empty());
    EXPECT_TRUE(description.readout.empty());
    EXPECT_FALSE(description.spacetimeDefects.empty());
    EXPECT_TRUE(
        std::none_of(description.spacetimeDefects.begin(), description.spacetimeDefects.end(), [](const auto& face) {
          return face.ideal;
        }));
    EXPECT_TRUE(
        std::any_of(description.spacetimeDefects.begin(), description.spacetimeDefects.end(), [](const auto& face) {
          return face.temporal;
        }));
  }
}

////////////////////////////////////////////////////////////
/// @brief Y consumption closes both diagonal pairings and has a solid mixed-basis cap.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSpacetime, YReadoutTopologyClosesWithoutBranchesOrCapHoles) {
  for (const int distance : {3, 5, 7}) {
    for (const bool noisy : {false, true}) {
      SCOPED_TRACE(std::to_string(distance) + (noisy ? " noisy Y" : " S"));
      Noise noise("Depolarizing[CircuitLevel(0)]", {.001, .001, 1});
      Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
      const PauliEigenstate initial{{{0}, {noisy ? 'Y' : 'X', true}}};
      const PauliOperator observable{false, {{{0}, 'Y'}}};
      const CircuitLayout circuit =
          (noisy ? CircuitLayout{{{"RY", {{0}}}}, {{"I", {{0}}}}, {{"MY", {{0}}}}} : CircuitLayout{{{"S", {{0}}}}});
      encoding().Initialize(
          {{"test", circuit}}, {{initial, {{observable, "test"}}}}, noise, noisy, noisy, "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      noise.localization().ConstructNoiseMap(encoding, noise);
      const auto d = encoding().DescribeCircuit("test", noise, "StabilizerState");
      using Point = std::array<double, 3>;
      std::map<Point, std::set<Point>> graph;
      std::map<double, double> capArea;
      for (const auto& f : d.spacetimeDefects) {
        if (f.type == 'Y' && !f.temporal) {
          for (std::size_t i = 1; i < f.vertices.size(); ++i) {
            graph[f.vertices[i - 1]].insert(f.vertices[i]);
            graph[f.vertices[i]].insert(f.vertices[i - 1]);
          }
        }
        if (f.label == "Mixed-basis Y readout") {
          ASSERT_EQ(f.vertices.size(), 3U);
          const auto& a = f.vertices[0];
          const auto& b = f.vertices[1];
          const auto& c = f.vertices[2];
          capArea[a[2]] += std::abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
        }
      }
      ASSERT_FALSE(graph.empty());
      for (const auto& [p, neighbors] : graph) {
        EXPECT_EQ(neighbors.size(), 2U);
      }
      ASSERT_FALSE(capArea.empty());
      for (const auto& [time, area] : capArea) {
        EXPECT_DOUBLE_EQ(area, distance * distance);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Partial observation leaves untouched logical outputs open; fidelity stays joint.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSpacetime, PartialAndJointObservation) {
  const CircuitLayout body{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
  const PauliEigenstate initial{{{0}, {'Z', true}}, {{1}, {'Z', true}}};
  for (const PauliOperator& observable :
       std::vector<PauliOperator>{{false, {{{0}, 'X'}}}, {true, {{{0}, 'X'}, {{1}, 'X'}}}, {false, {}}}) {
    Noise noise("Depolarizing[CodeCapacity]", {0, 0, 1});
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{"Bell", body}}, {{initial, {{observable, "Bell"}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    const auto d = encoding().DescribeCircuit("Bell", noise, "StabilizerState");
    std::size_t outputs = 0;
    for (const auto& face : d.spacetimeDefects) {
      if (face.temporal && face.ideal && !face.label.starts_with("Preparation")) {
        ++outputs;
        if (observable.second.empty()) {
          EXPECT_EQ(face.type, 'P');
        } else if (observable.second.size() == 2) {
          EXPECT_TRUE(face.label.starts_with("Joint Pauli observation factor"));
        }
      }
    }
    EXPECT_EQ(outputs, (observable.second.size() == 1) ? 1U : 2U);
  }
}

////////////////////////////////////////////////////////////
/// @brief Spacetime descriptions retain finalized physical timing without changing the circuit.
///
/// Derives geometry from compiled H/S and a two-block Clifford schedule. Boundaries, temporal caps and primitive-owned
/// domain walls are all
/// required. Repeated description requests must leave every physical layer intact.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, CompiledSpacetimeUsesPhysicalTiming) {
  for (const std::string operation : {"H", "S", "Bell"}) {
    SCOPED_TRACE(operation);
    const bool bell = (operation == "Bell");
    const CircuitLayout logical =
        (bell ? CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}} : CircuitLayout{{{operation, {{0}}}}});
    const auto stages = RotatedSurfaceCode::BuildCliffordSurgery(
        3, logical, bell ? std::vector<QubitCoordinates>{{0}, {1}} : std::vector<QubitCoordinates>{{0}});
    std::size_t depth = 0;
    std::size_t serialDepth = 0;
    std::vector<CircuitLayout> before;
    for (const auto& stage : stages) {
      depth += stage.circuit.size();
      serialDepth += stage.circuit.size() + stage.serialIdleCycles;
      before.push_back(stage.circuit);
    }
    EXPECT_GE(serialDepth, depth);
    if (!bell) {
      EXPECT_EQ(serialDepth, depth);  // A single logical input has no idle resource patch.
    }
    const auto defects = RotatedSurfaceCode::DescribeSurgerySpacetime(stages, {});
    ASSERT_FALSE(defects.empty());
    std::set<char> types;
    double last = 0;
    bool temporal = false;
    for (const auto& defect : defects) {
      types.insert(defect.type);
      temporal |= defect.temporal;
      for (const auto& point : defect.vertices) {
        EXPECT_GE(point[0], 0);
        EXPECT_GE(point[1], 0);
        EXPECT_GE(point[2], 0);
        EXPECT_LE(point[2], depth);
        last = std::max(last, point[2]);
      }
    }
    EXPECT_EQ(types, (std::set<char>{'X', 'Z', 'H', 'Y'}));
    EXPECT_TRUE(temporal);
    EXPECT_EQ(last, depth);
    if (operation == "S") {
      EXPECT_TRUE(std::any_of(defects.begin(), defects.end(), [&](const auto& face) {
        return face.temporal &&
            std::all_of(face.vertices.begin(), face.vertices.end(), [&](const auto& p) { return p[2] == depth; });
      }));  // The consumed Y branch remains present through its final readout layer.
    }
    if (operation == "H") {
      std::size_t firstSwap = 0;
      for (const auto& stage : stages) {
        if (stage.label == "H: physical return swap") {
          break;
        }
        firstSwap += stage.circuit.size();
      }
      for (const auto& face : defects) {
        if (face.temporal) {
          for (const auto& p : face.vertices) {
            EXPECT_LT(p[2], firstSwap);  // SWAP destinations are not new logical preparations.
          }
        }
      }
    }
    for (std::size_t stage = 0; stage < stages.size(); ++stage) {
      EXPECT_EQ(stages[stage].circuit, before[stage]);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Microscopic corner omissions are hidden and SWAP motion has continuous sloped walls.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSpacetime, MovingCornersAndTransferredSites) {
  for (const int d : {3, 5, 7}) {
    const auto stages = RotatedSurfaceCode::BuildHadamardSurgery(d);
    const auto first = RotatedSurfaceCode::DescribeSurgerySpacetime({stages.front()}, {});
    for (const auto point : std::array<std::array<double, 2>, 2>{{{d * 1.0, .5}, {d - .5, 0.0}}}) {
      EXPECT_TRUE(std::any_of(first.begin(), first.end(), [&](const auto& face) {
        if (face.temporal || face.type != 'X') {
          return false;
        }
        double minX = 1e9;
        double maxX = -1e9;
        double minY = 1e9;
        double maxY = -1e9;
        for (const auto& p : face.vertices) {
          minX = std::min(minX, p[0]);
          maxX = std::max(maxX, p[0]);
          minY = std::min(minY, p[1]);
          maxY = std::max(maxY, p[1]);
        }
        return point[0] >= minX && point[0] <= maxX && point[1] >= minY && point[1] <= maxY;
      }));
    }
    for (std::size_t i = 1; i < stages.size(); ++i) {
      if (stages[i].label == "H: physical return swap") {
        const auto faces = RotatedSurfaceCode::DescribeSurgerySpacetime({stages[i]}, {stages[i - 1]});
        std::array<double, 2> lo{1e9, 1e9};
        std::array<double, 2> hi{-1e9, -1e9};
        for (const auto* stage : {&stages[i - 1], &stages[i]}) {
          for (const auto& q : stage->data) {
            for (std::size_t j = 0; j < 2; ++j) {
              lo[j] = std::min(lo[j], (q[j] - 1.) / 2);
              hi[j] = std::max(hi[j], (q[j] + 1.) / 2);
            }
          }
        }
        std::size_t slopes = 0;
        std::size_t twists = 0;
        for (const auto& face : faces) {
          EXPECT_FALSE(face.temporal);
          if (face.label == "Physical transfer") {
            if (face.type == 'Y') {
              ++twists;
            } else {
              ++slopes;
            }
            EXPECT_EQ(face.vertices.front()[2], 0);
            EXPECT_EQ(face.vertices.back()[2], 4);
            EXPECT_NE(face.vertices.front()[1], face.vertices.back()[1]);
          }
          for (const auto& p : face.vertices) {
            for (std::size_t j = 0; j < 2; ++j) {
              EXPECT_GE(p[j], lo[j]);
              EXPECT_LE(p[j], hi[j]);
            }
          }
        }
        EXPECT_EQ(slopes, 4U);
        EXPECT_EQ(twists, 4U);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Prefix measurements close the outgoing volume exactly at the cap.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSpacetime, PrefixReadoutClosesVolume) {
  const auto stages = RotatedSurfaceCode::BuildHadamardSurgery(3);
  const auto faces = RotatedSurfaceCode::DescribeSurgerySpacetime(stages, {});
  for (const auto& cap : faces) {
    if (!cap.temporal || cap.vertices.size() != 4 || cap.vertices.front()[2] == 0) {
      continue;
    }
    // Every cap corner must meet a spatial wall at that exact cycle, so no cap floats above the volume.
    for (const auto& corner : cap.vertices) {
      EXPECT_TRUE(
          std::any_of(
              faces.begin(),
              faces.end(),
              [&](const auto& wall) {
                if (wall.temporal || (wall.type != 'X' && wall.type != 'Z') || wall.vertices.size() != 4) {
                  return false;
                }
                for (std::size_t k = 1; k < 3; ++k) {
                  std::array<double, 3> u{};
                  std::array<double, 3> v{};
                  std::array<double, 3> w{};
                  for (std::size_t j = 0; j < 3; ++j) {
                    u[j] = wall.vertices[k][j] - wall.vertices[0][j];
                    v[j] = wall.vertices[k + 1][j] - wall.vertices[0][j];
                    w[j] = corner[j] - wall.vertices[0][j];
                  }
                  const auto Dot = [](const auto& a, const auto& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
                  const double uu = Dot(u, u), uv = Dot(u, v), vv = Dot(v, v), uw = Dot(u, w), vw = Dot(v, w);
                  const double denominator = uu * vv - uv * uv;
                  if (denominator <= DEGENERATE_TRIANGLE_TOLERANCE) {
                    continue;
                  }
                  const double a = (vv * uw - uv * vw) / denominator;
                  const double b = (uu * vw - uv * uw) / denominator;
                  double residual = 0;
                  for (std::size_t j = 0; j < 3; ++j) {
                    residual += std::pow(w[j] - a * u[j] - b * v[j], 2);
                  }
                  if (a >= -BARYCENTRIC_TOLERANCE && b >= -BARYCENTRIC_TOLERANCE &&
                      a + b <= 1 + BARYCENTRIC_TOLERANCE && residual < PLANE_RESIDUAL_SQUARED_TOLERANCE) {
                    return true;
                  }
                }
                return false;
              }))
          << "Detached cap corner at " << corner[0] << ',' << corner[1] << ',' << corner[2];
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Hadamard deformation retains local physical motion and restores the input data footprint.
///
/// Every two-qubit operation is a nearest-neighbor CNOT and each physical layer
/// uses a site at most once. Boundary holds retain distance rounds.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, HadamardStagesPreserveLocalGeometry) {
  EXPECT_THROW(RotatedSurfaceCode::BuildHadamardSurgery(1), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::BuildHadamardSurgery(4), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::BuildHadamardSurgery(16385), std::overflow_error);
  for (const std::size_t distance : {3, 5, 7}) {
    SCOPED_TRACE(distance);
    const auto stages = RotatedSurfaceCode::BuildHadamardSurgery(distance);
    ASSERT_EQ(stages.size(), 3 * distance + 4);
    EXPECT_EQ(stages[distance - 1].data.size(), 2 * distance * distance - 1);
    EXPECT_EQ(stages[2 * distance - 1].data.size(), 2 * distance * distance);
    std::set<QubitCoordinates> expected;
    for (std::uint16_t x = 1; x < 2 * distance; x += 2) {
      for (std::uint16_t y = 2 * distance + 1; y < 4 * distance; y += 2) {
        expected.insert({x, y});
      }
    }
    EXPECT_EQ((std::set<QubitCoordinates>(stages.back().data.begin(), stages.back().data.end())), expected);
    std::map<QubitCoordinates, std::set<QubitCoordinates>> neighbors;
    for (const auto& stage : stages) {
      ASSERT_GE(stage.circuit.size(), 6);
      for (const auto& check : stage.checks) {
        EXPECT_GE(check.support.size(), 2);
        EXPECT_LE(check.support.size(), 4);
        EXPECT_EQ(check.support.size(), check.scheduleOrder.size());
        const auto& readout = stage.circuit.back().at((check.pauliType == 'X') ? "MX" : "MZ");
        EXPECT_NE(std::find(readout.begin(), readout.end(), check.ancilla), readout.end());
      }
      for (const auto& layer : stage.circuit) {
        std::set<QubitCoordinates> occupied;
        for (const auto& [operation, targets] : layer) {
          for (const auto& target : targets) {
            ASSERT_TRUE(occupied.insert(target).second) << stage.label << ' ' << operation;
          }
          if (TWO_QUBIT_OPERATIONS.contains(operation)) {
            ASSERT_EQ(operation, "CNOT");
            ASSERT_EQ(targets.size() % 2, 0);
            for (std::size_t i = 0; i < targets.size(); i += 2) {
              const auto& a = targets[i];
              const auto& b = targets[i + 1];
              EXPECT_EQ(std::abs(static_cast<int>(a[0]) - b[0]), 1);
              EXPECT_EQ(std::abs(static_cast<int>(a[1]) - b[1]), 1);
              neighbors[a].insert(b);
              neighbors[b].insert(a);
            }
          }
        }
      }
    }
    for (const auto& [site, adjacent] : neighbors) {
      EXPECT_LE(adjacent.size(), 4);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Compiled H, S, Bell and S-CX-St circuits use only their live data and primitive workspace.
///
/// No stage is a resource patch, only two-block circuits prepare a CNOT X ancilla, and one-block
/// circuits add no serial idle cycles. Every emitted layer is conflict-free on a degree-four
/// nearest-neighbor grid, including concurrent idle checks.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, CliffordSurgeryUsesOnlyLiveDataAndPrimitiveWorkspace) {
  EXPECT_THROW(RotatedSurfaceCode::BuildPhaseSurgery(2), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::BuildPhaseSurgery(16385), std::overflow_error);
  for (const std::size_t d : {3, 5, 7}) {
    for (const std::string name : {"H", "S", "Bell", "S-CX-St"}) {
      SCOPED_TRACE(d);
      SCOPED_TRACE(name);
      const bool two = (name == "Bell" || name == "S-CX-St");
      const CircuitLayout logical =
          ((name == "Bell")          ? CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}}
               : (name == "S-CX-St") ? CircuitLayout{{{"S", {{0}}}}, {{"CNOT", {{1}, {0}}}}, {{"St", {{1}}}}}
                                     : CircuitLayout{{{name, {{0}}}}});
      const auto stages = RotatedSurfaceCode::BuildCliffordSurgery(
          d, logical, two ? std::vector<QubitCoordinates>{{0}, {1}} : std::vector<QubitCoordinates>{{0}});
      EXPECT_EQ(stages.back().data.size(), (two ? 2 : 1) * d * d);
      EXPECT_EQ(stages.back().checks.size(), (two ? 2 : 1) * (d * d - 1));
      std::size_t cnots = 0;
      std::size_t idle = 0;
      std::map<QubitCoordinates, std::set<QubitCoordinates>> neighbors;
      for (const auto& stage : stages) {
        cnots += (stage.label == "CNOT: prepare X ancilla");
        idle += stage.serialIdleCycles;
        EXPECT_EQ(stage.label.find("resource"), std::string::npos);
        if (name == "S") {
          EXPECT_LE(stage.data.size(), (2 * d + 1) * d);
        }
        for (const auto& layer : stage.circuit) {
          std::set<QubitCoordinates> occupied;
          for (const auto& [gate, targets] : layer) {
            for (const auto& q : targets) {
              ASSERT_TRUE(occupied.insert(q).second) << stage.label << ' ' << gate;
            }
            if (!TWO_QUBIT_OPERATIONS.contains(gate)) {
              continue;
            }
            ASSERT_EQ(targets.size() % 2, 0);
            for (std::size_t i = 0; i < targets.size(); i += 2) {
              const auto& a = targets[i];
              const auto& b = targets[i + 1];
              EXPECT_EQ(std::abs(static_cast<int>(a[0]) - b[0]), 1);
              EXPECT_EQ(std::abs(static_cast<int>(a[1]) - b[1]), 1);
              neighbors[a].insert(b);
              neighbors[b].insert(a);
            }
          }
        }
      }
      EXPECT_EQ(cnots, two ? 1 : 0);
      if (!two) {
        EXPECT_EQ(idle, 0);
      }
      for (const auto& [q, adjacent] : neighbors) {
        EXPECT_LE(adjacent.size(), 4);
      }
      if (name == "S") {
        EXPECT_EQ(stages.size(), d + d / 2 + 3);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief H, S and CNOT surgery implement every logical generator with signed byproducts.
///
/// Checks the entire physical schedule on arbitrary input states using the exact unsigned flow verification of
/// Stim, a stabilizer-circuit simulator, then checks the resolved sign with 256 fixed-
/// seed trials. Geometry tests and independent circuit-noise distance diagnostics
/// cover locality and protection separately from this logical-action contract.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, CliffordStagesPreserveSignedLogicalAction) {
  constexpr auto width = stim::MAX_BITWORD_WIDTH;
  for (const std::size_t distance : {3, 5, 7}) {
    for (const std::string logicalOperation : {"H", "CNOT", "S"}) {
      const bool cnot = (logicalOperation == "CNOT");
      const bool phase = (logicalOperation == "S");
      SCOPED_TRACE(distance);
      SCOPED_TRACE(logicalOperation);
      CircuitLayout physical;
      const auto stages =
          (cnot        ? RotatedSurfaceCode::BuildCnotSurgery(distance)
               : phase ? RotatedSurfaceCode::BuildPhaseSurgery(distance)
                       : RotatedSurfaceCode::BuildHadamardSurgery(distance));
      for (const auto& stage : stages) {
        physical.insert(physical.end(), stage.circuit.begin(), stage.circuit.end());
      }
      std::map<QubitCoordinates, std::size_t> indices;
      for (const auto& layer : physical) {
        for (const auto& [operation, targets] : layer) {
          for (const auto& target : targets) {
            indices.try_emplace(target, indices.size());
          }
        }
      }
      std::map<std::pair<std::uint64_t, QubitCoordinates>, std::int32_t> measured;
      std::ostringstream text;
      for (std::size_t cycle = 0; cycle < physical.size(); ++cycle) {
        for (const auto& [operation, targets] : physical[cycle]) {
          text
              << ((operation == "CNOT")         ? "CX"
                      : (operation == "SqrtXt") ? "SQRT_X_DAG"
                      : (operation == "SqrtX")  ? "SQRT_X"
                                                : operation);
          for (const auto& target : targets) {
            text << ' ' << indices.at(target);
            if (operation[0] == 'M') {
              measured.emplace(std::pair{cycle, target}, measured.size());
            }
          }
          text << '\n';
        }
        text << "TICK\n";
      }
      const stim::Circuit circuit(text.str());
      std::vector<stim::Flow<width>> flows;
      for (std::size_t generator = 0; generator < (cnot ? 4U : 2U); ++generator) {
        const char axis = ((generator % 2 == 0) ? 'X' : 'Z');
        PauliOperator input{false, {}};
        PauliOperator output{false, {}};
        for (std::uint16_t i = 1; i < 2 * distance; i += 2) {
          if (cnot || phase) {
            const auto offset = static_cast<std::uint16_t>(2 * distance + 2);
            const QubitCoordinates control = ((axis == 'X') ? QubitCoordinates{i, 1} : QubitCoordinates{1, i});
            const QubitCoordinates target{
                static_cast<std::uint16_t>(control[0] + offset), static_cast<std::uint16_t>(control[1] + offset)};
            const auto& source = ((generator < 2) ? control : target);
            input.second[source] = axis;
            output.second[source] = axis;
            if (cnot && generator == 0) {
              output.second[target] = axis;
            }
            if (cnot && generator == 3) {
              output.second[control] = axis;
            }
            if (phase && axis == 'X') {
              output.second[{1, 1}] = 'Y';
              if (i > 1) {
                output.second[{1, i}] = 'Z';
              }
            }
            continue;
          }
          const QubitCoordinates row{i, static_cast<std::uint16_t>(2 * distance + 1)};
          const QubitCoordinates column{
              static_cast<std::uint16_t>(2 * distance - 1), static_cast<std::uint16_t>(2 * distance + i)};
          input.second[(axis == 'X') ? row : column] = axis;
          output.second[(axis == 'X') ? column : row] = ((axis == 'X') ? 'Z' : 'X');
        }
        const auto resolved = RotatedSurfaceCode::GetSurgeryMeasurementParity(physical, input, output);
        stim::PauliString<width> start(indices.size());
        stim::PauliString<width> end(indices.size());
        for (const auto& [coordinate, letter] : input.second) {
          start.xs[indices.at(coordinate)] = (letter == 'X' || letter == 'Y');
          start.zs[indices.at(coordinate)] = (letter == 'Z' || letter == 'Y');
        }
        for (const auto& [coordinate, letter] : output.second) {
          end.xs[indices.at(coordinate)] = (letter == 'X' || letter == 'Y');
          end.zs[indices.at(coordinate)] = (letter == 'Z' || letter == 'Y');
        }
        start.sign = resolved.negative;
        std::vector<std::int32_t> parity;
        for (const auto& record : resolved.measurements) {
          parity.push_back(measured.at(record));
        }
        flows.push_back({start, end, parity, {}});
      }
      EXPECT_EQ(
          stim::check_if_circuit_has_unsigned_stabilizer_flows<width>(circuit, flows),
          std::vector<bool>(flows.size(), true));
      std::mt19937_64 rng(104729);
      EXPECT_EQ(
          stim::sample_if_circuit_has_stabilizer_flows<width>(256, rng, circuit, flows),
          std::vector<bool>(flows.size(), true));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Lattice-surgery detectors retain deterministic signs across random merge outcomes.
///
/// Ideal input checks are prepared independently from the physical schedule.
/// Exact unsigned flows and fixed-seed signed checks cover every emitted detector
/// and open terminal reference for H, S, CNOT and direct Y preparation, including products of checks
/// that survive a boundary change only jointly. Independent circuit-noise graphs
/// must retain distance three for every logical generator. All individual error
/// signatures, including non-graphlike ones, must also exclude one- and two-fault
/// logical paths. Artificial components from matching-graph decomposition are
/// not physical fault mechanisms and must not be used for this distance test.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, DetectorProductsAndTerminalReferencesAreSignedFlows) {
  constexpr auto width = stim::MAX_BITWORD_WIDTH;
  for (const std::string operation : {"H", "S", "CNOT", "RY"}) {
    SCOPED_TRACE(operation);
    const auto stages =
        ((operation == "H")        ? RotatedSurfaceCode::BuildHadamardSurgery(3)
             : (operation == "S")  ? RotatedSurfaceCode::BuildPhaseSurgery(3)
             : (operation == "RY") ? RotatedSurfaceCode::BuildYPreparationSurgery(3)
                                   : RotatedSurfaceCode::BuildCnotSurgery(3));
    std::vector<PauliOperator> initial;
    for (const auto& check : stages.back().checks) {
      PauliOperator pauli{false, {}};
      for (const auto& site : check.support) {
        pauli.second[site] = check.pauliType;
      }
      if (operation != "RY") {
        initial.push_back(std::move(pauli));
      }
    }
    const auto model = RotatedSurfaceCode::BuildSurgeryDetectorModel(stages, initial);
    ASSERT_FALSE(model.detectors.empty());
    ASSERT_EQ(model.outputChecks.size(), stages.back().checks.size());
    std::map<QubitCoordinates, std::size_t> indices;
    CircuitLayout physical;
    for (const auto& stage : stages) {
      physical.insert(physical.end(), stage.circuit.begin(), stage.circuit.end());
      for (const auto& layer : stage.circuit) {
        for (const auto& [name, targets] : layer) {
          for (const auto& site : targets) {
            indices.try_emplace(site, indices.size());
          }
        }
      }
    }
    auto Convert = [&](const PauliOperator& pauli) {
      stim::PauliString<width> value(indices.size());
      value.sign = pauli.first;
      for (const auto& [site, axis] : pauli.second) {
        value.xs[indices.at(site)] = (axis == 'X' || axis == 'Y');
        value.zs[indices.at(site)] = (axis == 'Z' || axis == 'Y');
      }
      return value;
    };
    std::vector<stim::PauliString<width>> checks;
    for (const auto& pauli : initial) {
      checks.push_back(Convert(pauli));
    }
    std::ostringstream text;
    text << "R";
    for (std::size_t i = 0; i < indices.size(); ++i) {
      text << ' ' << i;
    }
    text << '\n';
    if (!checks.empty()) {
      text << stim::tableau_to_circuit(stim::stabilizers_to_tableau(checks, false, true, false), "elimination");
    }
    text << '\n';
    std::map<std::pair<std::uint64_t, QubitCoordinates>, std::int32_t> records;
    for (std::size_t cycle = 0; cycle < physical.size(); ++cycle) {
      for (const auto& [name, targets] : physical[cycle]) {
        text << ((name == "CNOT") ? "CX" : (name == "SqrtXt") ? "SQRT_X_DAG" : (name == "SqrtX") ? "SQRT_X" : name);
        for (const auto& site : targets) {
          text << ' ' << indices.at(site);
          if (name[0] == 'M') {
            records.emplace(std::pair{cycle, site}, records.size());
          }
        }
        text << '\n';
      }
    }
    std::vector<stim::Flow<width>> flows;
    auto Append = [&](const PauliOperator& output, const RotatedMeasurementParity& parity) {
      stim::PauliString<width> input(indices.size());
      input.sign = parity.negative;
      std::vector<std::int32_t> measured;
      for (const auto& record : parity.measurements) {
        measured.push_back(records.at(record));
      }
      flows.push_back({input, Convert(output), measured, {}});
    };
    for (const auto& detector : model.detectors) {
      Append({false, {}}, detector);
    }
    for (const auto& [pauli, parity] : model.outputChecks) {
      Append(pauli, parity);
    }
    const stim::Circuit circuit(text.str());
    EXPECT_EQ(
        stim::check_if_circuit_has_unsigned_stabilizer_flows<width>(circuit, flows),
        std::vector<bool>(flows.size(), true));
    std::mt19937_64 rng(913);
    EXPECT_EQ(
        stim::sample_if_circuit_has_stabilizer_flows<width>(256, rng, circuit, flows),
        std::vector<bool>(flows.size(), true));

    for (std::size_t generator = 0; generator < ((operation == "CNOT")     ? 4U
                                                     : (operation == "RY") ? 1U
                                                                           : 2U);
         ++generator) {
      const char axis = ((generator % 2 == 0) ? 'X' : 'Z');
      SCOPED_TRACE(generator);
      PauliOperator input{false, {}}, output{false, {}};
      for (std::uint16_t i = 1; i < 6; i += 2) {
        if (operation == "H") {
          input
              .second[(axis == 'X') ? QubitCoordinates{i, 7} : QubitCoordinates{5, static_cast<std::uint16_t>(6 + i)}] =
              axis;
          output
              .second[(axis == 'X') ? QubitCoordinates{5, static_cast<std::uint16_t>(6 + i)} : QubitCoordinates{i, 7}] =
              ((axis == 'X') ? 'Z' : 'X');
        } else {
          const std::uint16_t offset = ((generator >= 2) ? 8 : 0);
          input.second
              [(axis == 'X')
                   ? QubitCoordinates{static_cast<std::uint16_t>(i + offset), static_cast<std::uint16_t>(1 + offset)}
                   : QubitCoordinates{static_cast<std::uint16_t>(1 + offset), static_cast<std::uint16_t>(i + offset)}] =
              axis;
          output = input;
        }
      }
      if (operation == "S" && axis == 'X') {
        output.second[{1, 1}] = 'Y';
        output.second[{1, 3}] = output.second[{1, 5}] = 'Z';
      }
      if (operation == "CNOT" && generator == 0) {
        for (std::uint16_t i = 1; i < 6; i += 2) {
          output.second[{static_cast<std::uint16_t>(8 + i), 9}] = 'X';
        }
      }
      if (operation == "CNOT" && generator == 3) {
        for (std::uint16_t i = 1; i < 6; i += 2) {
          output.second[{1, i}] = 'Z';
        }
      }
      if (operation == "RY") {
        input = {false, {}};
        output = {false, {{{1, 1}, 'Y'}, {{3, 1}, 'Z'}, {{5, 1}, 'Z'}, {{1, 3}, 'X'}, {{1, 5}, 'X'}}};
      }
      const auto logical = RotatedSurfaceCode::GetSurgeryMeasurementParity(physical, input, output);
      auto preparedChecks = checks;
      if (!input.second.empty()) {
        preparedChecks.push_back(Convert(input));
      }
      std::ostringstream noisy;
      if (!preparedChecks.empty()) {
        noisy << stim::tableau_to_circuit(
                     stim::stabilizers_to_tableau(preparedChecks, false, true, false), "elimination")
              << '\n';
      }
      for (const auto& layer : physical) {
        std::set<QubitCoordinates> idle;
        for (const auto& [site, index] : indices) {
          idle.insert(site);
        }
        for (const auto& [name, targets] : layer) {
          const auto noiseName = (TWO_QUBIT_OPERATIONS.contains(name) ? "DEPOLARIZE2(0.001)" : "DEPOLARIZE1(0.001)");
          const auto Emit = [&](const std::string& gate) {
            noisy << gate;
            for (const auto& site : targets) {
              noisy << ' ' << indices.at(site);
            }
            noisy << '\n';
          };
          if (name[0] == 'M') {
            Emit(noiseName);
          }
          Emit((name == "CNOT") ? "CX" : (name == "SqrtXt") ? "SQRT_X_DAG" : (name == "SqrtX") ? "SQRT_X" : name);
          if (name[0] != 'M') {
            Emit(noiseName);
          }
          for (const auto& site : targets) {
            idle.erase(site);
          }
        }
        if (!idle.empty()) {
          noisy << "DEPOLARIZE1(0.001)";
          for (const auto& site : idle) {
            noisy << ' ' << indices.at(site);
          }
          noisy << '\n';
        }
        noisy << "TICK\n";
      }
      std::size_t measuredCount = records.size();
      const auto EmitParity = [&](const RotatedMeasurementParity& parity) {
        for (const auto& term : parity.measurements) {
          noisy << " rec[" << static_cast<std::int64_t>(records.at(term)) - static_cast<std::int64_t>(measuredCount)
                << ']';
        }
      };
      const auto Measure = [&](const PauliOperator& pauli) {
        noisy << "MPP ";
        bool first = true;
        for (const auto& [site, letter] : pauli.second) {
          noisy << (first ? "" : "*") << letter << indices.at(site);
          first = false;
        }
        noisy << '\n';
        ++measuredCount;
      };
      for (const auto& detector : model.detectors) {
        noisy << "DETECTOR";
        EmitParity(detector);
        noisy << '\n';
      }
      for (const auto& [pauli, parity] : model.outputChecks) {
        Measure(pauli);
        noisy << "DETECTOR rec[-1]";
        EmitParity(parity);
        noisy << '\n';
      }
      Measure(output);
      noisy << "OBSERVABLE_INCLUDE(0) rec[-1]";
      EmitParity(logical);
      noisy << '\n';
      const auto errorModel = stim::ErrorAnalyzer::circuit_to_detector_error_model(
          stim::Circuit(noisy.str()), false, true, false, 0.0, false, false);
      const auto shortest = stim::shortest_graphlike_undetectable_logical_error(errorModel, true);
      EXPECT_EQ(shortest.instructions.size(), 3) << shortest << "\nCircuit under test:\n" << noisy.str();
      std::map<std::vector<std::uint64_t>, bool> signatures;
      signatures.emplace(std::vector<std::uint64_t>{}, false);
      errorModel.iter_flatten_error_instructions([&](const stim::DemInstruction& error) {
        std::vector<std::uint64_t> detectors;
        bool logicalFlip = false;
        for (const auto target : error.target_data) {
          if (target.is_relative_detector_id()) {
            detectors.push_back(target.data);
          } else if (target.is_observable_id()) {
            logicalFlip = !logicalFlip;
          }
        }
        std::sort(detectors.begin(), detectors.end());
        const auto [found, inserted] = signatures.emplace(detectors, logicalFlip);
        EXPECT_TRUE(inserted || found->second == logicalFlip)
            << "One or two physical faults have zero syndrome and opposite logical parity";
      });
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief CNOT surgery uses a degree-four grid and releases its measured ancilla patch.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, CnotStagesPreserveLocalGeometry) {
  EXPECT_THROW(RotatedSurfaceCode::BuildCnotSurgery(2), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::BuildCnotSurgery(16385), std::overflow_error);
  for (const std::size_t distance : {3, 5, 7}) {
    SCOPED_TRACE(distance);
    const auto stages = RotatedSurfaceCode::BuildCnotSurgery(distance);
    ASSERT_EQ(stages.size(), 3 * distance + 3);
    EXPECT_EQ(stages.front().data.size(), 3 * distance * distance);
    EXPECT_EQ(stages.back().data.size(), 2 * distance * distance);
    EXPECT_EQ(stages.back().checks.size(), 2 * (distance * distance - 1));
    std::map<QubitCoordinates, std::set<QubitCoordinates>> neighbors;
    for (const auto& stage : stages) {
      for (const auto& layer : stage.circuit) {
        std::set<QubitCoordinates> occupied;
        for (const auto& [operation, targets] : layer) {
          for (const auto& target : targets) {
            EXPECT_TRUE(occupied.insert(target).second) << stage.label << ' ' << operation;
          }
          if (!TWO_QUBIT_OPERATIONS.contains(operation)) {
            continue;
          }
          ASSERT_EQ(operation, "CNOT");
          ASSERT_EQ(targets.size() % 2, 0);
          for (std::size_t i = 0; i < targets.size(); i += 2) {
            const auto& a = targets[i];
            const auto& b = targets[i + 1];
            EXPECT_EQ(std::abs(static_cast<int>(a[0]) - b[0]), 1);
            EXPECT_EQ(std::abs(static_cast<int>(a[1]) - b[1]), 1);
            neighbors[a].insert(b);
            neighbors[b].insert(a);
          }
        }
      }
    }
    for (const auto& [site, adjacent] : neighbors) {
      EXPECT_LE(adjacent.size(), 4);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Exact flow elimination retains Clifford signs, random records and impossible-flow errors.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, SurgeryParityResolvesSignsWithoutPostselection) {
  const PauliOperator identity{false, {}};
  const PauliOperator x{false, {{{0}, 'X'}}};
  const PauliOperator y{false, {{{0}, 'Y'}}};
  const PauliOperator z{false, {{{0}, 'Z'}}};
  const auto h = RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"H", {{0}}}}}, x, z);
  EXPECT_FALSE(h.negative);
  EXPECT_TRUE(h.measurements.empty());
  const auto s = RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"S", {{0}}}}}, y, x);
  EXPECT_TRUE(s.negative);
  EXPECT_TRUE(s.measurements.empty());
  const auto reset = RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"RZ", {{0}}}}}, identity, z);
  EXPECT_FALSE(reset.negative);
  EXPECT_TRUE(reset.measurements.empty());
  const auto readout = RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"H", {{0}}}}, {{"MZ", {{0}}}}}, x, identity);
  EXPECT_FALSE(readout.negative);
  ASSERT_EQ(readout.measurements.size(), 1);
  EXPECT_EQ(readout.measurements.front(), (std::pair<std::uint64_t, QubitCoordinates>{1, {0}}));
  const auto untouched = RotatedSurfaceCode::GetSurgeryMeasurementParity({}, x, x);
  EXPECT_FALSE(untouched.negative);
  EXPECT_TRUE(untouched.measurements.empty());
  EXPECT_THROW(RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"MZ", {{0}}}}}, x, identity), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"RZ", {{0}}}}}, x, x), std::invalid_argument);
  EXPECT_THROW(
      RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"H", {{0}}}, {"S", {{0}}}}}, x, z), std::invalid_argument);
  EXPECT_THROW(RotatedSurfaceCode::GetSurgeryMeasurementParity({{{"CNOT", {{0}}}}}, x, z), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The Y transition is conflict-free on a degree-four rotated square grid.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, YTransitionUsesOnlyNearestNeighbors) {
  for (const std::size_t distance : {3, 5, 7}) {
    SCOPED_TRACE(distance);
    const auto circuit = RotatedSurfaceCode::BuildYBoundaryTransition(distance);
    ASSERT_EQ(circuit.size(), 8);
    std::map<QubitCoordinates, std::set<QubitCoordinates>> neighbors;
    std::set<QubitCoordinates> sites;
    for (const auto& layer : circuit) {
      std::set<QubitCoordinates> occupied;
      for (const auto& [operation, targets] : layer) {
        ASSERT_TRUE(SINGLE_QUBIT_OPERATIONS.contains(operation) || TWO_QUBIT_OPERATIONS.contains(operation));
        for (const auto& target : targets) {
          ASSERT_EQ(target.size(), 2);
          EXPECT_TRUE(occupied.insert(target).second) << operation;
          sites.insert(target);
        }
        if (TWO_QUBIT_OPERATIONS.contains(operation)) {
          ASSERT_EQ(targets.size() % 2, 0);
          for (std::size_t index = 0; index < targets.size(); index += 2) {
            const auto& a = targets[index];
            const auto& b = targets[index + 1];
            EXPECT_EQ(std::abs(static_cast<int>(a[0]) - b[0]), 1);
            EXPECT_EQ(std::abs(static_cast<int>(a[1]) - b[1]), 1);
            neighbors[a].insert(b);
            neighbors[b].insert(a);
          }
        }
      }
    }
    EXPECT_EQ(sites.size(), 2 * distance * distance + distance - 2);
    for (const auto& [site, adjacent] : neighbors) {
      EXPECT_LE(adjacent.size(), 4);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The transition and complete Y readout retain signed logical parity in every branch.
///
/// Stim's exact unsigned flow check verifies arbitrary input states; a fixed-seed
/// 256-shot signed check also tests the parity constant (false acceptance at most
/// 2^-256 for an incorrect sign/flow). This does not certify the fault distance
/// of a complete Y-readout or S-teleportation protocol.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, YTransitionPreservesSignedLogicalParity) {
  constexpr auto width = stim::MAX_BITWORD_WIDTH;
  for (const std::size_t distance : {3, 5, 7}) {
    for (const bool complete : {false, true}) {
      SCOPED_TRACE(distance);
      SCOPED_TRACE(complete);
      auto physical = RotatedSurfaceCode::BuildYBoundaryTransition(distance);
      if (complete) {
        physical.clear();
        const auto stages = RotatedSurfaceCode::BuildYReadoutSurgery(distance);
        ASSERT_EQ(stages.size(), distance / 2 + 2);
        EXPECT_TRUE(stages.back().data.empty());
        EXPECT_TRUE(stages.back().checks.empty());
        for (const auto& stage : stages) {
          physical.insert(physical.end(), stage.circuit.begin(), stage.circuit.end());
        }
      }
      std::map<QubitCoordinates, std::size_t> indices;
      for (const auto& layer : physical) {
        for (const auto& [operation, targets] : layer) {
          for (const auto& target : targets) {
            indices.try_emplace(target, indices.size());
          }
        }
      }
      std::ostringstream text;
      std::vector<std::int32_t> parity;
      std::map<std::pair<std::uint64_t, QubitCoordinates>, std::int32_t> measurementIndices;
      std::int32_t measurement = 0;
      for (std::size_t cycle = 0; cycle < physical.size(); ++cycle) {
        for (const auto& [operation, targets] : physical[cycle]) {
          const auto name = ((operation == "CNOT") ? "CX" : (operation == "SqrtX") ? "SQRT_X" : operation);
          text << name;
          for (const auto& target : targets) {
            text << ' ' << indices.at(target);
            if (operation[0] == 'M') {
              measurementIndices.emplace(std::pair{cycle, target}, measurement);
              if (cycle == 7 && (operation == "MX" || operation == "MY")) {
                parity.push_back(measurement);
              }
              ++measurement;
            }
          }
          text << '\n';
        }
        text << "TICK\n";
      }
      stim::PauliString<width> input(indices.size());
      const auto corner = indices.at({1, 1});
      input.xs[corner] = true;
      input.zs[corner] = true;
      for (std::uint16_t site = 3; site < 2 * distance; site += 2) {
        input.zs[indices.at({site, 1})] = true;
        input.xs[indices.at({1, site})] = true;
      }
      const std::vector<stim::Flow<width>> flows{{input, stim::PauliString<width>(indices.size()), parity, {}}};
      const stim::Circuit circuit(text.str());
      EXPECT_EQ(stim::check_if_circuit_has_unsigned_stabilizer_flows<width>(circuit, flows), std::vector<bool>{true});
      std::mt19937_64 rng(7919);
      EXPECT_EQ(stim::sample_if_circuit_has_stabilizer_flows<width>(256, rng, circuit, flows), std::vector<bool>{true});
      PauliOperator logicalY{false, {{{1, 1}, 'Y'}}};
      for (std::uint16_t site = 3; site < 2 * distance; site += 2) {
        logicalY.second[{site, 1}] = 'Z';
        logicalY.second[{1, site}] = 'X';
      }
      const auto resolved = RotatedSurfaceCode::GetSurgeryMeasurementParity(physical, logicalY, {false, {}});
      std::vector<std::int32_t> resolvedIndices;
      for (const auto& [cycle, coordinate] : resolved.measurements) {
        if (!complete) {
          EXPECT_EQ(cycle, 7);
        }
        resolvedIndices.push_back(measurementIndices.at({cycle, coordinate}));
      }
      input.sign ^= resolved.negative;
      const std::vector<stim::Flow<width>> resolvedFlows{
          {input, stim::PauliString<width>(indices.size()), resolvedIndices, {}}};
      EXPECT_EQ(
          stim::check_if_circuit_has_unsigned_stabilizer_flows<width>(circuit, resolvedFlows), std::vector<bool>{true});
      EXPECT_EQ(
          stim::sample_if_circuit_has_stabilizer_flows<width>(256, rng, circuit, resolvedFlows),
          std::vector<bool>{true});
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct Y preparation has a signed Y flow, a one-patch footprint and no conflicting gates.
////////////////////////////////////////////////////////////
TEST(RotatedSurfaceSurgery, DirectYPreparationIsLocalAndPreparesY) {
  for (const std::size_t distance : {3, 5, 7}) {
    SCOPED_TRACE(distance);
    const auto stages = RotatedSurfaceCode::BuildYPreparationSurgery(distance);
    ASSERT_EQ(stages.size(), distance / 2 + 2);
    EXPECT_EQ(stages.back().data.size(), distance * distance);
    EXPECT_EQ(stages.back().checks.size(), distance * distance - 1);
    CircuitLayout physical;
    for (const auto& stage : stages) {
      for (const auto& layer : stage.circuit) {
        std::set<QubitCoordinates> occupied;
        for (const auto& [operation, sites] : layer) {
          for (const auto& q : sites) {
            EXPECT_TRUE(occupied.insert(q).second);
            EXPECT_LE(q[0], 2 * distance);
            EXPECT_LE(q[1], 2 * distance);
          }
          if (TWO_QUBIT_OPERATIONS.contains(operation)) {
            for (std::size_t i = 0; i < sites.size(); i += 2) {
              EXPECT_EQ(std::abs(int(sites[i][0]) - sites[i + 1][0]), 1);
              EXPECT_EQ(std::abs(int(sites[i][1]) - sites[i + 1][1]), 1);
            }
          }
        }
        physical.push_back(layer);
      }
    }
    EXPECT_EQ(physical.size(), 8 + 6 * (distance / 2 + 1));
    PauliOperator y{false, {{{1, 1}, 'Y'}}}, x{false, {}}, z{false, {}};
    for (std::uint16_t i = 1; i < 2 * distance; i += 2) {
      x.second[{1, i}] = 'X';
      z.second[{i, 1}] = 'Z';
      if (i != 1) {
        y.second[{1, i}] = 'X';
        y.second[{i, 1}] = 'Z';
      }
    }
    EXPECT_NO_THROW(RotatedSurfaceCode::GetSurgeryMeasurementParity(physical, {false, {}}, y));
    EXPECT_THROW(RotatedSurfaceCode::GetSurgeryMeasurementParity(physical, {false, {}}, x), std::invalid_argument);
    EXPECT_THROW(RotatedSurfaceCode::GetSurgeryMeasurementParity(physical, {false, {}}, z), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Minimum physical metric, maximum physical metric, and resolution for rotated-code tests.
////////////////////////////////////////////////////////////
static constexpr std::tuple<double, double, std::size_t> ROTATED_TEST_NOISE_RANGE = {1e-5, 1e-3, 3};

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by these tests.
////////////////////////////////////////////////////////////
static constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Builds the single-qubit identity body used for rotated-code memory.
///
/// @return One-cycle memory layout.
////////////////////////////////////////////////////////////
static CircuitLayout BuildRotatedMemoryBody() {
  return {{{"I", {{0}}}}};
}

////////////////////////////////////////////////////////////
/// @brief Initializes a rotated-code encoding with the requested logical body and ideal state preparation and
/// measurement (SPAM).
///
/// @param encoding Encoding wrapper to initialize.
/// @param noise Noise object to initialize.
/// @param body Logical circuit body.
/// @param initialization Logical preparation map.
/// @param observable Signed logical Pauli observable.
/// @param circuitId Circuit identifier.
////////////////////////////////////////////////////////////
static void InitializeRotatedEncoding(
    Encoding& encoding,
    Noise& noise,
    const CircuitLayout& body,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    const std::string& circuitId = "RotatedCircuit") {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  circuitLayouts[circuitId] = body;

  CircuitConfigurationMap initObs;
  initObs[initialization] = {{observable, circuitId}};

  encoding().Initialize(circuitLayouts, initObs, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Initializes the rotated-code decoder using encoding geometry and fault outcomes.
///
/// @param encoding Encoding wrapper that supplies the fault outcomes.
/// @param noise Noise object for the fault outcomes and decoder initialization.
/// @param decoding Decoder collection to initialize.
/// @param circuitId Circuit identifier.
////////////////////////////////////////////////////////////
static void InitializeRotatedDecoding(
    Encoding& encoding,
    Noise& noise,
    Decoding& decoding,
    const std::string& circuitId) {
  if (!encoding().CheckDecoderSupport(decoding.GetDecoderIdentifiers())) {
    return;
  }
  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, circuitId);
  decoding.Initialize(faultEvents, noise);
}

////////////////////////////////////////////////////////////
/// @class RotatedValidationAccessor
/// @brief Rotated-code probe that executes explicit faults and optional conditioned measurement branches.
////////////////////////////////////////////////////////////
class RotatedValidationAccessor : public RotatedSurfaceCode {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherits rotated-code construction for explicit-fault validation.
    ///
    /// @copydetails RotatedSurfaceCode::RotatedSurfaceCode
    ////////////////////////////////////////////////////////////
    using RotatedSurfaceCode::RotatedSurfaceCode;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes logical-probe joining for distribution-consistency tests.
    ///
    /// @copydetails RotatedSurfaceCode::CombineMemoryProbeOutcomes
    ////////////////////////////////////////////////////////////
    using RotatedSurfaceCode::CombineMemoryProbeOutcomes;

    ////////////////////////////////////////////////////////////
    /// @brief Executes explicit faults from ideal initialization, optionally condition random branches, and decode with
    /// MWPM.
    ///
    /// @param decoding Decoder collection that corrects the trial.
    /// @param initialization Logical preparation map.
    /// @param observable Signed logical Pauli observable.
    /// @param faultConfiguration Sampled pre/post fault locations and operation-label indices.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @param conditionedMeasurementOutcomes Optional random-branch decisions: false selects +1 and true selects -1;
    ///        empty uses ordinary sampling.
    /// @return Unit-weight trial containing the injected configuration and corrected projector expectation.
    /// @throws std::runtime_error If the encoding is not initialized or uses noisy initialization.
    ////////////////////////////////////////////////////////////
    TrialData RunConfiguredTrial(
        Decoding& decoding,
        const PauliEigenstate& initialization,
        const PauliOperator& observable,
        const SampledFaultConfiguration& faultConfiguration,
        const std::string& simulatorIdentifier = "StabilizerState",
        const std::vector<bool>& conditionedMeasurementOutcomes = {}) {
      if (uninitialized) {
        throw std::runtime_error("RotatedValidationAccessor::RunConfiguredTrial: encoding not initialized");
      }

      Simulator state(simulatorIdentifier, encodedQubitCount);
      if (!noisyInitalization) {
        state = encodedIdealInitalizationStates.at(initialization);
        state.ReseedMeasurementRNG();
        const auto& priorMeasurements = state().GetMeasurementRegister();
        if (!priorMeasurements.empty()) {
          state().SetCycleIndex(priorMeasurements.rbegin()->first + 1);
        }
      } else {
        throw std::runtime_error(
            "RotatedValidationAccessor::RunConfiguredTrial: noisy initialization is not used in this validation");
      }
      const bool conditionMeasurements = (!conditionedMeasurementOutcomes.empty());
      if (conditionMeasurements) {
        std::vector<std::int8_t> conditionedMeasurementEigenvalues;
        conditionedMeasurementEigenvalues.reserve(conditionedMeasurementOutcomes.size());
        for (const bool measuredOne : conditionedMeasurementOutcomes) {
          conditionedMeasurementEigenvalues.push_back(measuredOne ? std::int8_t{-1} : std::int8_t{1});
        }
        state().BeginConditionedMeasurements(std::move(conditionedMeasurementEigenvalues));
      }

      std::size_t endingCycleIndex = encodedCircuit.size();
      if (noisyObservables && endingCycleIndex > 0) {
        --endingCycleIndex;
      }
      for (std::size_t cycle = 0; cycle < endingCycleIndex; ++cycle) {
        state().Evolve(encodedCircuit[cycle], faultConfiguration, *validationNoise);
      }

      TrialData trial;
      trial.trialWeight = 1.0;
      trial.SetFaultConfiguration(faultConfiguration);
      const Noise* previousActiveDecodeNoise = activeDecodeNoise;
      activeDecodeNoise = validationNoise;
      std::unordered_map<std::string, double> expectations;
      try {
        expectations = DecodeObservableExpectations(decoding, state, initialization, observable);
        if (conditionMeasurements) {
          (void)state().EndConditionedMeasurements();
        }
        activeDecodeNoise = previousActiveDecodeNoise;
      } catch (...) {
        if (conditionMeasurements) {
          (void)state().EndConditionedMeasurements();
        }
        activeDecodeNoise = previousActiveDecodeNoise;
        throw;
      }
      const std::int8_t logicalExpectation = expectations.at("MWPM");
      const int eigenspaceSign = (observable.first ? -1 : 1);
      trial.trialExpectation = std::abs(1.0 + eigenspaceSign * logicalExpectation) / 2.0;
      return trial;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Retains a non-owning pointer to the noise object used by validation trials.
    ///
    /// @param noise Noise object for validation trials.
    ////////////////////////////////////////////////////////////
    void SetValidationNoise(Noise& noise) {
      validationNoise = &noise;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Installs an intentionally incompatible ordinary-trial cache to detect accidental extraction reuse.
    ///
    /// @param initialization Cache key under test.
    ////////////////////////////////////////////////////////////
    void InstallForeignReference(const PauliEigenstate& initialization) {
      encodedIdealInitalizationStates.insert_or_assign(initialization, Simulator("StateVector", 1));
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reports whether extraction preserved the deliberately foreign ordinary-trial cache.
    ///
    /// @param initialization Cache key under test.
    /// @return True when its original backend and one-qubit register are unchanged.
    ////////////////////////////////////////////////////////////
    bool HasForeignReference(const PauliEigenstate& initialization) const {
      const auto& reference = encodedIdealInitalizationStates.at(initialization);
      return reference.GetSimulatorIdentifier() == "StateVector" && reference().GetNumQubits() == 1;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Non-owning noise pointer; SetValidationNoise must be called before running a trial.
    ////////////////////////////////////////////////////////////
    Noise* validationNoise = nullptr;
};

////////////////////////////////////////////////////////////
/// @class ScopedRotatedResourcesRoot
/// @brief Isolated rotated-code resource scope with restored cache and logging settings.
////////////////////////////////////////////////////////////
class ScopedRotatedResourcesRoot {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Saves the resource/cache settings and selects this scope's test directory, clearing its existing
    ///        contents.
    ///
    /// @param resourcesPath Isolated resource directory for this scope.
    ////////////////////////////////////////////////////////////
    explicit ScopedRotatedResourcesRoot(const std::filesystem::path& resourcesPath)
        : priorResourcesPath(RESOURCES_PATH),
          priorResetCache(RESET_CACHE),
          priorLogging(LOGGING),
          resourcesPath(resourcesPath) {
      RESOURCES_PATH = resourcesPath;
      RESET_CACHE = false;
      LOGGING = Logging::NONE;
      std::filesystem::remove_all(RESOURCES_PATH);
      std::filesystem::create_directories(RESOURCES_PATH);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the saved resource/cache settings and removes this scope's fixture directory.
    ////////////////////////////////////////////////////////////
    ~ScopedRotatedResourcesRoot() {
      RESET_CACHE = priorResetCache;
      LOGGING = priorLogging;
      RESOURCES_PATH = priorResourcesPath;
      std::filesystem::remove_all(resourcesPath);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Disables copying of the scope guard to preserve single ownership of cleanup.
    ////////////////////////////////////////////////////////////
    ScopedRotatedResourcesRoot(const ScopedRotatedResourcesRoot&) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Disables assignment of the scope guard to preserve single ownership of cleanup.
    ////////////////////////////////////////////////////////////
    ScopedRotatedResourcesRoot& operator=(const ScopedRotatedResourcesRoot&) = delete;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Resource root saved for restoration.
    ////////////////////////////////////////////////////////////
    std::filesystem::path priorResourcesPath;

    ////////////////////////////////////////////////////////////
    /// @brief Cache-reset flag saved for restoration.
    ////////////////////////////////////////////////////////////
    bool priorResetCache = false;

    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging priorLogging = Logging::INFO;

    ////////////////////////////////////////////////////////////
    /// @brief Resource directory owned by this test scope.
    ////////////////////////////////////////////////////////////
    std::filesystem::path resourcesPath;
};

////////////////////////////////////////////////////////////
/// @brief Searches the resource tree for a path containing all required fragments.
///
/// @param root Root directory to search.
/// @param requiredFragments Substrings that must all occur in the path.
/// @return True when such a path exists.
////////////////////////////////////////////////////////////
static bool RotatedPathContainingExists(
    const std::filesystem::path& root,
    const std::vector<std::string>& requiredFragments) {
  if (!std::filesystem::exists(root)) {
    return false;
  }

  std::error_code iteratorError;
  std::filesystem::recursive_directory_iterator pathIt(
      root, std::filesystem::directory_options::skip_permission_denied, iteratorError);
  const std::filesystem::recursive_directory_iterator end;
  while (!iteratorError && pathIt != end) {
    const std::string candidate = pathIt->path().generic_string();
    bool containsAllFragments = true;
    for (const std::string& fragment : requiredFragments) {
      if (candidate.find(fragment) == std::string::npos) {
        containsAllFragments = false;
        break;
      }
    }
    if (containsAllFragments) {
      return true;
    }
    pathIt.increment(iteratorError);
  }
  return false;
}

////////////////////////////////////////////////////////////
/// @brief Initializes encoding, validation accessor, and localized noise for a rotated-code experiment.
///
/// @param encoding Encoding wrapper to initialize.
/// @param rotatedAccessor Rotated-code validation accessor.
/// @param noise Noise object to initialize.
/// @param circuitLayouts Circuit identifiers mapped to their instruction layouts.
/// @param initializationObservableConfigs Preparation maps mapped to observable/circuit pairs.
/// @param simulatorIdentifier Simulator backend identifier.
////////////////////////////////////////////////////////////
static void InitializeRotatedExperiment(
    Encoding& encoding,
    RotatedValidationAccessor& rotatedAccessor,
    Noise& noise,
    const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    const CircuitConfigurationMap& initializationObservableConfigs,
    const std::string& simulatorIdentifier) {
  encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, simulatorIdentifier);
  rotatedAccessor.Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, simulatorIdentifier);
  rotatedAccessor.SetValidationNoise(noise);
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Requires the encoding wrapper to contain a rotated surface code.
///
/// @param encoding Encoding wrapper to inspect.
/// @return Read-only code reference; a mismatched type throws std::bad_cast.
////////////////////////////////////////////////////////////
static const RotatedSurfaceCode& AsRotatedSurfaceCode(const Encoding& encoding) {
  return dynamic_cast<const RotatedSurfaceCode&>(encoding());
}

////////////////////////////////////////////////////////////
/// @brief Evaluates the expected eight-cycle, distance-round memory site count.
///
/// @param distance Code distance.
/// @return ((2 * distance^2) - 1) * 8 * distance.
////////////////////////////////////////////////////////////
static std::size_t ExpectedCircuitLevelMemoryFaultLocations(const std::size_t distance) {
  return ((2U * distance * distance) - 1U) * 8U * distance;
}

////////////////////////////////////////////////////////////
/// @brief Counts stored pre- and post-operation fault locations.
///
/// @param trialData Trial record containing sampled configurations.
/// @return Total number of location indices, including any explicitly stored identity labels.
////////////////////////////////////////////////////////////
static std::size_t CountSampledFaultLocations(const TrialData& trialData) {
  std::size_t faultCount = 0;
  for (const SampledFaultConfiguration& faultConfiguration : trialData.trialFaultConfiguration) {
    for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
      (void)(cycleIndex);
      faultCount += cycleFaultConfiguration.first.first.size();
      faultCount += cycleFaultConfiguration.second.first.size();
    }
  }
  return faultCount;
}

////////////////////////////////////////////////////////////
/// @brief Resolves sampled site indices and label indices into diagnostic text.
///
/// @param noise Noise object whose localized schedule resolves the site indices.
/// @param trialData Trial record containing sampled configurations.
/// @return Readable description of all stored pre/post faults.
////////////////////////////////////////////////////////////
static std::string DescribeSampledFaults(const Noise& noise, const TrialData& trialData) {
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& labelTable = GetSerializedFaultOperationLabelTable();
  std::ostringstream out;
  auto DescribeSlot = [&](const auto& slot) {
    for (std::size_t faultIndex = 0; faultIndex < slot.first.size(); ++faultIndex) {
      const std::size_t scheduleIndex = slot.first[faultIndex];
      const std::uint16_t labelIndex = slot.second[faultIndex];
      if (scheduleIndex >= schedule.size()) {
        out << " schedule=" << scheduleIndex << " <out-of-range>";
        continue;
      }
      const auto& [location, channelIndex] = schedule[scheduleIndex];
      out << " schedule=" << scheduleIndex << " cycle=" << location.cycleIndex << " op=" << location.operationType
          << " channel=" << static_cast<int>(channelIndex)
          << " fault=" << ((labelIndex < labelTable.size()) ? labelTable[labelIndex] : "<unknown>") << " qubits=";
      for (const QubitCoordinates& qubit : location.qubits) {
        out << "(";
        for (std::size_t coordIndex = 0; coordIndex < qubit.size(); ++coordIndex) {
          if (coordIndex != 0) {
            out << ",";
          }
          out << qubit[coordIndex];
        }
        out << ")";
      }
    }
  };

  for (const SampledFaultConfiguration& faultConfiguration : trialData.trialFaultConfiguration) {
    for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
      (void)(cycleIndex);
      DescribeSlot(cycleFaultConfiguration.first);
      DescribeSlot(cycleFaultConfiguration.second);
    }
  }
  return out.str();
}

////////////////////////////////////////////////////////////
/// @brief Canonicalizes detector family, coordinates, and sorted measurement cycles.
///
/// @param detector Detector incidence and family.
/// @return Stable textual detector key.
////////////////////////////////////////////////////////////
static std::string RotatedDetectorKey(const Detector& detector) {
  std::vector<std::pair<QubitCoordinates, std::vector<std::uint64_t>>> entries(detector.begin(), detector.end());
  for (auto& [qubit, cycles] : entries) {
    (void)(qubit);
    std::sort(cycles.begin(), cycles.end());
  }
  std::sort(entries.begin(), entries.end());

  std::ostringstream key;
  key << DetectorFamilyToString(detector.family) << '|';
  for (const auto& [qubit, cycles] : entries) {
    for (const std::uint16_t coordinate : qubit) {
      key << coordinate << ',';
    }
    key << ':';
    for (const std::uint64_t cycle : cycles) {
      key << cycle << ',';
    }
    key << ';';
  }
  return key.str();
}

////////////////////////////////////////////////////////////
/// @brief Canonicalizes a collection by sorting its detector keys.
///
/// @param detectors Detector collection.
/// @return Order-independent collection key.
////////////////////////////////////////////////////////////
static std::string RotatedDetectorSetKey(const std::vector<Detector>& detectors) {
  std::vector<std::string> detectorKeys;
  detectorKeys.reserve(detectors.size());
  for (const Detector& detector : detectors) {
    detectorKeys.push_back(RotatedDetectorKey(detector));
  }
  std::sort(detectorKeys.begin(), detectorKeys.end());
  std::ostringstream key;
  for (const std::string& detectorKey : detectorKeys) {
    key << detectorKey << '|';
  }
  return key.str();
}

////////////////////////////////////////////////////////////
/// @brief Serializes a physical location's cycle, operation, and ordered targets.
///
/// @param location Physical circuit location.
/// @return Location key preserving target order.
////////////////////////////////////////////////////////////
static std::string RotatedLocationKey(const CircuitLocation& location) {
  std::ostringstream key;
  key << location.cycleIndex << '|' << location.operationType << '|';
  for (const QubitCoordinates& qubit : location.qubits) {
    key << '(';
    for (const std::uint16_t coordinate : qubit) {
      key << coordinate << ',';
    }
    key << ')';
  }
  return key.str();
}

////////////////////////////////////////////////////////////
/// @brief Combines a location key with its localized fault label.
///
/// @param location Physical circuit location.
/// @param faultOperation Localized operation label to inject.
/// @return Lookup key for the location/label pair.
////////////////////////////////////////////////////////////
static std::string RotatedFaultOutcomeKey(const CircuitLocation& location, const std::string& faultOperation) {
  return RotatedLocationKey(location) + "|" + faultOperation;
}

////////////////////////////////////////////////////////////
/// @brief Canonicalizes a logical coordinate and its Pauli-letter list.
///
/// @param logicalQubit Logical coordinate.
/// @param pauliLetters Pauli letters acting on one logical coordinate.
/// @return Textual key with sorted Pauli letters.
////////////////////////////////////////////////////////////
static std::string RotatedObservableKey(const QubitCoordinates& logicalQubit, const std::vector<char>& pauliLetters) {
  std::vector<char> sortedLetters = pauliLetters;
  std::sort(sortedLetters.begin(), sortedLetters.end());
  std::ostringstream key;
  for (const std::uint16_t coordinate : logicalQubit) {
    key << coordinate << ',';
  }
  key << ':';
  for (const char letter : sortedLetters) {
    key << letter;
  }
  return key.str();
}

////////////////////////////////////////////////////////////
/// @brief Sorts serialized fault/outcome records for cache comparisons, excluding branch identifiers.
///
/// @param faultEvents Localized fault events and their conditional outcomes.
/// @return Canonical text representation for comparison; provides no cryptographic integrity guarantee.
////////////////////////////////////////////////////////////
static std::string RotatedFaultOutcomesCanonicalDigest(const std::vector<FaultEvent>& faultEvents) {
  std::vector<std::string> rows;
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      std::vector<std::string> detectorKeys;
      detectorKeys.reserve(outcome.detectors.size());
      for (const Detector& detector : outcome.detectors) {
        detectorKeys.push_back(RotatedDetectorKey(detector));
      }
      std::sort(detectorKeys.begin(), detectorKeys.end());

      std::vector<std::string> observableKeys;
      observableKeys.reserve(outcome.observables.size());
      for (const auto& [logicalQubit, pauliLetters] : outcome.observables) {
        observableKeys.push_back(RotatedObservableKey(logicalQubit, pauliLetters));
      }
      std::sort(observableKeys.begin(), observableKeys.end());

      std::ostringstream row;
      row << RotatedFaultOutcomeKey(faultEvent.circuitLocation, faultEvent.faultOperationType)
          << "|p=" << std::setprecision(std::numeric_limits<double>::max_digits10) << outcome.probability << "|D:";
      for (const std::string& detectorKey : detectorKeys) {
        row << detectorKey << '#';
      }
      row << "|O:";
      for (const std::string& observableKey : observableKeys) {
        row << observableKey << '#';
      }
      rows.push_back(row.str());
    }
  }
  std::sort(rows.begin(), rows.end());

  std::ostringstream digest;
  for (const std::string& row : rows) {
    digest << row << '\n';
  }
  return digest.str();
}

////////////////////////////////////////////////////////////
/// @struct RotatedFaultOutcomeLookup
/// @brief Non-owning first-outcome lookup and available labels for localized fault sites.
////////////////////////////////////////////////////////////
struct RotatedFaultOutcomeLookup {
    ////////////////////////////////////////////////////////////
    /// @brief Location/label keys mapped to non-owning pointers to the first stored outcome.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, const FaultOutcome*> outcomeByFaultKey;

    ////////////////////////////////////////////////////////////
    /// @brief Location keys mapped to available fault-operation labels.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::vector<std::string>> labelsByLocationKey;
};

////////////////////////////////////////////////////////////
/// @brief Indexes nonempty singleton outcomes by physical location and fault label.
///
/// @param faultEvents Localized fault events and their conditional outcomes.
/// @return Label lists per location and non-owning pointers to each event's first outcome.
////////////////////////////////////////////////////////////
static RotatedFaultOutcomeLookup BuildRotatedFaultOutcomeLookup(const std::vector<FaultEvent>& faultEvents) {
  RotatedFaultOutcomeLookup lookup;
  for (const FaultEvent& faultEvent : faultEvents) {
    if (faultEvent.outcomes.empty()) {
      continue;
    }
    const std::string locationKey = RotatedLocationKey(faultEvent.circuitLocation);
    lookup.labelsByLocationKey[locationKey].push_back(faultEvent.faultOperationType);
    lookup.outcomeByFaultKey.emplace(
        RotatedFaultOutcomeKey(faultEvent.circuitLocation, faultEvent.faultOperationType),
        &faultEvent.outcomes.front());
  }
  for (auto& [locationKey, labels] : lookup.labelsByLocationKey) {
    (void)(locationKey);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
  }
  return lookup;
}

////////////////////////////////////////////////////////////
/// @brief Exclusive-or (XOR) one detector into the active-detector map.
///
/// @param activeDetectors Canonical detector keys mapped to currently odd detector incidences.
/// @param detector Detector incidence and family.
////////////////////////////////////////////////////////////
static void ToggleRotatedTestDetector(
    std::unordered_map<std::string, Detector>& activeDetectors,
    const Detector& detector) {
  const std::string key = RotatedDetectorKey(detector);
  const auto activeIt = activeDetectors.find(key);
  if (activeIt != activeDetectors.end()) {
    activeDetectors.erase(activeIt);
    return;
  }
  activeDetectors[key] = detector;
}

////////////////////////////////////////////////////////////
/// @brief XOR a Pauli letter into the logical-flip list and remove empty entries.
///
/// @param logicalFlips Logical coordinates mapped to accumulated Pauli flip letters.
/// @param logicalQubit Logical coordinate.
/// @param pauliLetter Pauli axis to toggle.
////////////////////////////////////////////////////////////
static void ToggleRotatedLogicalFlip(
    QubitPauliCorrections& logicalFlips,
    const QubitCoordinates& logicalQubit,
    const char pauliLetter) {
  auto& letters = logicalFlips[logicalQubit];
  const auto letterIt = std::find(letters.begin(), letters.end(), pauliLetter);
  if (letterIt != letters.end()) {
    letters.erase(letterIt);
  } else {
    letters.push_back(pauliLetter);
  }
  if (letters.empty()) {
    logicalFlips.erase(logicalQubit);
  }
}

////////////////////////////////////////////////////////////
/// @brief XOR an outcome's detector and logical incidences into the accumulated parity.
///
/// @param activeDetectors Canonical detector keys mapped to currently odd detector incidences.
/// @param logicalFlips Logical coordinates mapped to accumulated Pauli flip letters.
/// @param outcome Fault outcome whose parities are accumulated.
////////////////////////////////////////////////////////////
static void ToggleRotatedFaultOutcome(
    std::unordered_map<std::string, Detector>& activeDetectors,
    QubitPauliCorrections& logicalFlips,
    const FaultOutcome& outcome) {
  for (const Detector& detector : outcome.detectors) {
    ToggleRotatedTestDetector(activeDetectors, detector);
  }
  for (const auto& [logicalQubit, pauliLetters] : outcome.observables) {
    for (const char pauliLetter : pauliLetters) {
      ToggleRotatedLogicalFlip(logicalFlips, logicalQubit, pauliLetter);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Evaluates commutation parity of accumulated X/Z flip labels with a readout axis.
///
/// @param logicalFlips Logical coordinates mapped to accumulated Pauli flip letters.
/// @param logicalQubit Logical coordinate.
/// @param axis Pauli axis.
/// @return True when the accumulated logical flip anticommutes.
////////////////////////////////////////////////////////////
static bool RotatedLogicalFlipsAnticommuteWithAxis(
    const QubitPauliCorrections& logicalFlips,
    const QubitCoordinates& logicalQubit,
    const char axis) {
  const auto flipsIt = logicalFlips.find(logicalQubit);
  if (flipsIt == logicalFlips.end()) {
    return false;
  }
  bool anticommutes = false;
  for (const char pauliLetter : flipsIt->second) {
    const bool letterAnticommutes =
        ((axis == 'X' && pauliLetter == 'Z') || (axis == 'Z' && pauliLetter == 'X') ||
         (axis == 'Y' && (pauliLetter == 'X' || pauliLetter == 'Z')));
    if (letterAnticommutes) {
      anticommutes = (!anticommutes);
    }
  }
  return anticommutes;
}

////////////////////////////////////////////////////////////
/// @brief Determines whether the location uses the configured two-qubit channel.
///
/// @param noise Noise object whose two-qubit channel setting is checked.
/// @param location Physical circuit location.
/// @return Two for a supported enabled two-qubit location, otherwise one.
////////////////////////////////////////////////////////////
static int RotatedFaultChannelArity(const Noise& noise, const CircuitLocation& location) {
  if (location.qubits.size() == 2 && noise.UseTwoQubitChannels() &&
      TWO_QUBIT_OPERATIONS.contains(location.operationType)) {
    return 2;
  }
  return 1;
}

////////////////////////////////////////////////////////////
/// @brief Uniformly samples supported nonidentity labels at every site and decodes the XOR of their first outcomes.
///
/// @param decoding Decoder collection that corrects each sample.
/// @param noise Noise object supplying the localized schedule and channel distributions.
/// @param faultEvents Localized fault events and their conditional outcomes.
/// @param observableAxis Logical readout axis.
/// @param sampleCount Number of samples.
/// @param rng Random engine for sampling.
/// @return Mean corrected projector expectation in this approximation; sampleCount must be positive.
/// @throws std::runtime_error If the localized schedule and multipliers differ in size, a site has no fault labels or
///         outcome, or the MWPM result is missing.
////////////////////////////////////////////////////////////
static double SampleRotatedKMaxMeanExpectationFromFaultEvents(
    Decoding& decoding,
    const Noise& noise,
    const std::vector<FaultEvent>& faultEvents,
    const char observableAxis,
    const std::size_t sampleCount,
    std::mt19937_64& rng) {
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& weights = noise.localization().GetEncodedLocalizedMultipliers();
  if (schedule.size() != weights.size()) {
    throw std::runtime_error(
        "SampleRotatedKMaxMeanExpectationFromFaultEvents: localized schedule/multiplier size mismatch");
  }
  auto [noiseParameter, faultCount] = noise.localization().GetNoiseParameter();
  (void)(faultCount);
  if (noiseParameter <= 0.0) {
    noiseParameter = std::get<1>(noise.GetChannelInfidelityRange());
  }
  const RotatedFaultOutcomeLookup lookup = BuildRotatedFaultOutcomeLookup(faultEvents);
  const QubitCoordinates logicalQubit{0, 0};
  int idealSamples = 0;

  for (std::size_t sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
    std::unordered_map<std::string, Detector> activeDetectors;
    QubitPauliCorrections rawLogicalFlips;
    for (std::size_t scheduleIndex = 0; scheduleIndex < schedule.size(); ++scheduleIndex) {
      const auto& [location, channelIndex] = schedule[scheduleIndex];
      const std::string locationKey = RotatedLocationKey(location);
      const double effectivePhysicalMetricValue =
          (noise.RelativePhysicalMetricValues() ? (weights[scheduleIndex] * noiseParameter) : weights[scheduleIndex]);
      const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(
          effectivePhysicalMetricValue, RotatedFaultChannelArity(noise, location));
      std::vector<std::string> sampledLabels;
      sampledLabels.reserve(distribution.size());
      for (const auto& [operationLabel, probability] : distribution) {
        if (operationLabel == "I" || probability <= 0.0) {
          continue;
        }
        if (lookup.outcomeByFaultKey.contains(RotatedFaultOutcomeKey(location, operationLabel))) {
          sampledLabels.push_back(operationLabel);
        }
      }
      if (sampledLabels.empty()) {
        throw std::runtime_error(
            "SampleRotatedKMaxMeanExpectationFromFaultEvents: missing fault labels for " + locationKey);
      }
      std::sort(sampledLabels.begin(), sampledLabels.end());
      const std::string& faultOperation = sampledLabels[DrawIndex(rng, sampledLabels.size())];
      const auto outcomeIt = lookup.outcomeByFaultKey.find(RotatedFaultOutcomeKey(location, faultOperation));
      if (outcomeIt == lookup.outcomeByFaultKey.end()) {
        throw std::runtime_error(
            "SampleRotatedKMaxMeanExpectationFromFaultEvents: missing fault outcome for " + locationKey + " " +
            faultOperation);
      }
      ToggleRotatedFaultOutcome(activeDetectors, rawLogicalFlips, *outcomeIt->second);
    }

    std::vector<Detector> defects;
    defects.reserve(activeDetectors.size());
    for (const auto& [detectorKey, detector] : activeDetectors) {
      (void)(detectorKey);
      defects.push_back(detector);
    }
    const auto decodedByDecoder = decoding.Decode(defects);
    const auto mwpmIt = decodedByDecoder.find("MWPM");
    if (mwpmIt == decodedByDecoder.end()) {
      throw std::runtime_error("SampleRotatedKMaxMeanExpectationFromFaultEvents: MWPM result missing");
    }

    const bool rawAnticommutes = RotatedLogicalFlipsAnticommuteWithAxis(rawLogicalFlips, logicalQubit, observableAxis);
    const bool decodedAnticommutes =
        RotatedLogicalFlipsAnticommuteWithAxis(mwpmIt->second, logicalQubit, observableAxis);
    if (!(rawAnticommutes ^ decodedAnticommutes)) {
      ++idealSamples;
    }
  }

  return static_cast<double>(idealSamples) / sampleCount;
}

////////////////////////////////////////////////////////////
/// @brief Parses the preparation part of memory arguments, omitting implicit +Z.
///
/// @param memoryArgs Memory preparation/readout arguments, separated by |.
/// @return Initialization map on logical coordinate {0, 0}.
////////////////////////////////////////////////////////////
static PauliEigenstate BuildRotatedMemoryInitialization(const std::string& memoryArgs) {
  auto [inputState, projectionState] = SplitStringFirstDelimiter(memoryArgs, '|');
  (void)(projectionState);
  PauliEigenstate initialization;
  const char axis = inputState[1];
  const bool positiveSign = (inputState[0] == '+');
  if (inputState != "+Z") {
    initialization[{0, 0}] = {axis, positiveSign};
  }
  return initialization;
}

////////////////////////////////////////////////////////////
/// @brief Parses the readout part of memory arguments, defaulting to the preparation label.
///
/// @param memoryArgs Memory preparation/readout arguments, separated by |.
/// @return Signed Pauli observable on logical coordinate {0, 0}.
////////////////////////////////////////////////////////////
static PauliOperator BuildRotatedMemoryObservable(const std::string& memoryArgs) {
  auto [inputState, projectionState] = SplitStringFirstDelimiter(memoryArgs, '|');
  if (projectionState.empty()) {
    projectionState = inputState;
  }
  PauliOperator observable{projectionState[0] == '-', {}};
  observable.second[{0, 0}] = projectionState[1];
  return observable;
}

////////////////////////////////////////////////////////////
/// @brief Evaluates the overlap of the preparation and readout Pauli eigenstates.
///
/// @param memoryArgs Memory preparation/readout arguments, separated by |.
/// @return One for matching labels, zero for opposite signs on the same axis, otherwise one half.
////////////////////////////////////////////////////////////
static double IdealRotatedMemoryProjectorExpectation(const std::string& memoryArgs) {
  auto [inputState, projectionState] = SplitStringFirstDelimiter(memoryArgs, '|');
  if (projectionState.empty()) {
    projectionState = inputState;
  }
  if (inputState[1] != projectionState[1]) {
    return 0.5;
  }
  return (inputState[0] == projectionState[0]) ? 1.0 : 0.0;
}

////////////////////////////////////////////////////////////
/// @brief Resolves the readout axis from memory arguments.
///
/// @param memoryArgs Memory preparation/readout arguments, separated by |.
/// @return Readout axis, or the input axis when readout is omitted.
////////////////////////////////////////////////////////////
static char RotatedMemoryProjectionAxis(const std::string& memoryArgs) {
  auto [inputState, projectionState] = SplitStringFirstDelimiter(memoryArgs, '|');
  if (projectionState.empty()) {
    projectionState = inputState;
  }
  return projectionState[1];
}

////////////////////////////////////////////////////////////
/// @brief Builds a positive eigenstate label in the readout basis for decoder initialization.
///
/// @param projectionAxis Decoder projection axis.
/// @return Preparation map for the chosen projection axis.
////////////////////////////////////////////////////////////
static PauliEigenstate BuildRotatedProjectionDecoderInitialization(const char projectionAxis) {
  return BuildRotatedMemoryInitialization("+" + std::string(1, projectionAxis));
}

static std::string MemoryEigenstateFromCircuitId(const std::string& circuitId);

////////////////////////////////////////////////////////////
/// @struct RotatedCircuitLevelProjectionFaultOutcomeSnapshot
/// @brief Localized sites, axis-specific fault events, and a canonical comparison digest.
////////////////////////////////////////////////////////////
struct RotatedCircuitLevelProjectionFaultOutcomeSnapshot {
    ////////////////////////////////////////////////////////////
    /// @brief Canonical keys of the localized physical sites.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> localizedSites;

    ////////////////////////////////////////////////////////////
    /// @brief Projection axes mapped to their complete fault-event vectors.
    ////////////////////////////////////////////////////////////
    std::map<char, std::vector<FaultEvent>> faultEventsByAxis;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical textual outcome digest used for comparisons.
    ////////////////////////////////////////////////////////////
    std::string digest;
};

////////////////////////////////////////////////////////////
/// @brief Constructs projected memory fault outcomes and captures their canonical identities.
///
/// @param noisePlacement Before/after noise placement, which enters the fault-outcome cache identity.
/// @return Localized site keys, fault events grouped by projection axis, and a canonical digest.
////////////////////////////////////////////////////////////
static RotatedCircuitLevelProjectionFaultOutcomeSnapshot BuildRotatedCircuitLevelProjectionFaultOutcomeSnapshot(
    NoisePlacement noisePlacement = NoisePlacement::AFTER) {
  constexpr double noiseParameter = 1e-3;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const std::vector<std::string> memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_WRST);

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initializationObservableConfigs;
  for (const std::string& circuitId : memoryComponents) {
    const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
    const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
    const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
    circuitLayouts[circuitId] = {{{"I", {{0, 0}}}}};
    initializationObservableConfigs[initialization].push_back({observable, circuitId});
  }

  Encoding encoding("RotatedSurfaceCode(3)");
  RotatedValidationAccessor rotatedAccessor("3");
  Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange, DEFAULT_PHYSICAL_METRIC, noisePlacement);
  noise.localization().UpdateNoiseParameter(noiseParameter, 1);
  InitializeRotatedExperiment(
      encoding, rotatedAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  RotatedCircuitLevelProjectionFaultOutcomeSnapshot snapshot;
  for (const auto& [location, channelIndex] : noise.localization().GetEncodedLocalizedSchedule()) {
    snapshot.localizedSites.push_back(RotatedLocationKey(location) + "|channel=" + std::to_string(channelIndex));
  }
  std::sort(snapshot.localizedSites.begin(), snapshot.localizedSites.end());

  std::ostringstream digest;
  for (const char decoderAxis : {'X', 'Y', 'Z'}) {
    const std::vector<FaultEvent>& faultEvents = rotatedAccessor.GetFaultOutcomesForInit(
        noise, "Memory(WRST)", BuildRotatedProjectionDecoderInitialization(decoderAxis));
    digest << decoderAxis << '\n' << RotatedFaultOutcomesCanonicalDigest(faultEvents);
    snapshot.faultEventsByAxis.emplace(decoderAxis, faultEvents);
  }
  snapshot.digest = digest.str();
  return snapshot;
}

////////////////////////////////////////////////////////////
/// @brief Constructs the projected-memory snapshot and selects its digest.
///
/// @param noisePlacement Before/after noise placement, which enters the fault-outcome cache identity.
/// @return Canonical outcome digest for the selected noise placement.
////////////////////////////////////////////////////////////
static std::string BuildRotatedCircuitLevelProjectionFaultOutcomeDigest(
    NoisePlacement noisePlacement = NoisePlacement::AFTER) {
  return BuildRotatedCircuitLevelProjectionFaultOutcomeSnapshot(noisePlacement).digest;
}

////////////////////////////////////////////////////////////
/// @brief Extracts the argument string from a parameterized memory identifier.
///
/// @param circuitId Circuit identifier.
/// @return Memory arguments returned by the identifier parser.
////////////////////////////////////////////////////////////
static std::string MemoryEigenstateFromCircuitId(const std::string& circuitId) {
  auto [_, args] = ParseParameterizedIdentifier(circuitId);
  return args;
}

////////////////////////////////////////////////////////////
/// @brief Converts one localized schedule site and operation label into a sampled fault record.
///
/// @param noise Noise object whose localized schedule holds the site.
/// @param siteIndex Index into the encoded localized schedule.
/// @param faultOperation Localized operation label to inject.
/// @return Configuration in the schedule's resolved pre/post slot.
/// @throws std::out_of_range If @p siteIndex is past the end of the schedule.
/// @throws std::runtime_error If @p faultOperation has no serialized label index.
////////////////////////////////////////////////////////////
static SampledFaultConfiguration BuildFaultConfigurationFromScheduleSite(
    const Noise& noise,
    const std::size_t siteIndex,
    const std::string& faultOperation) {
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  if (siteIndex >= schedule.size()) {
    throw std::out_of_range("BuildFaultConfigurationFromScheduleSite: site index out of range");
  }
  const CircuitLocation& circuitLocation = schedule[siteIndex].first;
  const auto scheduleIndices = noise.localization().GetEncodedLocalizedScheduleIndices(circuitLocation.cycleIndex);
  int prePostSlot = 1;
  if (!scheduleIndices.first.empty() &&
      std::find(scheduleIndices.first.begin(), scheduleIndices.first.end(), siteIndex) != scheduleIndices.first.end()) {
    prePostSlot = 0;
  }

  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  const auto labelIt = labelIndexMap.find(faultOperation);
  if (labelIt == labelIndexMap.end()) {
    throw std::runtime_error("BuildFaultConfigurationFromScheduleSite: unknown fault operation " + faultOperation);
  }

  SampledFaultConfiguration faultConfiguration;
  auto& cycleFaultConfiguration = faultConfiguration[circuitLocation.cycleIndex];
  auto& cycleFaults = ((prePostSlot == 0) ? cycleFaultConfiguration.first : cycleFaultConfiguration.second);
  cycleFaults.first.push_back(siteIndex);
  cycleFaults.second.push_back(labelIt->second);
  return faultConfiguration;
}

////////////////////////////////////////////////////////////
/// @brief Appends source pre/post site and label vectors into the target without deduplication.
///
/// @param target Configuration receiving appended records.
/// @param source Configuration to append.
////////////////////////////////////////////////////////////
static void AppendFaultConfiguration(SampledFaultConfiguration& target, const SampledFaultConfiguration& source) {
  for (const auto& [cycleIndex, cycleFaultConfiguration] : source) {
    auto& targetCycleFaultConfiguration = target[cycleIndex];
    targetCycleFaultConfiguration.first.first.insert(
        targetCycleFaultConfiguration.first.first.end(),
        cycleFaultConfiguration.first.first.begin(),
        cycleFaultConfiguration.first.first.end());
    targetCycleFaultConfiguration.first.second.insert(
        targetCycleFaultConfiguration.first.second.end(),
        cycleFaultConfiguration.first.second.begin(),
        cycleFaultConfiguration.first.second.end());
    targetCycleFaultConfiguration.second.first.insert(
        targetCycleFaultConfiguration.second.first.end(),
        cycleFaultConfiguration.second.first.begin(),
        cycleFaultConfiguration.second.first.end());
    targetCycleFaultConfiguration.second.second.insert(
        targetCycleFaultConfiguration.second.second.end(),
        cycleFaultConfiguration.second.second.begin(),
        cycleFaultConfiguration.second.second.end());
  }
}

////////////////////////////////////////////////////////////
/// @brief Selects distinct idle data sites suitable for the requested readout and inserts faults.
///
/// @param noise Noise object whose localized schedule supplies the idle sites.
/// @param targetFaultCount Number of faults to insert.
/// @param faultOperation Localized operation label to inject.
/// @param observableAxis Logical readout axis.
/// @param distance Code distance.
/// @return Requested fault configuration.
/// @throws std::runtime_error If enough eligible sites cannot be found.
////////////////////////////////////////////////////////////
static SampledFaultConfiguration BuildIdleDataFaultConfiguration(
    const Noise& noise,
    const std::size_t targetFaultCount,
    const std::string& faultOperation,
    const char observableAxis,
    const std::size_t distance) {
  SampledFaultConfiguration faultConfiguration;
  QubitSet selectedQubits;
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  for (std::size_t siteIndex = 0; siteIndex < schedule.size(); ++siteIndex) {
    if (selectedQubits.size() >= targetFaultCount) {
      break;
    }
    const CircuitLocation& location = schedule[siteIndex].first;
    if (location.operationType != "I" || location.qubits.size() != 1) {
      continue;
    }
    const QubitCoordinates& qubit = location.qubits.front();
    if (qubit.empty() || qubit.back() != 0 || selectedQubits.contains(qubit)) {
      continue;
    }
    if (observableAxis == 'X' && qubit.size() > 1 && qubit[1] == static_cast<std::uint16_t>(distance / 2)) {
      continue;
    }
    if (observableAxis == 'Z' && !qubit.empty() && qubit[0] == static_cast<std::uint16_t>(distance / 2)) {
      continue;
    }
    selectedQubits.insert(qubit);
    AppendFaultConfiguration(
        faultConfiguration, BuildFaultConfigurationFromScheduleSite(noise, siteIndex, faultOperation));
  }
  if (selectedQubits.size() != targetFaultCount) {
    throw std::runtime_error("BuildIdleDataFaultConfiguration: not enough idle data sites for requested fault count");
  }
  return faultConfiguration;
}

////////////////////////////////////////////////////////////
/// @brief Enumerates bounded-weight Pauli supports with trivial syndrome and nontrivial logical parity.
///
/// @param patch Rotated-patch geometry with at most 64 data qubits.
/// @param stabilizers Stabilizer generators or check specifications.
/// @param errorType Pauli error axis to enumerate.
/// @param maxWeight Largest Pauli support weight to enumerate.
/// @return Minimum discovered logical weight, or maxWeight + 1 if none is found.
/// @throws std::runtime_error If a stabilizer or logical support qubit is not a data qubit.
////////////////////////////////////////////////////////////
static std::size_t RotatedMinimumLogicalWeightByEnumeration(
    const RotatedPatchGeometry& patch,
    const std::vector<RotatedStabilizerSpec>& stabilizers,
    const char errorType,
    const std::size_t maxWeight) {
  const char detectorType = ((errorType == 'X') ? 'Z' : 'X');
  const std::vector<QubitCoordinates>& logicalRepresentative =
      ((errorType == 'X') ? patch.logicalZRepresentative : patch.logicalXRepresentative);

  std::vector<std::uint64_t> checkMasks;
  for (const RotatedStabilizerSpec& stabilizer : stabilizers) {
    if (stabilizer.pauliType != detectorType) {
      continue;
    }
    std::uint64_t checkMask = 0;
    for (const QubitCoordinates& supportQubit : stabilizer.support) {
      const auto dataIt = std::find(patch.dataQubits.begin(), patch.dataQubits.end(), supportQubit);
      if (dataIt == patch.dataQubits.end()) {
        throw std::runtime_error("RotatedMinimumLogicalWeightByEnumeration: stabilizer support is not a data qubit");
      }
      checkMask ^= (std::uint64_t{1} << static_cast<std::uint64_t>(std::distance(patch.dataQubits.begin(), dataIt)));
    }
    checkMasks.push_back(checkMask);
  }

  std::uint64_t logicalMask = 0;
  for (const QubitCoordinates& logicalQubit : logicalRepresentative) {
    const auto dataIt = std::find(patch.dataQubits.begin(), patch.dataQubits.end(), logicalQubit);
    if (dataIt == patch.dataQubits.end()) {
      throw std::runtime_error("RotatedMinimumLogicalWeightByEnumeration: logical support is not a data qubit");
    }
    logicalMask ^= (std::uint64_t{1} << static_cast<std::uint64_t>(std::distance(patch.dataQubits.begin(), dataIt)));
  }

  const std::function<bool(std::size_t, std::size_t, std::uint64_t)> Search =
      [&](const std::size_t nextIndex, const std::size_t remainingWeight, const std::uint64_t mask) -> bool {
    if (remainingWeight == 0) {
      for (const std::uint64_t checkMask : checkMasks) {
        if (__builtin_popcountll(mask & checkMask) % 2 != 0) {
          return false;
        }
      }
      return __builtin_popcountll(mask & logicalMask) % 2 != 0;
    }
    const std::size_t dataCount = patch.dataQubits.size();
    if (nextIndex > dataCount || remainingWeight > dataCount - nextIndex) {
      return false;
    }
    const std::size_t lastStartIndex = dataCount - remainingWeight;
    for (std::size_t dataIndex = nextIndex; dataIndex <= lastStartIndex; ++dataIndex) {
      if (Search(dataIndex + 1, remainingWeight - 1, mask | (std::uint64_t{1} << dataIndex))) {
        return true;
      }
    }
    return false;
  };

  for (std::size_t weight = 1; weight <= maxWeight; ++weight) {
    if (Search(0, weight, 0)) {
      return weight;
    }
  }
  return maxWeight + 1;
}

////////////////////////////////////////////////////////////
/// @class RotatedSurfaceCodeTest
/// @brief Rotated-code geometry and decoding fixture with per-test logging restoration.
////////////////////////////////////////////////////////////
class RotatedSurfaceCodeTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Saves the logging level and silences this test.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      savedLogging = LOGGING;
      LOGGING = Logging::NONE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the logging level saved by SetUp.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      LOGGING = savedLogging;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging savedLogging = Logging::INFO;
};

////////////////////////////////////////////////////////////
/// @brief Literal paired Pauli insertion agrees with singleton XOR and ignores a foreign cached simulator.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, ExplicitPairOutcomesMatchPauliCompositionAndPreserveReferenceCache) {
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {{{0}, 'Z'}}};
  Encoding encoding("RotatedSurfaceCode(3)");
  RotatedValidationAccessor accessor("3");
  Noise noise("Depolarizing[CircuitLevel]", {1e-3, 1e-3, 1});
  const std::unordered_map<std::string, CircuitLayout> circuits{{"PairTest", BuildRotatedMemoryBody()}};
  const CircuitConfigurationMap contexts{{initialization, {{observable, "PairTest"}}}};
  InitializeRotatedExperiment(encoding, accessor, noise, circuits, contexts, "StabilizerState");
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_GE(schedule.size(), 2U);

  ////////////////////////////////////////////////////////////
  /// @brief Creates a literal X insertion at one validated localized site.
  ////////////////////////////////////////////////////////////
  const auto FaultAt = [&](const std::size_t site) {
    SampledFaultConfiguration configuration;
    auto& cycle = configuration[schedule[site].first.cycleIndex];
    auto& slot =
        ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                  : cycle.second);
    slot.first.push_back(site);
    slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at("X"));
    return configuration;
  };
  const auto first = FaultAt(0);
  const auto second = FaultAt(1);
  auto pair = first;
  for (const auto& [cycle, slots] : second) {
    auto& destination = pair[cycle];
    destination.first.first.insert(destination.first.first.end(), slots.first.first.begin(), slots.first.first.end());
    destination.first.second.insert(
        destination.first.second.end(), slots.first.second.begin(), slots.first.second.end());
    destination.second.first.insert(
        destination.second.first.end(), slots.second.first.begin(), slots.second.first.end());
    destination.second.second.insert(
        destination.second.second.end(), slots.second.second.begin(), slots.second.second.end());
  }
  const auto firstOutcomes = accessor.ComputeFaultConfigurationOutcomes(first, noise, initialization, observable);
  const auto secondOutcomes = accessor.ComputeFaultConfigurationOutcomes(second, noise, initialization, observable);
  const auto pairOutcomes = accessor.ComputeFaultConfigurationOutcomes(pair, noise, initialization, observable);

  ////////////////////////////////////////////////////////////
  /// @brief Encodes complete detector and logical parity for exact distribution comparison.
  ////////////////////////////////////////////////////////////
  const auto Signature = [](const FaultOutcome& outcome) {
    std::set<std::string> signature;
    for (const auto& detector : outcome.detectors) {
      const auto key = "D" + FaultOutcomeDetectorKey(detector);
      if (!signature.erase(key)) {
        signature.insert(key);
      }
    }
    for (const auto& [qubit, letters] : outcome.observables) {
      for (const auto letter : letters) {
        std::ostringstream key;
        key << 'L';
        for (const auto coordinate : qubit) {
          key << coordinate << ',';
        }
        key << letter;
        if (!signature.erase(key.str())) {
          signature.insert(key.str());
        }
      }
    }
    return signature;
  };
  std::map<std::set<std::string>, double> predicted;
  for (const auto& a : firstOutcomes) {
    for (const auto& b : secondOutcomes) {
      auto signature = Signature(a);
      for (const auto& key : Signature(b)) {
        if (!signature.erase(key)) {
          signature.insert(key);
        }
      }
      predicted[signature] += a.probability * b.probability;
    }
  }
  std::map<std::set<std::string>, double> observed;
  for (const auto& outcome : pairOutcomes) {
    observed[Signature(outcome)] += outcome.probability;
  }
  EXPECT_EQ(observed, predicted);
  accessor.InstallForeignReference(initialization);
  const auto repeated = accessor.ComputeFaultConfigurationOutcomes(pair, noise, initialization, observable);
  std::map<std::set<std::string>, double> repeatedDistribution;
  for (const auto& outcome : repeated) {
    repeatedDistribution[Signature(outcome)] += outcome.probability;
  }
  EXPECT_EQ(observed, repeatedDistribution);
  EXPECT_TRUE(accessor.HasForeignReference(initialization));
  auto invalid = first;
  invalid.begin()->second.first.first.push_back(schedule.size());
  EXPECT_THROW(
      accessor.ComputeFaultConfigurationOutcomes(invalid, noise, initialization, observable), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief A literal Clifford configuration with random logical readout retains both logical outcomes.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, ExplicitCliffordOutcomesResolveRandomLogicalReadout) {
  const PauliEigenstate initialization{{{0, 0}, {'X', true}}};
  const PauliOperator observable{false, {{{0, 0}, 'X'}}};
  Encoding encoding("RotatedSurfaceCode(3)");
  RotatedValidationAccessor accessor("3");
  Noise noise("Depolarizing[CircuitLevel]", {1e-3, 1e-3, 1});
  const std::unordered_map<std::string, CircuitLayout> circuits{{"Memory(+X)", {{{"I", {{0, 0}}}}}}};
  const CircuitConfigurationMap contexts{{initialization, {{observable, "Memory(+X)"}}}};
  InitializeRotatedExperiment(encoding, accessor, noise, circuits, contexts, "StabilizerState");
  const std::set<std::string> locations{"9|I|(0,2,0,0,)", "8|I|(0,1,0,0,)", "7|MZ|(1,1,0,1,)", "4|I|(0,0,0,0,)"};
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  SampledFaultConfiguration faults;
  std::size_t inserted = 0;
  for (std::size_t site = 0; site < schedule.size(); ++site) {
    const auto& location = schedule[site].first;
    if (!locations.contains(FaultOutcomeLocationKey(location))) {
      continue;
    }
    auto& cycle = faults[location.cycleIndex];
    auto& slot =
        ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                  : cycle.second);
    slot.first.push_back(site);
    slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at("WX"));
    ++inserted;
  }
  ASSERT_EQ(inserted, 4U);
  const auto outcomes = accessor.ComputeFaultConfigurationOutcomes(faults, noise, initialization, observable);
  double total = 0;
  double logicalFlipProbability = 0;
  std::map<std::set<std::string>, std::array<double, 2>> conditionalSigns;
  for (const auto& outcome : outcomes) {
    bool flip = false;
    for (const auto& [qubit, letters] : outcome.observables) {
      EXPECT_EQ(qubit, (QubitCoordinates{0, 0}));
      for (const char letter : letters) {
        if (letter == 'Z' || letter == 'Y') {
          flip = (!flip);
        }
      }
    }
    std::set<std::string> detectors;
    for (const auto& detector : outcome.detectors) {
      detectors.insert(FaultOutcomeDetectorKey(detector));
    }
    conditionalSigns[detectors][flip] += outcome.probability;
    total += outcome.probability;
    if (flip) {
      logicalFlipProbability += outcome.probability;
    }
  }
  EXPECT_DOUBLE_EQ(total, 1.0);
  EXPECT_DOUBLE_EQ(logicalFlipProbability, 0.5);
  for (const auto& [detectors, probabilities] : conditionalSigns) {
    (void)detectors;
    EXPECT_DOUBLE_EQ(probabilities[0], probabilities[1]);
  }
}

////////////////////////////////////////////////////////////
/// @brief Literal two-Clifford execution retains a measured no-flip branch in all three logical bases.
///
/// The branch has probability 1/16. Other physical configurations can share this
/// syndrome with a different logical outcome; this test checks the branch distribution,
/// not whether a syndrome-only decoder can correct every such configuration.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, ExplicitCliffordPairRetainsMeasuredNoFlipBranch) {
  const std::set<std::string> locations{"9|I|(0,2,0,0,)", "10|CNOT|(3,3,0,1,)"};
  const std::set<std::string> targetDetectors{
      "XCheck|4,3,0,1,:1,;", "ZCheck|1,4,0,1,:1,;", "ZCheck|3,3,0,1,:1,;", "ZCheck|3,3,0,1,:2,;"};
  for (const char axis : {'X', 'Y', 'Z'}) {
    SCOPED_TRACE(axis);
    PauliEigenstate initialization;
    if (axis != 'Z') {
      initialization[{0, 0}] = {axis, true};
    }
    const PauliOperator observable{false, {{{0, 0}, axis}}};
    const std::string identifier = "Memory(+" + std::string(1, axis) + ")";
    Encoding encoding("RotatedSurfaceCode(3)");
    RotatedValidationAccessor accessor("3");
    Noise noise("Depolarizing[CircuitLevel]", {1e-3, 1e-3, 1});
    const std::unordered_map<std::string, CircuitLayout> circuits{{identifier, {{{"I", {{0, 0}}}}}}};
    const CircuitConfigurationMap contexts{{initialization, {{observable, identifier}}}};
    InitializeRotatedExperiment(encoding, accessor, noise, circuits, contexts, "StabilizerState");
    SampledFaultConfiguration faults;
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    std::size_t inserted = 0;
    for (std::size_t site = 0; site < schedule.size(); ++site) {
      const auto& location = schedule[site].first;
      if (!locations.contains(FaultOutcomeLocationKey(location))) {
        continue;
      }
      auto& cycle = faults[location.cycleIndex];
      auto& slot =
          ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                    : cycle.second);
      slot.first.push_back(site);
      slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at("WX"));
      ++inserted;
    }
    ASSERT_EQ(inserted, 2U);
    double total = 0.0;
    double matchingMass = 0.0;
    double flippedMass = 0.0;
    for (const auto& outcome : accessor.ComputeFaultConfigurationOutcomes(faults, noise, initialization, observable)) {
      total += outcome.probability;
      std::set<std::string> detectors;
      for (const auto& detector : outcome.detectors) {
        detectors.insert(FaultOutcomeDetectorKey(detector));
      }
      if (detectors != targetDetectors) {
        continue;
      }
      matchingMass += outcome.probability;
      bool flipped = false;
      for (const auto& [qubit, letters] : outcome.observables) {
        EXPECT_EQ(qubit, (QubitCoordinates{0, 0}));
        for (const auto letter : letters) {
          if (letter != axis && letter != 'I') {
            flipped = (!flipped);
          }
        }
      }
      if (flipped) {
        flippedMass += outcome.probability;
      }
    }
    EXPECT_DOUBLE_EQ(total, 1.0);
    EXPECT_DOUBLE_EQ(matchingMass, 1.0 / 16.0);
    EXPECT_DOUBLE_EQ(flippedMass, 0.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies constructs through factory and normalizes arguments.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, ConstructsThroughFactoryAndNormalizesArguments) {
  EXPECT_NO_THROW({ Encoding encoding("RotatedSurfaceCode(3)"); });
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("RotatedSurfaceCode"), "RotatedSurfaceCode(3)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("RotatedSurfaceCode(distance=5)"), "RotatedSurfaceCode(5)");
  EXPECT_THROW({ Encoding encoding("RotatedSurfaceCode(2)"); }, std::invalid_argument);
  EXPECT_THROW({ Encoding encoding("RotatedSurfaceCode(1)"); }, std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Surface circuits accept MWPM and reject Native, including mixed decoder lists and direct runs.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, DecoderSupportRejectsNative) {
  for (const std::string scheme : {"RotatedSurfaceCode(3)", "RotatedSurfaceCode(5)"}) {
    Encoding encoding(scheme);
    EXPECT_TRUE(encoding().CheckDecoderSupport({"MWPM"}));
    EXPECT_TRUE(encoding().DecoderPreservesCodeDistance("MWPM"));
    EXPECT_THROW(encoding().CheckDecoderSupport({NATIVE_DECODER_IDENTIFIER}), std::invalid_argument);
    EXPECT_THROW(encoding().CheckDecoderSupport({"MWPM", NATIVE_DECODER_IDENTIFIER}), std::invalid_argument);
    EXPECT_THROW(encoding().CheckDecoderSupport({NATIVE_DECODER_IDENTIFIER, "MWPM"}), std::invalid_argument);
  }
  for (const std::vector<std::string>& decoders :
       {std::vector<std::string>{"Native"}, {"MWPM", "Native"}, {"Native", "MWPM"}}) {
    EXPECT_THROW(
        Memory(
            "Memory(+Z)",
            "Depolarizing[CodeCapacity]",
            ROTATED_TEST_NOISE_RANGE,
            DEFAULT_PHYSICAL_METRIC,
            "RotatedSurfaceCode(3)",
            decoders,
            "StabilizerState",
            true),
        std::invalid_argument);
  }
  for (const std::string scheme : {"None", "SteaneCode(1|3)", "FourTwoTwoCode(1)"}) {
    Encoding encoding(scheme);
    EXPECT_FALSE(encoding().CheckDecoderSupport({NATIVE_DECODER_IDENTIFIER}));
  }
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
  InitializeRotatedEncoding(
      encoding,
      noise,
      BuildRotatedMemoryBody(),
      PauliEigenstate{{{0}, {'Z', true}}},
      PauliOperator{false, {}},
      "Memory(+Z)");
  Decoding native({NATIVE_DECODER_IDENTIFIER});
  EXPECT_THROW((void)encoding().Run(noise, native), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Code-capacity idle memory has one ideal extraction round and data-only fault locations.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CodeCapacityMemoryRetainsOneRoundAndDataNoise) {
  for (const std::size_t distance : {3, 5, 7}) {
    Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
    Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
    InitializeRotatedEncoding(encoding, noise, BuildRotatedMemoryBody(), {{{0}, {'Y', true}}}, {false, {{{0}, 'Y'}}});
    const auto& batches = encoding().GetEncodedCircuit();
    ASSERT_EQ(batches.size(), 1U);
    ASSERT_EQ(batches.front().size(), 1U);
    EXPECT_EQ(batches.front().front().size(), 8U);
    EXPECT_EQ(noise.localization().GetFaultLocationCount(), distance * distance);
    const auto& data = AsRotatedSurfaceCode(encoding).GetPatchGeometry(0).dataQubits;
    for (const auto& [location, channel] : noise.localization().GetEncodedLocalizedSchedule()) {
      EXPECT_EQ(location.cycleIndex, 0U);
      for (const auto& q : location.qubits) {
        EXPECT_NE(std::find(data.begin(), data.end(), q), data.end());
      }
    }
    const auto description = encoding().DescribeCircuit("RotatedCircuit", noise, "StabilizerState");
    EXPECT_TRUE(
        std::any_of(description.spacetimeDefects.begin(), description.spacetimeDefects.end(), [](const auto& face) {
          return !face.ideal && !face.temporal && (face.type == 'X' || face.type == 'Z');
        }));
  }
}

////////////////////////////////////////////////////////////
/// @brief Noisy Y preparation preserves both eigenvalue signs through memory, H and CNOT.
/// Ideal Pauli readout independently checks preparation; noisy readout checks the full pipeline.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, DirectNoisyYPreparationPreservesLogicalSigns) {
  for (const bool negative : {false, true}) {
    for (const std::string operation : {"I", "H", "CNOT"}) {
      for (const bool noisyReadout : {false, true}) {
        SCOPED_TRACE(operation + (negative ? " -Y" : " +Y") + (noisyReadout ? " noisy" : " ideal"));
        Noise noise("Depolarizing[CircuitLevel(0)]", {0, 0, 1});
        Encoding encoding("RotatedSurfaceCode(3)");
        PauliEigenstate initial{{{0}, {'Y', !negative}}};
        PauliOperator observable{negative != (operation == "H"), {{{0}, 'Y'}}};
        CircuitLayout body{{{negative ? "R_Y" : "RY", {{0}}}}, {{operation, {{0}}}}};
        if (operation == "CNOT") {
          initial[{1}] = {'X', true};
          body.front()["RX"] = {{1}};
          body.back()["CNOT"].push_back({1});
          observable.second[{1}] = 'X';
        }
        if (noisyReadout) {
          body.push_back({{"MY", {{0}}}});
          if (operation == "CNOT") {
            body.back()["MX"] = {{1}};
          }
        }
        encoding().Initialize(
            {{"test", body}}, {{initial, {{observable, "test"}}}}, noise, true, noisyReadout, "StabilizerState");
        noise.localization().Initialize(encoding, noise);
        noise.localization().ConstructNoiseMap(encoding, noise);
        const auto description = encoding().DescribeCircuit("test", noise, "StabilizerState");
        EXPECT_FALSE(description.cachedPreparation);
        EXPECT_EQ(description.idealReadout, !noisyReadout);
        Decoding decoding({"MWPM"});
        for (int sample = 0; sample < 16; ++sample) {
          const auto results = encoding().Run(noise, decoding);
          EXPECT_NEAR(results.acceptedTrials.at("MWPM").at("test").at(0).trialExpectation, 1.0, ROUNDING_TOLERANCE);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Parallel Y preparations keep separate caps and independent signed output frames.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, ParallelYPreparationsRemainIndependent) {
  Noise noise("Depolarizing[CircuitLevel(0)]", {0, 0, 1});
  Encoding encoding("RotatedSurfaceCode(3)");
  const PauliEigenstate initial{{{0}, {'Y', true}}, {{1}, {'Y', false}}};
  const PauliOperator observable{true, {{{0}, 'Y'}, {{1}, 'Y'}}};
  const CircuitLayout body{{{"RY", {{0}}}, {"R_Y", {{1}}}}, {{"I", {{0}, {1}}}}};
  encoding().Initialize({{"test", body}}, {{initial, {{observable, "test"}}}}, noise, true, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  const auto description = encoding().DescribeCircuit("test", noise, "StabilizerState");
  std::size_t caps = 0;
  for (const auto& face : description.spacetimeDefects) {
    if (face.label == "Mixed-basis Y preparation") {
      ++caps;
      for (const auto& a : face.vertices) {
        for (const auto& b : face.vertices) {
          EXPECT_LE(std::abs(a[0] - b[0]), 3.0);
          EXPECT_LE(std::abs(a[1] - b[1]), 3.0);
        }
      }
    }
  }
  EXPECT_EQ(caps, 4U);
  Decoding decoding({"MWPM"});
  for (int sample = 0; sample < 16; ++sample) {
    EXPECT_DOUBLE_EQ(encoding().Run(noise, decoding).acceptedTrials.at("MWPM").at("test").at(0).trialExpectation, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct noisy-path Y memory on the StateVector backend returns unit fidelity for both signs.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, DirectYMemoryStateVectorAgrees) {
  for (const bool negative : {false, true}) {
    Noise noise("Depolarizing[CircuitLevel(0)]", {0, 0, 1});
    Encoding encoding("RotatedSurfaceCode(3)");
    const PauliEigenstate initial{{{0}, {'Y', !negative}}};
    const PauliOperator observable{negative, {{{0}, 'Y'}}};
    const CircuitLayout body{{{negative ? "R_Y" : "RY", {{0}}}}, {{"I", {{0}}}}, {{"MY", {{0}}}}};
    encoding().Initialize({{"test", body}}, {{initial, {{observable, "test"}}}}, noise, true, true, "StateVector");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    Decoding decoding({"MWPM"});
    for (int sample = 0; sample < 4; ++sample) {
      EXPECT_NEAR(
          encoding().Run(noise, decoding, "StateVector").acceptedTrials.at("MWPM").at("test").at(0).trialExpectation,
          1.0,
          ACCUMULATED_ROUNDING_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies builds distance three and five patch geometry.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, BuildsDistanceThreeAndFivePatchGeometry) {
  for (const auto& encodingName : {std::string("RotatedSurfaceCode(3)"), std::string("RotatedSurfaceCode(5)")}) {
    Encoding encoding(encodingName);
    Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
    InitializeRotatedEncoding(
        encoding, noise, BuildRotatedMemoryBody(), PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{false, {}});

    const RotatedSurfaceCode& rotatedCode = AsRotatedSurfaceCode(encoding);
    const std::size_t distance = rotatedCode.GetDistance();
    const RotatedPatchGeometry& patch = rotatedCode.GetPatchGeometry(0);
    const auto& stabilizers = rotatedCode.GetStabilizerSpecs(0);

    EXPECT_EQ(patch.dataQubits.size(), distance * distance);
    EXPECT_EQ(patch.syndromeQubits.size(), (distance * distance) - 1U);
    EXPECT_EQ(stabilizers.size(), (distance * distance) - 1U);
    EXPECT_EQ(patch.logicalXRepresentative.size(), distance);
    EXPECT_EQ(patch.logicalZRepresentative.size(), distance);
    ASSERT_FALSE(stabilizers.empty());
    EXPECT_EQ(stabilizers.front().pauliType, 'Z');
    EXPECT_FALSE(stabilizers.front().support.empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies rotated patch stabilizers have requested Calderbank-Shor-Steane (CSS) distance.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, RotatedPatchStabilizersHaveRequestedCssDistance) {
  for (const std::size_t distance : {std::size_t{3}, std::size_t{5}}) {
    Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
    Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
    InitializeRotatedEncoding(
        encoding, noise, BuildRotatedMemoryBody(), PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{false, {}});

    const RotatedSurfaceCode& rotatedCode = AsRotatedSurfaceCode(encoding);
    const RotatedPatchGeometry& patch = rotatedCode.GetPatchGeometry(0);
    const auto& stabilizers = rotatedCode.GetStabilizerSpecs(0);
    const std::size_t distanceSize = distance;

    EXPECT_EQ(
        std::count_if(
            stabilizers.begin(),
            stabilizers.end(),
            [](const RotatedStabilizerSpec& stabilizer) { return stabilizer.support.size() == 2; }),
        2 * (distance - 1));
    EXPECT_EQ(
        std::count_if(
            stabilizers.begin(),
            stabilizers.end(),
            [](const RotatedStabilizerSpec& stabilizer) { return stabilizer.support.size() == 1; }),
        0);
    EXPECT_EQ(RotatedMinimumLogicalWeightByEnumeration(patch, stabilizers, 'X', distance), distanceSize);
    EXPECT_EQ(RotatedMinimumLogicalWeightByEnumeration(patch, stabilizers, 'Z', distance), distanceSize);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies uses mirrored hook safe CNOT schedule including boundaries.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, UsesMirroredHookSafeCnotScheduleIncludingBoundaries) {
  for (const std::size_t distance : {std::size_t{3}, std::size_t{5}}) {
    Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
    Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
    InitializeRotatedEncoding(
        encoding, noise, BuildRotatedMemoryBody(), PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{false, {}});

    const RotatedSurfaceCode& rotatedCode = AsRotatedSurfaceCode(encoding);
    const RotatedPatchGeometry& patch = rotatedCode.GetPatchGeometry(0);
    const auto& stabilizers = rotatedCode.GetStabilizerSpecs(0);
    for (const RotatedStabilizerSpec& stabilizer : stabilizers) {
      if (stabilizer.support.size() == 4) {
        EXPECT_EQ(
            stabilizer.scheduleOrder,
            (stabilizer.pauliType == 'Z') ? (std::vector<std::size_t>{3, 2, 1, 0})
                                          : (std::vector<std::size_t>{3, 1, 2, 0}));
        continue;
      }

      ASSERT_EQ(stabilizer.support.size(), 2u);
      const auto firstDataIt = std::find(patch.dataQubits.begin(), patch.dataQubits.end(), stabilizer.support.front());
      ASSERT_NE(firstDataIt, patch.dataQubits.end());
      const std::size_t firstDataIndex = static_cast<std::size_t>(std::distance(patch.dataQubits.begin(), firstDataIt));
      const bool topOrLeft =
          ((stabilizer.pauliType == 'Z') ? firstDataIndex < distance : firstDataIndex % distance == 0);
      EXPECT_EQ(
          stabilizer.scheduleOrder, topOrLeft ? (std::vector<std::size_t>{1, 0}) : (std::vector<std::size_t>{3, 2}));
    }

    for (std::size_t scheduleIndex = 0; scheduleIndex < 4; ++scheduleIndex) {
      std::unordered_map<QubitCoordinates, std::size_t, ProjectHash<QubitCoordinates>> qubitUseCount;
      for (const RotatedStabilizerSpec& stabilizer : stabilizers) {
        for (std::size_t supportIndex = 0; supportIndex < stabilizer.support.size(); ++supportIndex) {
          if (stabilizer.scheduleOrder[supportIndex] != scheduleIndex) {
            continue;
          }
          ++qubitUseCount[stabilizer.ancilla];
          ++qubitUseCount[stabilizer.support[supportIndex]];
        }
      }
      for (const auto& [qubit, useCount] : qubitUseCount) {
        (void)qubit;
        EXPECT_EQ(useCount, 1u) << "CNOT collision in schedule cycle " << scheduleIndex;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies fault-free memory decoded by MWPM has unit fidelity.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, FaultFreeMemoryProducesUnitFidelity) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
  InitializeRotatedEncoding(
      encoding,
      noise,
      BuildRotatedMemoryBody(),
      PauliEigenstate{{{0}, {'Z', true}}},
      PauliOperator{false, {}},
      "Memory(+Z)");

  Decoding decoding({"MWPM"});
  const auto results = encoding().Run(noise, decoding);
  ASSERT_TRUE(results.acceptedTrials.contains("MWPM"));
  ASSERT_TRUE(results.acceptedTrials.at("MWPM").contains("Memory(+Z)"));
  EXPECT_DOUBLE_EQ(results.acceptedTrials.at("MWPM").at("Memory(+Z)").at(0).trialExpectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies ideal initialization completes on the StateVector backend.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, StateVectorIdealInitializationSucceeds) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts{
      {"StateVectorInitialization", BuildRotatedMemoryBody()}};
  CircuitConfigurationMap initializationObservables{{initialization, {{observable, "StateVectorInitialization"}}}};

  EXPECT_NO_THROW(encoding().Initialize(circuitLayouts, initializationObservables, noise, false, false, "StateVector"));
}

////////////////////////////////////////////////////////////
/// @brief Verifies syndrome rounds contain data ancilla couplings.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, SyndromeRoundsContainDataAncillaCouplings) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[Phenomenological]", ROTATED_TEST_NOISE_RANGE);
  InitializeRotatedEncoding(
      encoding,
      noise,
      BuildRotatedMemoryBody(),
      PauliEigenstate{{{0}, {'Z', true}}},
      PauliOperator{false, {}},
      "SyndromeCouplings");

  std::size_t cnotOperands = 0;
  std::size_t syndromeMeasurements = 0;
  for (const auto& encodedCycle : encoding().GetEncodedCircuit()) {
    for (const CircuitLayout& subcircuit : encodedCycle) {
      for (const InstructionCycle& instructionCycle : subcircuit) {
        const auto cnotIt = instructionCycle.find("CNOT");
        if (cnotIt != instructionCycle.end()) {
          cnotOperands += cnotIt->second.size();
        }
        const auto mxIt = instructionCycle.find("MX");
        if (mxIt != instructionCycle.end()) {
          syndromeMeasurements += mxIt->second.size();
        }
        const auto mzIt = instructionCycle.find("MZ");
        if (mzIt != instructionCycle.end()) {
          syndromeMeasurements += mzIt->second.size();
        }
      }
    }
  }

  EXPECT_GT(cnotOperands, 0U);
  EXPECT_EQ(cnotOperands % 2U, 0U);
  EXPECT_GT(syndromeMeasurements, 0U);
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit level memory components use eight cycle syndrome rounds.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelMemoryComponentsUseEightCycleSyndromeRounds) {
  const auto memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_WRST);
  ASSERT_EQ(memoryComponents.size(), 36U);

  for (const std::size_t distance :
       {std::size_t{3},
        std::size_t{5},
        std::size_t{7},
        std::size_t{9},
        std::size_t{11},
        std::size_t{15},
        std::size_t{25}}) {
    const std::size_t expectedFaultLocations = ExpectedCircuitLevelMemoryFaultLocations(distance);
    for (const std::string& componentConfig : memoryComponents) {
      Memory memory(
          componentConfig,
          "Depolarizing[CircuitLevel]",
          ROTATED_TEST_NOISE_RANGE,
          DEFAULT_PHYSICAL_METRIC,
          "RotatedSurfaceCode(" + std::to_string(distance) + ")",
          {},  // Schedule-only probe; no recovery or decoder calibration is needed.
          "StabilizerState",
          true);
      EXPECT_EQ(memory.noise.localization().GetEncodedLocalizedSchedule().size(), expectedFaultLocations)
          << "Unexpected rotated surface-code circuit-level fault count for " << componentConfig
          << " at d=" << distance;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit level projection fault outcomes are cold cache deterministic.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelProjectionFaultOutcomesAreColdCacheDeterministic) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimRotatedProjectionDeterminismTest");

  const std::string firstDigest = BuildRotatedCircuitLevelProjectionFaultOutcomeDigest();
  std::filesystem::remove_all(RESOURCES_PATH);
  std::filesystem::create_directories(RESOURCES_PATH);
  const std::string secondDigest = BuildRotatedCircuitLevelProjectionFaultOutcomeDigest();

  EXPECT_EQ(firstDigest, secondDigest);
}

////////////////////////////////////////////////////////////
/// @brief Verifies concurrent fault-outcome cache misses return matching outcome digests.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, ConcurrentFaultOutcomeCacheMissesReturnMatchingOutcomes) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestResourcesPath() / "RotatedConcurrentFaultOutcomeCacheTest");
  const auto BuildDigest = [] {
    constexpr double noiseParameter = 1e-3;
    Encoding encoding("RotatedSurfaceCode(3)");
    Noise noise("Depolarizing[CodeCapacity]", {noiseParameter, noiseParameter, 1});
    InitializeRotatedEncoding(
        encoding,
        noise,
        BuildRotatedMemoryBody(),
        PauliEigenstate{},
        PauliOperator{false, {{{0, 0}, 'Z'}}},
        "ConcurrentCache");
    return RotatedFaultOutcomesCanonicalDigest(encoding().GetFaultOutcomes(noise, "ConcurrentCache"));
  };

  const std::string expectedDigest = BuildDigest();
  std::size_t removedArtifacts = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(RESOURCES_PATH)) {
    if (entry.is_regular_file() && entry.path().filename() == "FaultOutcomes.bin") {
      removedArtifacts += (std::filesystem::remove(entry.path()) ? 1U : 0U);
    }
  }
  ASSERT_GT(removedArtifacts, 0U);

  constexpr std::size_t concurrentBuilds = 4;
  std::latch ready(concurrentBuilds);
  std::latch start(1);
  std::array<std::future<std::string>, concurrentBuilds> futures;
  for (auto& future : futures) {
    future = std::async(std::launch::async, [&] {
      ready.count_down();
      start.wait();
      return BuildDigest();
    });
  }
  ready.wait();
  start.count_down();

  for (auto& future : futures) {
    EXPECT_EQ(future.get(), expectedDigest);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies circuit level projection fault outcomes depend on noise placement.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelProjectionFaultOutcomesDependOnNoisePlacement) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimRotatedProjectionPlacementTest");

  const auto before = BuildRotatedCircuitLevelProjectionFaultOutcomeSnapshot(NoisePlacement::BEFORE);
  const auto after = BuildRotatedCircuitLevelProjectionFaultOutcomeSnapshot(NoisePlacement::AFTER);

  EXPECT_EQ(before.localizedSites, after.localizedSites);
  EXPECT_NE(before.digest, after.digest)
      << "At least one ordinary-gate fault must propagate differently across the ideal gate.";

  bool foundChangedOrdinaryBranch = false;
  bool decodedChangedBranch = false;
  for (const char axis : {'X', 'Y', 'Z'}) {
    const auto& beforeEvents = before.faultEventsByAxis.at(axis);
    const auto& afterEvents = after.faultEventsByAxis.at(axis);
    std::unordered_map<std::string, const FaultEvent*> afterByFaultKey;
    for (const FaultEvent& event : afterEvents) {
      afterByFaultKey.emplace(RotatedFaultOutcomeKey(event.circuitLocation, event.faultOperationType), &event);
    }

    Noise beforeNoise("Depolarizing[CircuitLevel]", {1e-3, 1e-3, 1}, DEFAULT_PHYSICAL_METRIC, NoisePlacement::BEFORE);
    Noise afterNoise("Depolarizing[CircuitLevel]", {1e-3, 1e-3, 1}, DEFAULT_PHYSICAL_METRIC, NoisePlacement::AFTER);
    Decoding beforeDecoding({"MWPM"});
    Decoding afterDecoding({"MWPM"});
    beforeDecoding.Initialize(beforeEvents, beforeNoise);
    afterDecoding.Initialize(afterEvents, afterNoise);

    for (const FaultEvent& beforeEvent : beforeEvents) {
      const std::string& operationType = beforeEvent.circuitLocation.operationType;
      if (SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.contains(operationType) ||
          SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.contains(operationType)) {
        continue;
      }
      const std::string faultKey = RotatedFaultOutcomeKey(beforeEvent.circuitLocation, beforeEvent.faultOperationType);
      const auto afterIt = afterByFaultKey.find(faultKey);
      ASSERT_NE(afterIt, afterByFaultKey.end()) << faultKey;
      const FaultEvent& afterEvent = *afterIt->second;
      if (RotatedFaultOutcomesCanonicalDigest({beforeEvent}) == RotatedFaultOutcomesCanonicalDigest({afterEvent})) {
        continue;
      }
      foundChangedOrdinaryBranch = true;
      if (beforeEvent.outcomes.size() != 1 || afterEvent.outcomes.size() != 1) {
        continue;
      }

      const FaultOutcome& beforeOutcome = beforeEvent.outcomes.front();
      const FaultOutcome& afterOutcome = afterEvent.outcomes.front();
      const auto beforeCorrections = beforeDecoding.Decode(beforeOutcome.detectors);
      const auto afterCorrections = afterDecoding.Decode(afterOutcome.detectors);
      if (beforeCorrections.at("MWPM") == beforeOutcome.observables &&
          afterCorrections.at("MWPM") == afterOutcome.observables) {
        decodedChangedBranch = true;
        break;
      }
    }
    if (decodedChangedBranch) {
      break;
    }
  }
  EXPECT_TRUE(foundChangedOrdinaryBranch);
  EXPECT_TRUE(decodedChangedBranch) << "A changed branch should decode to its placement-specific logical flips.";
  EXPECT_TRUE(RotatedPathContainingExists(RESOURCES_PATH, {"NoisePlacement", "Before", "FaultOutcomes.bin"}));
  EXPECT_TRUE(RotatedPathContainingExists(RESOURCES_PATH, {"NoisePlacement", "After", "FaultOutcomes.bin"}));
}

////////////////////////////////////////////////////////////
/// @brief Verifies MWPM corrects selected idle-data faults through t for all memory components.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelMwpmMemoryCorrectsSelectedIdleDataFaultsThroughT) {
  constexpr double noiseParameter = 1e-3;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const std::vector<std::string> memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_WRST);
  ASSERT_EQ(memoryComponents.size(), 36U);

  for (const std::size_t distance : {std::size_t{3}, std::size_t{5}, std::size_t{7}}) {
    const std::size_t maxCorrectableFaultCount = (distance - 1) / 2;
    std::unordered_map<std::string, CircuitLayout> circuitLayouts;
    CircuitConfigurationMap initializationObservableConfigs;
    for (const std::string& circuitId : memoryComponents) {
      const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
      const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
      const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
      circuitLayouts[circuitId] = {{{"I", {{0, 0}}}}};
      initializationObservableConfigs[initialization].push_back({observable, circuitId});
    }

    Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
    RotatedValidationAccessor rotatedAccessor(std::to_string(distance));
    Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange);
    noise.localization().UpdateNoiseParameter(noiseParameter, 1);
    InitializeRotatedExperiment(
        encoding, rotatedAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

    for (const char decoderAxis : {'X', 'Y', 'Z'}) {
      Decoding decoding({"MWPM"});
      decoding.Initialize(
          rotatedAccessor.GetFaultOutcomesForInit(
              noise, "Memory(WRST)", BuildRotatedProjectionDecoderInitialization(decoderAxis)),
          noise);

      for (const std::string& circuitId : memoryComponents) {
        const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
        const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
        const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
        const char projectionAxis = RotatedMemoryProjectionAxis(eigenstate);
        if (projectionAxis != decoderAxis) {
          continue;
        }
        const double idealExpectation = IdealRotatedMemoryProjectorExpectation(eigenstate);
        const std::string faultOperation = ((projectionAxis == 'X') ? "Z" : "X");
        for (std::size_t faultCount = 0; faultCount <= maxCorrectableFaultCount; ++faultCount) {
          const SampledFaultConfiguration faultConfiguration =
              BuildIdleDataFaultConfiguration(noise, faultCount, faultOperation, projectionAxis, distance);
          const TrialData trial = rotatedAccessor.RunConfiguredTrial(
              decoding, initialization, observable, faultConfiguration, "StabilizerState");
          EXPECT_EQ(CountSampledFaultLocations(trial), faultCount)
              << circuitId << " at d=" << distance << " did not run with the requested fault count";
          EXPECT_DOUBLE_EQ(trial.trialExpectation, idealExpectation)
              << circuitId << " at d=" << distance << " with faultCount=" << faultCount
              << " should decode circuit-level depolarizing faults through t=" << maxCorrectableFaultCount
              << " faults:" << DescribeSampledFaults(noise, trial);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies the average (AVG) decoder context corrects selected idle-data faults through t.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelMwpmAverageMemoryCorrectsSelectedIdleDataFaultsThroughT) {
  constexpr double noiseParameter = 1e-3;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const std::vector<std::string> memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_AVG);
  ASSERT_EQ(memoryComponents.size(), 6U);

  for (const std::size_t distance : {std::size_t{3}, std::size_t{5}, std::size_t{7}}) {
    const std::size_t maxCorrectableFaultCount = (distance - 1) / 2;
    std::unordered_map<std::string, CircuitLayout> circuitLayouts;
    CircuitConfigurationMap initializationObservableConfigs;
    for (const std::string& circuitId : memoryComponents) {
      const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
      const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
      const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
      circuitLayouts[circuitId] = {{{"I", {{0, 0}}}}};
      initializationObservableConfigs[initialization].push_back({observable, circuitId});
    }

    Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
    RotatedValidationAccessor rotatedAccessor(std::to_string(distance));
    Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange);
    noise.localization().UpdateNoiseParameter(noiseParameter, 1);
    InitializeRotatedExperiment(
        encoding, rotatedAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

    Decoding decoding({"MWPM"});
    decoding.Initialize(encoding, noise, "Memory(AVG)");

    for (const std::string& circuitId : memoryComponents) {
      const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
      const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
      const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
      const char projectionAxis = RotatedMemoryProjectionAxis(eigenstate);
      const double idealExpectation = IdealRotatedMemoryProjectorExpectation(eigenstate);
      const std::string faultOperation = ((projectionAxis == 'X') ? "Z" : "X");
      for (std::size_t faultCount = 0; faultCount <= maxCorrectableFaultCount; ++faultCount) {
        const SampledFaultConfiguration faultConfiguration =
            BuildIdleDataFaultConfiguration(noise, faultCount, faultOperation, projectionAxis, distance);
        const TrialData trial = rotatedAccessor.RunConfiguredTrial(
            decoding, initialization, observable, faultConfiguration, "StabilizerState");
        EXPECT_EQ(CountSampledFaultLocations(trial), faultCount);
        EXPECT_DOUBLE_EQ(trial.trialExpectation, idealExpectation)
            << circuitId << " at d=" << distance
            << " should decode the AVG composite path with faultCount=" << faultCount << ":"
            << DescribeSampledFaults(noise, trial);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies MWPM corrects all returned nonsynthetic single-fault outcomes at distance three.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelMwpmCorrectsAllEnumeratedSingleFaultOutcomesAtDistanceThree) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestResourcesPath() / "RotatedSingleStabilizerFaultTest");
  constexpr double noiseParameter = 1e-3;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const std::vector<std::string> memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_AVG);
  ASSERT_EQ(memoryComponents.size(), 6U);

  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initializationObservableConfigs;
  for (const std::string& circuitId : memoryComponents) {
    const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
    const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
    const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
    circuitLayouts[circuitId] = {{{"I", {{0, 0}}}}};
    initializationObservableConfigs[initialization].push_back({observable, circuitId});
  }

  Encoding encoding("RotatedSurfaceCode(3)");
  RotatedValidationAccessor rotatedAccessor("3");
  Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange);
  noise.localization().UpdateNoiseParameter(noiseParameter, 1);
  InitializeRotatedExperiment(
      encoding, rotatedAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  Decoding decoding({"MWPM"});
  decoding.Initialize(encoding, noise, "Memory(AVG)");
  const QubitCoordinates logicalQubit{0, 0};
  const std::size_t expectedFaultLabels = GetStabilizerChannelCircuitLayouts(1).size() - 1U;

  for (const char projectionAxis : {'X', 'Y', 'Z'}) {
    SCOPED_TRACE(::testing::Message() << "projection=" << projectionAxis);
    const std::string decoderCircuitId = "Memory(+" + std::string(1, projectionAxis) + ")";
    const std::vector<FaultEvent> faultEvents = rotatedAccessor.GetFaultOutcomesForInit(
        noise, "Memory", BuildRotatedProjectionDecoderInitialization(projectionAxis));
    std::unordered_set<std::string> checkedLabels;
    std::size_t checkedFaultOutcomes = 0;
    std::size_t multiDetectorFaultOutcomes = 0;
    std::size_t failedFaultOutcomes = 0;
    std::string firstFailure;
    for (const FaultEvent& faultEvent : faultEvents) {
      if (faultEvent.synthetic) {
        continue;
      }
      checkedLabels.insert(faultEvent.faultOperationType);
      for (const FaultOutcome& outcome : faultEvent.outcomes) {
        if (outcome.detectors.size() > 2U) {
          ++multiDetectorFaultOutcomes;
        }
        const auto decodedByDecoder =
            decoding.DecodeWithContext(rotatedAccessor, noise, decoderCircuitId, outcome.detectors);
        const auto mwpmIt = decodedByDecoder.find("MWPM");
        ASSERT_NE(mwpmIt, decodedByDecoder.end());
        const bool rawAnticommutes =
            RotatedLogicalFlipsAnticommuteWithAxis(outcome.observables, logicalQubit, projectionAxis);
        const bool decodedAnticommutes =
            RotatedLogicalFlipsAnticommuteWithAxis(mwpmIt->second, logicalQubit, projectionAxis);
        if (rawAnticommutes ^ decodedAnticommutes) {
          ++failedFaultOutcomes;
          if (firstFailure.empty()) {
            const std::size_t xChecks =
                std::count_if(outcome.detectors.begin(), outcome.detectors.end(), [](const Detector& detector) {
                  return detector.family == DetectorFamily::X_CHECK;
                });
            const std::size_t zChecks = outcome.detectors.size() - xChecks;
            std::ostringstream failure;
            failure << "first failure: fault=" << faultEvent.faultOperationType << " branch=" << outcome.branchId
                    << " at " << RotatedLocationKey(faultEvent.circuitLocation)
                    << " detectors=" << outcome.detectors.size() << " (XCheck=" << xChecks << ", ZCheck=" << zChecks
                    << ")"
                    << " raw=" << rawAnticommutes << " decoded=" << decodedAnticommutes
                    << " detector-set=" << RotatedDetectorSetKey(outcome.detectors);
            firstFailure = failure.str();
          }
        }
        ++checkedFaultOutcomes;
      }
    }
    EXPECT_EQ(checkedLabels.size(), expectedFaultLabels);
    for (const char* resetLabel : {"RX", "RY", "RZ", "R_X", "R_Y", "R_Z"}) {
      EXPECT_TRUE(checkedLabels.contains(resetLabel));
    }
    EXPECT_GT(checkedFaultOutcomes, 0U);
    EXPECT_GT(multiDetectorFaultOutcomes, 0U) << "No correlated single-fault detector outcome was exercised";
    EXPECT_EQ(failedFaultOutcomes, 0U) << "MWPM failed " << failedFaultOutcomes << " of " << checkedFaultOutcomes
                                       << " exact single-fault branches at d=3; " << firstFailure;
  }
}

////////////////////////////////////////////////////////////
/// @brief Probe joining ignores local branch numbering and combines equal detector-pattern masses.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, MemoryProbeJoinUsesDetectorPatternsAndPreservesPrimaryBranches) {
  const QubitCoordinates qubit{0, 0};
  const Detector a{{{1, 1}, {0}}};
  const Detector b{{{2, 2}, {0}}};
  FaultEvent primary{"WZ", {0, "I", {{1, 1, 0, 0}}}, {{0.5, {a}, {}, 10}, {0.5, {b}, {{qubit, {'X'}}}, 20}}};
  FaultEvent x{
      "WZ",
      primary.circuitLocation,
      {{0.25, {a}, {{qubit, {'Z'}}}, 40}, {0.25, {a}, {{qubit, {'Z'}}}, 41}, {0.5, {b}, {}, 42}}};
  FaultEvent z{"WZ", primary.circuitLocation, {{0.5, {b}, {{qubit, {'X'}}}, 10}, {0.5, {a}, {{qubit, {'X'}}}, 20}}};
  const auto result =
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({primary}, {x}, {z}, {{qubit, {'Y', true}}});
  ASSERT_EQ(result.size(), 1U);
  ASSERT_EQ(result[0].outcomes.size(), 2U);
  EXPECT_EQ(result[0].outcomes[0].branchId, 10U);
  EXPECT_EQ(result[0].outcomes[1].branchId, 20U);
  EXPECT_EQ(result[0].outcomes[0].probability, 0.5);
  EXPECT_EQ(result[0].outcomes[0].observables.at(qubit), (std::vector<char>{'Z', 'X'}));
  EXPECT_EQ(result[0].outcomes[1].observables.at(qubit), (std::vector<char>{'X'}));
  EXPECT_EQ(FaultOutcomeDetectorKey(result[0].outcomes[0].detectors[0]), FaultOutcomeDetectorKey(a));
  for (const bool sign : {false, true}) {
    EXPECT_NO_THROW(RotatedValidationAccessor::CombineMemoryProbeOutcomes({x}, {x}, {z}, {{qubit, {'X', sign}}}));
    EXPECT_NO_THROW(RotatedValidationAccessor::CombineMemoryProbeOutcomes({z}, {x}, {z}, {{qubit, {'Z', sign}}}));
  }
  EXPECT_NO_THROW(RotatedValidationAccessor::CombineMemoryProbeOutcomes({z}, {x}, {z}, {}));
  std::reverse(x.outcomes.begin(), x.outcomes.end());
  for (auto& outcome : x.outcomes) {
    outcome.branchId += 100;
  }
  const auto reordered =
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({primary}, {x}, {z}, {{qubit, {'Y', true}}});
  EXPECT_EQ(reordered[0].outcomes[0].observables, result[0].outcomes[0].observables);
  auto otherPrimary = primary;
  auto otherX = x;
  auto otherZ = z;
  otherPrimary.circuitLocation.cycleIndex = 1;
  otherX.circuitLocation.cycleIndex = 1;
  otherZ.circuitLocation.cycleIndex = 1;
  const auto reorderedEvents = RotatedValidationAccessor::CombineMemoryProbeOutcomes(
      {primary, otherPrimary}, {otherX, x}, {z, otherZ}, {{qubit, {'Y', true}}});
  ASSERT_EQ(reorderedEvents.size(), 2U);
  EXPECT_EQ(reorderedEvents[0].outcomes[0].observables, result[0].outcomes[0].observables);
  EXPECT_EQ(reorderedEvents[1].outcomes[1].observables, result[0].outcomes[1].observables);
}

////////////////////////////////////////////////////////////
/// @brief Probe joining rejects missing, ambiguous, misnormalized, or inconsistent conditional outcomes.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, MemoryProbeJoinRejectsIncompatibleDistributions) {
  const QubitCoordinates qubit{0, 0};
  const Detector a{{{1, 1}, {0}}};
  const Detector b{{{2, 2}, {0}}};
  const FaultEvent event{"H", {0, "I", {{1, 1}}}, {{0.5, {a}, {}, 0}, {0.5, {b}, {}, 1}}};
  auto changed = event;
  changed.outcomes[0].detectors[0].family = DetectorFamily::X_CHECK;
  EXPECT_THROW(
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {changed}, {event}, {}), std::runtime_error);
  changed = event;
  changed.circuitLocation.cycleIndex++;
  EXPECT_THROW(
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {changed}, {event}, {}), std::runtime_error);
  EXPECT_THROW(RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {}, {event}, {}), std::runtime_error);
  changed = event;
  changed.outcomes[0].probability = 0.4;
  changed.outcomes[1].probability = 0.6;
  EXPECT_THROW(
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {changed}, {event}, {}), std::runtime_error);
  changed = event;
  changed.outcomes[0].probability = 0.25;
  changed.outcomes.push_back({0.25, {a}, {{qubit, {'Z'}}}, 2});
  EXPECT_THROW(
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {changed}, {event}, {}), std::runtime_error);
  changed = event;
  changed.outcomes[0].observables[qubit] = {'X'};
  EXPECT_THROW(
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {event}, {changed}, {}), std::runtime_error);
  for (const double probability :
       {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    changed = event;
    changed.outcomes[0].probability = probability;
    EXPECT_THROW(
        RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {changed}, {event}, {}), std::runtime_error);
  }
  changed = event;
  changed.outcomes.pop_back();
  EXPECT_THROW(
      RotatedValidationAccessor::CombineMemoryProbeOutcomes({event}, {changed}, {event}, {}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Literal WZ logical parity agrees with the assembled X/Z model for every distance-three memory outcome.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, LiteralWZProbeLabelsAgreeAcrossMemoryAxes) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestResourcesPath() / "LiteralWZProbeTest");
  for (const char axis : {'X', 'Y', 'Z'}) {
    const std::string circuitId = "Memory(+" + std::string(1, axis) + ")";
    const auto initialization = BuildRotatedProjectionDecoderInitialization(axis);
    const auto observable = BuildRotatedMemoryObservable("+" + std::string(1, axis));
    Encoding encoding("RotatedSurfaceCode(3)");
    RotatedValidationAccessor accessor("3");
    Noise noise("Depolarizing[CircuitLevel]", {1e-3, 1e-3, 1});
    noise.localization().UpdateNoiseParameter(1e-3, 1);
    InitializeRotatedExperiment(
        encoding,
        accessor,
        noise,
        {{circuitId, {{{"I", {{0, 0}}}}}}},
        {{initialization, {{observable, circuitId}}}},
        "StabilizerState");
    const auto literal = accessor.GetFaultOutcomesForInit(noise, circuitId, initialization);
    const auto combined = accessor.GetFaultOutcomes(noise, circuitId);
    ASSERT_EQ(literal.size(), combined.size());
    std::size_t checked = 0;
    for (std::size_t i = 0; i < literal.size(); ++i) {
      if (literal[i].faultOperationType != "WZ") {
        continue;
      }
      ASSERT_EQ(literal[i].outcomes.size(), combined[i].outcomes.size());
      for (std::size_t j = 0; j < literal[i].outcomes.size(); ++j) {
        const auto& raw = literal[i].outcomes[j];
        const auto& joined = combined[i].outcomes[j];
        EXPECT_EQ(raw.branchId, joined.branchId);
        EXPECT_EQ(raw.probability, joined.probability);
        EXPECT_EQ(
            RotatedLogicalFlipsAnticommuteWithAxis(raw.observables, {0, 0}, axis),
            RotatedLogicalFlipsAnticommuteWithAxis(joined.observables, {0, 0}, axis));
        ++checked;
      }
    }
    EXPECT_GT(checked, 0U);
  }
}

////////////////////////////////////////////////////////////
/// @brief MWPM corrects every positive singleton branch of the eight reference channels and a full-support
/// Clifford/reset mixture.
///
/// The 29-label mixture assigns positive probability to every registered nonidentity
/// one-qubit stabilizer operation. All six memory preparations are checked.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, LiteralStochasticPriorsCorrectEverySingleFaultAtDistanceThree) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestResourcesPath() / "LiteralStochasticDecoderTest");
  const auto memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_AVG);
  std::unordered_map<std::string, CircuitLayout> circuits;
  CircuitConfigurationMap contexts;
  for (const auto& circuitId : memoryComponents) {
    const auto eigenstate = MemoryEigenstateFromCircuitId(circuitId);
    circuits[circuitId] = {{{"I", {{0, 0}}}}};
    contexts[BuildRotatedMemoryInitialization(eigenstate)].push_back(
        {BuildRotatedMemoryObservable(eigenstate), circuitId});
  }
  for (const std::size_t n : {1, 2, 3, 4, 29}) {
    for (std::size_t index = 0; index < ((n == 29) ? 1U : 2U); ++index) {
      const std::string channel =
          "StochasticStabilizer(" + std::to_string(n) + "|" + std::to_string(index) + ")[CircuitLevel]";
      SCOPED_TRACE(channel);
      Encoding encoding("RotatedSurfaceCode(3)");
      RotatedValidationAccessor accessor("3");
      Noise noise(channel, {1e-3, 1e-3, 1});
      noise.localization().UpdateNoiseParameter(1e-3, 1);
      InitializeRotatedExperiment(encoding, accessor, noise, circuits, contexts, "StabilizerState");
      Decoding decoding({"MWPM"});
      decoding.Initialize(encoding, noise, "Memory(AVG)");
      std::map<std::string, std::set<std::string>> activeLabels;
      const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
      const auto& multipliers = noise.localization().GetEncodedLocalizedMultipliers();
      for (std::size_t site = 0; site < schedule.size(); ++site) {
        const auto& [location, channelIndex] = schedule[site];
        const auto& physicalChannel = noise.GetChannel(channelIndex);
        const double metric = (noise.RelativePhysicalMetricValues() ? multipliers[site] * 1e-3 : multipliers[site]);
        const double infidelity = physicalChannel().ResolveChannelInfidelity(metric, 1, noise.GetPhysicalMetric());
        for (const auto& [label, probability] :
             physicalChannel().GetSamplingDistribution(infidelity, 1, noise.GetDecompositionApproximationTolerance())) {
          if (label != "I" && probability > 0.0) {
            activeLabels[RotatedLocationKey(location)].insert(label);
          }
        }
      }
      if (n == 29) {
        ASSERT_EQ(activeLabels.size(), schedule.size());
        for (const auto& [location, labels] : activeLabels) {
          EXPECT_EQ(labels.size(), GetStabilizerChannelCircuitLayouts(1).size() - 1U) << location;
        }
      }
      for (const auto& circuitId : memoryComponents) {
        const auto eigenstate = MemoryEigenstateFromCircuitId(circuitId);
        const char axis = eigenstate[1];
        const auto events =
            accessor.GetFaultOutcomesForInit(noise, "Memory", BuildRotatedMemoryInitialization(eigenstate));
        std::map<std::string, std::size_t> failures;
        std::map<std::set<std::string>, std::unordered_map<std::string, bool>> predictionsBySyndrome;
        std::size_t checked = 0;
        std::string firstFailure;
        for (const auto& event : events) {
          if (!activeLabels[RotatedLocationKey(event.circuitLocation)].contains(event.faultOperationType)) {
            continue;
          }
          for (const auto& outcome : event.outcomes) {
            if (outcome.probability <= 0.0) {
              continue;
            }
            std::set<std::string> pattern;
            for (const auto& detector : outcome.detectors) {
              pattern.insert(FaultOutcomeDetectorKey(detector));
            }
            auto [prediction, inserted] = predictionsBySyndrome.try_emplace(pattern);
            if (inserted) {
              const auto decoded = decoding.DecodeWithContext(accessor, noise, circuitId, outcome.detectors);
              for (const auto& [decoder, correction] : decoded) {
                prediction->second[decoder] = RotatedLogicalFlipsAnticommuteWithAxis(correction, {0, 0}, axis);
              }
              ASSERT_EQ(prediction->second.size(), 1U);
              ASSERT_TRUE(prediction->second.contains("MWPM"));
            }
            const bool actual = RotatedLogicalFlipsAnticommuteWithAxis(outcome.observables, {0, 0}, axis);
            for (const auto& [decoder, predicted] : prediction->second) {
              if (actual == predicted) {
                continue;
              }
              ++failures[decoder];
              if (firstFailure.empty()) {
                firstFailure = decoder + ": " + event.faultOperationType + " at " +
                    RotatedLocationKey(event.circuitLocation) + " branch=" + std::to_string(outcome.branchId);
              }
            }
            ++checked;
          }
        }
        ASSERT_GT(checked, 0U);
        EXPECT_EQ(failures["MWPM"], 0U) << "axis=" << axis << " checked=" << checked << " " << firstFailure;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief MWPM corrects every positive single-fault branch of two-qubit gate channels at distance three.
///
/// Covers direct Pauli constructions with fixed and strength-dependent fault mixes, stochastic stabilizer
/// mixtures whose labels are drawn at random in each run, and stable-region decompositions whose two-qubit
/// support contains compound Clifford operations. All six memory preparations are checked.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, TwoQubitGateChannelsCorrectEverySingleFaultAtDistanceThree) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestResourcesPath() / "TwoQubitGateSingleFaultTest");
  const auto memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_AVG);
  std::unordered_map<std::string, CircuitLayout> circuits;
  CircuitConfigurationMap contexts;
  for (const auto& circuitId : memoryComponents) {
    const auto eigenstate = MemoryEigenstateFromCircuitId(circuitId);
    circuits[circuitId] = {{{"I", {{0, 0}}}}};
    contexts[BuildRotatedMemoryInitialization(eigenstate)].push_back(
        {BuildRotatedMemoryObservable(eigenstate), circuitId});
  }
  std::size_t nonPauliTwoQubitBranches = 0;
  for (const std::string channelName :
       {"Depolarizing",
        "Depolarizing(X:1|Y:1|Z:20)",
        "StochasticStabilizer(3|7)",
        "StochasticStabilizer(4|0)",
        "PauliTwirling(AmplitudeDamping)",
        "Unitary(Z)",
        "AmplitudeDamping"}) {
    SCOPED_TRACE(channelName);
    Encoding encoding("RotatedSurfaceCode(3)");
    RotatedValidationAccessor accessor("3");
    Noise noise(channelName + "[GateLevel(1)]", {1e-3, 1e-3, 1});
    noise.localization().UpdateNoiseParameter(1e-3, 1);
    InitializeRotatedExperiment(encoding, accessor, noise, circuits, contexts, "StabilizerState");
    Decoding decoding({"MWPM"});
    ASSERT_NO_THROW(decoding.Initialize(encoding, noise, "Memory(AVG)"));
    std::map<std::string, std::set<std::string>> activeLabels;
    std::map<std::string, int> arityByLocation;
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    const auto& multipliers = noise.localization().GetEncodedLocalizedMultipliers();
    for (std::size_t site = 0; site < schedule.size(); ++site) {
      const auto& [location, channelIndex] = schedule[site];
      const int arity = FaultOutcomeChannelArity(noise, location);
      arityByLocation[RotatedLocationKey(location)] = arity;
      const auto& physicalChannel = noise.GetChannel(channelIndex);
      const double metric = (noise.RelativePhysicalMetricValues() ? multipliers[site] * 1e-3 : multipliers[site]);
      const double infidelity = physicalChannel().ResolveChannelInfidelity(metric, arity, noise.GetPhysicalMetric());
      const auto& distribution =
          physicalChannel().GetSamplingDistribution(infidelity, arity, noise.GetDecompositionApproximationTolerance());
      for (const auto& [label, probability] : distribution) {
        if (label != "I" && probability > 0.0) {
          activeLabels[RotatedLocationKey(location)].insert(label);
        }
      }
    }
    for (const auto& circuitId : memoryComponents) {
      const auto eigenstate = MemoryEigenstateFromCircuitId(circuitId);
      const char axis = eigenstate[1];
      const auto events =
          accessor.GetFaultOutcomesForInit(noise, "Memory", BuildRotatedMemoryInitialization(eigenstate));
      std::map<std::set<std::string>, bool> predictionsBySyndrome;
      std::map<int, std::size_t> checked;
      std::size_t failures = 0;
      std::string firstFailure;
      for (const auto& event : events) {
        const std::string locationKey = RotatedLocationKey(event.circuitLocation);
        if (!activeLabels[locationKey].contains(event.faultOperationType)) {
          continue;
        }
        const int arity = arityByLocation.at(locationKey);
        const bool isPauli = (event.faultOperationType.find_first_not_of("IXYZ|") == std::string::npos);
        for (const auto& outcome : event.outcomes) {
          if (outcome.probability <= 0.0) {
            continue;
          }
          std::set<std::string> pattern;
          for (const auto& detector : outcome.detectors) {
            pattern.insert(FaultOutcomeDetectorKey(detector));
          }
          auto [prediction, inserted] = predictionsBySyndrome.try_emplace(pattern);
          if (inserted) {
            const auto decoded = decoding.DecodeWithContext(accessor, noise, circuitId, outcome.detectors);
            ASSERT_TRUE(decoded.contains("MWPM"));
            prediction->second = RotatedLogicalFlipsAnticommuteWithAxis(decoded.at("MWPM"), {0, 0}, axis);
          }
          const bool actual = RotatedLogicalFlipsAnticommuteWithAxis(outcome.observables, {0, 0}, axis);
          ++checked[arity];
          if (arity == 2 && !isPauli) {
            ++nonPauliTwoQubitBranches;
          }
          if (actual != prediction->second) {
            ++failures;
            if (firstFailure.empty()) {
              firstFailure =
                  event.faultOperationType + " at " + locationKey + " branch=" + std::to_string(outcome.branchId);
            }
          }
        }
      }
      ASSERT_GT(checked[2], 0U) << "axis=" << axis;
      EXPECT_EQ(failures, 0U) << "axis=" << axis << " one-qubit=" << checked[1] << " two-qubit=" << checked[2] << " "
                              << firstFailure;
    }
  }
  EXPECT_GT(nonPauliTwoQubitBranches, 0U);
}

////////////////////////////////////////////////////////////
/// @brief Checks seeded Clifford/reset faults through the code's correction order using conditioned branches.
///
/// @param distance Code distance.
////////////////////////////////////////////////////////////
static void ValidateCircuitLevelMwpmCorrectsSampledStabilizerFaultsThroughT(const std::size_t distance) {
  constexpr double noiseParameter = 1e-3;
  constexpr std::size_t samplesPerAxisAndFaultCount = 3334;
  constexpr std::size_t forcedMeasurementDecisions = 128;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const std::vector<std::string> memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_AVG);
  ASSERT_EQ(memoryComponents.size(), 6U);

  std::vector<std::string> faultLabels;
  for (const auto& [label, layout] : GetStabilizerChannelCircuitLayouts(1)) {
    (void)(layout);
    if (label != "I") {
      faultLabels.push_back(label);
    }
  }
  std::sort(faultLabels.begin(), faultLabels.end());
  ASSERT_FALSE(faultLabels.empty());

  SCOPED_TRACE(::testing::Message() << "distance=" << distance);
  const std::size_t correctableFaultCount = (distance - 1U) / 2U;
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  CircuitConfigurationMap initializationObservableConfigs;
  for (const std::string& circuitId : memoryComponents) {
    const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
    const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
    const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
    circuitLayouts[circuitId] = {{{"I", {{0, 0}}}}};
    initializationObservableConfigs[initialization].push_back({observable, circuitId});
  }

  Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
  RotatedValidationAccessor rotatedAccessor(std::to_string(distance));
  Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange);
  noise.localization().UpdateNoiseParameter(noiseParameter, 1);
  InitializeRotatedExperiment(
      encoding, rotatedAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

  const std::size_t siteCount = noise.localization().GetEncodedLocalizedSchedule().size();
  ASSERT_GE(siteCount, correctableFaultCount);
  std::unordered_set<std::string> sampledLabels;
  std::size_t failedSamples = 0;
  std::string firstFailure;

  for (const char axis : {'X', 'Y', 'Z'}) {
    Decoding decoding({"MWPM"});
    const std::string circuitId = "Memory(+" + std::string(1, axis) + ")";
    const PauliEigenstate initialization = BuildRotatedMemoryInitialization("+" + std::string(1, axis));
    const PauliOperator observable = BuildRotatedMemoryObservable("+" + std::string(1, axis));
    for (std::size_t sampledFaultCount = 1; sampledFaultCount <= correctableFaultCount; ++sampledFaultCount) {
      std::mt19937_64 rng(
          0x51ab1eU ^ (static_cast<std::uint32_t>(distance) << 16U) ^ (static_cast<std::uint32_t>(axis) << 8U) ^
          static_cast<std::uint32_t>(sampledFaultCount));

      for (std::size_t sample = 0; sample < samplesPerAxisAndFaultCount; ++sample) {
        SampledFaultConfiguration faultConfiguration;
        std::unordered_set<std::size_t> selectedSites;
        for (std::size_t faultIndex = 0; faultIndex < sampledFaultCount; ++faultIndex) {
          std::size_t siteIndex = DrawIndex(rng, siteCount);
          while (!selectedSites.insert(siteIndex).second) {
            siteIndex = DrawIndex(rng, siteCount);
          }
          const std::size_t labelIndex = ((sample * sampledFaultCount) + faultIndex) % faultLabels.size();
          const std::string& faultLabel = faultLabels[labelIndex];
          sampledLabels.insert(faultLabel);
          AppendFaultConfiguration(
              faultConfiguration, BuildFaultConfigurationFromScheduleSite(noise, siteIndex, faultLabel));
        }

        std::vector<bool> forcedOutcomes(forcedMeasurementDecisions, false);
        for (std::size_t outcomeIndex = 0; outcomeIndex < forcedOutcomes.size(); ++outcomeIndex) {
          forcedOutcomes[outcomeIndex] = (DrawIndex(rng, 2) == 1);
        }
        const TrialData trial = rotatedAccessor.RunConfiguredTrial(
            decoding, initialization, observable, faultConfiguration, "StabilizerState", forcedOutcomes);
        if (trial.trialExpectation != 1.0) {
          ++failedSamples;
          if (firstFailure.empty()) {
            std::ostringstream failure;
            failure << circuitId << " sample=" << sample << " faults=" << sampledFaultCount
                    << DescribeSampledFaults(noise, trial);
            firstFailure = failure.str();
          }
        }
      }
    }
  }

  EXPECT_EQ(sampledLabels.size(), faultLabels.size());
  EXPECT_EQ(failedSamples, 0U) << "MWPM failed " << failedSamples << " of "
                               << (3U * samplesPerAxisAndFaultCount * correctableFaultCount)
                               << " sampled stabilizer-fault configurations through t=" << correctableFaultCount << "; "
                               << firstFailure;
}

////////////////////////////////////////////////////////////
/// @brief Disabled extended validation of sampled Clifford/reset faults through t at distance five.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, DISABLED_CircuitLevelMwpmCorrectsSampledStabilizerFaultsAtDistanceFive) {
  ValidateCircuitLevelMwpmCorrectsSampledStabilizerFaultsThroughT(5);
}

////////////////////////////////////////////////////////////
/// @brief Disabled extended validation of sampled Clifford/reset faults through t at distance seven.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, DISABLED_CircuitLevelMwpmCorrectsSampledStabilizerFaultsAtDistanceSeven) {
  ValidateCircuitLevelMwpmCorrectsSampledStabilizerFaultsThroughT(7);
}

////////////////////////////////////////////////////////////
/// @brief Checks near-randomized readout in the all-sites singleton-XOR approximation.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelMwpmSingletonXorKMaxSamplesAreNonIdeal) {
  constexpr double noiseParameter = 1e-3;
  constexpr int samplesPerComponent = 20;
  constexpr double randomizedTolerance = 0.351;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const std::vector<std::string> memoryComponents = Memory::GetComponentCircuitConfigurations(MEMORY_WRST);
  ASSERT_EQ(memoryComponents.size(), 36U);

  for (const std::size_t distance : {std::size_t{3}, std::size_t{5}, std::size_t{7}}) {
    std::unordered_map<std::string, CircuitLayout> circuitLayouts;
    CircuitConfigurationMap initializationObservableConfigs;
    for (const std::string& circuitId : memoryComponents) {
      const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
      const PauliEigenstate initialization = BuildRotatedMemoryInitialization(eigenstate);
      const PauliOperator observable = BuildRotatedMemoryObservable(eigenstate);
      circuitLayouts[circuitId] = {{{"I", {{0, 0}}}}};
      initializationObservableConfigs[initialization].push_back({observable, circuitId});
    }

    Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")");
    RotatedValidationAccessor rotatedAccessor(std::to_string(distance));
    Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange);
    InitializeRotatedExperiment(
        encoding, rotatedAccessor, noise, circuitLayouts, initializationObservableConfigs, "StabilizerState");

    const std::size_t kMax = noise.localization().GetFaultLocationCount();
    ASSERT_EQ(kMax, ExpectedCircuitLevelMemoryFaultLocations(distance))
        << "d=" << distance << " has an unexpected k_max";
    noise.localization().UpdateNoiseParameter(noiseParameter, kMax);

    std::size_t checkedMemoryComponents = 0;
    for (const char decoderAxis : {'X', 'Y', 'Z'}) {
      const std::vector<FaultEvent>& faultOutcomes = rotatedAccessor.GetFaultOutcomesForInit(
          noise, "Memory(WRST)", BuildRotatedProjectionDecoderInitialization(decoderAxis));
      Decoding decoding({"MWPM"});
      decoding.Initialize(faultOutcomes, noise);

      for (std::size_t componentIndex = 0; componentIndex < memoryComponents.size(); ++componentIndex) {
        const std::string& circuitId = memoryComponents[componentIndex];
        const std::string eigenstate = MemoryEigenstateFromCircuitId(circuitId);
        const char projectionAxis = RotatedMemoryProjectionAxis(eigenstate);
        if (projectionAxis != decoderAxis) {
          continue;
        }
        ++checkedMemoryComponents;
        const double idealExpectation = IdealRotatedMemoryProjectorExpectation(eigenstate);
        std::mt19937_64 rng(
            0x5eed0000U ^ (static_cast<std::uint32_t>(distance) << 16U) ^
            (static_cast<std::uint32_t>(decoderAxis) << 8U) ^ static_cast<std::uint32_t>(componentIndex));
        const double meanExpectation = SampleRotatedKMaxMeanExpectationFromFaultEvents(
            decoding, noise, faultOutcomes, decoderAxis, samplesPerComponent, rng);

        if (idealExpectation == 1.0) {
          EXPECT_LT(meanExpectation, 0.90)
              << circuitId << " at d=" << distance
              << " remained too close to the ideal projector expectation at k_max=" << kMax;
        } else if (idealExpectation == 0.0) {
          EXPECT_GT(meanExpectation, 0.10)
              << circuitId << " at d=" << distance
              << " remained too close to the ideal projector expectation at k_max=" << kMax;
        }
        EXPECT_NEAR(meanExpectation, 0.50, randomizedTolerance)
            << circuitId << " at d=" << distance << " should be randomized at k_max=" << kMax;
      }
    }
    EXPECT_EQ(checkedMemoryComponents, memoryComponents.size())
        << "d=" << distance << " did not check every Memory(WRST) component at k_max";
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies logical hadamard maps z preparation to x observable.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, LogicalHadamardMapsZPreparationToXObservable) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
  InitializeRotatedEncoding(
      encoding,
      noise,
      {{{"H", {{0}}}}},
      PauliEigenstate{{{0}, {'Z', true}}},
      PauliOperator{false, {{{0}, 'X'}}},
      "HMapsZToX");

  Decoding decoding({"MWPM"});
  const auto results = encoding().Run(noise, decoding);
  ASSERT_TRUE(results.acceptedTrials.contains("MWPM"));
  ASSERT_TRUE(results.acceptedTrials.at("MWPM").contains("HMapsZToX"));
  EXPECT_DOUBLE_EQ(results.acceptedTrials.at("MWPM").at("HMapsZToX").at(0).trialExpectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Physical phase surgery maps logical X preparation to the positive Y eigenstate.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, PhaseSurgeryImplementsLogicalYObservable) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
  InitializeRotatedEncoding(
      encoding,
      noise,
      {{{"S", {{0}}}}},
      PauliEigenstate{{{0}, {'X', true}}},
      PauliOperator{false, {{{0}, 'Y'}}},
      "SMapsXToY");

  Decoding decoding({"MWPM"});
  const auto results = encoding().Run(noise, decoding);
  ASSERT_TRUE(results.acceptedTrials.contains("MWPM"));
  ASSERT_TRUE(results.acceptedTrials.at("MWPM").contains("SMapsXToY"));
  EXPECT_DOUBLE_EQ(results.acceptedTrials.at("MWPM").at("SMapsXToY").at(0).trialExpectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies CNOT creates Bell stabilizer expectation.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CnotCreatesBellStabilizerExpectation) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CodeCapacity]", ROTATED_TEST_NOISE_RANGE);
  CircuitLayout body = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
  PauliEigenstate initialization = {{{0}, {'Z', true}}, {{1}, {'Z', true}}};
  PauliOperator xxObservable = {false, {{{0}, 'X'}, {{1}, 'X'}}};
  InitializeRotatedEncoding(encoding, noise, body, initialization, xxObservable, "BellXX");

  Decoding decoding({"MWPM"});
  const auto results = encoding().Run(noise, decoding);
  ASSERT_TRUE(results.acceptedTrials.contains("MWPM"));
  ASSERT_TRUE(results.acceptedTrials.at("MWPM").contains("BellXX"));
  EXPECT_DOUBLE_EQ(results.acceptedTrials.at("MWPM").at("BellXX").at(0).trialExpectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Memory(WRST) at circuit level generates fault outcomes for +X.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, CircuitLevelMemoryWrstGeneratesFaultOutcomesForPlusX) {
  const std::tuple<double, double, std::size_t> noiseRange{1e-5, 1e-2, 3};
  Memory memory(
      "Memory(WRST)",
      "Depolarizing",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "RotatedSurfaceCode(3)",
      {"MWPM"},
      "StabilizerState",
      true);
  const auto& noise = memory.noise;
  ASSERT_FALSE(noise.localization().GetEncodedLocalizedSchedule().empty());
  const PauliEigenstate plusX{{{0, 0}, {'X', true}}};
  const auto& rotatedEncoding = dynamic_cast<const ErrorCorrectionCodeBase&>(memory.encoding());
  EXPECT_NO_THROW({
    const std::vector<FaultEvent>& faultEvents = rotatedEncoding.GetFaultOutcomesForInit(noise, "Memory(WRST)", plusX);
    EXPECT_FALSE(faultEvents.empty());
  });
}

////////////////////////////////////////////////////////////
/// @brief Verifies memory plus z minus y uses input initialization cache context.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, MemoryPlusZMinusYUsesInputInitializationCacheContext) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimRotatedMemoryContextTest");
  constexpr const char* circuitId = "Memory(+Z|-Y)";
  const std::tuple<double, double, std::size_t> noiseRange{1e-5, 1e-5, 1};

  Memory memory(
      circuitId,
      "Depolarizing[CircuitLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "RotatedSurfaceCode(3)",
      {"MWPM"},
      "StabilizerState",
      true);
  (void)memory;

  const bool foundInputContextFaultOutcomes = RotatedPathContainingExists(
      RESOURCES_PATH,
      {"Memory",
       "SingleQubitStabilizerFaults",
       "InitIdeal",
       "Z",
       "ObservableIdeal",
       "PauliFrame",
       "FaultOutcomes.bin"});
  EXPECT_TRUE(foundInputContextFaultOutcomes)
      << "Memory(+Z|-Y) should store ideal decoder fault outcomes under the "
      << "input initialization and PauliFrame observable context while sharing Memory.";
  const bool foundFullCircuitFaultOutcomes = RotatedPathContainingExists(
      RESOURCES_PATH, {SanitizeFilenameToken(circuitId), "SingleQubitStabilizerFaults", "FaultOutcomes.bin"});
  EXPECT_FALSE(foundFullCircuitFaultOutcomes) << "Memory fault outcomes should not be stored under the full "
                                              << "parameterized circuit identity.";
}

////////////////////////////////////////////////////////////
/// @brief MWPM decoder files for ideal-SPAM Memory(+Z|-Y) are stored under the shared Memory identity with its
///        initialization and observable context, not under the full circuit identifier (ID).
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, IdealSpamMemoryCacheIdentityIsNotFullCircuitId) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimRotatedMemoryCacheIdentityTest");
  constexpr const char* circuitId = "Memory(+Z|-Y)";
  const std::tuple<double, double, std::size_t> noiseRange{1e-5, 1e-5, 1};

  Memory memory(
      circuitId,
      "Depolarizing[CircuitLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "RotatedSurfaceCode(3)",
      {"MWPM"},
      "StabilizerState",
      true);
  (void)memory;

  const bool foundFullCircuitDecoderPath =
      RotatedPathContainingExists(RESOURCES_PATH, {SanitizeFilenameToken(circuitId), "MWPM", "Topology.bin"});
  EXPECT_FALSE(foundFullCircuitDecoderPath) << "Memory decoding artifacts should not be stored under the full "
                                            << "parameterized circuit identity.";
  const bool foundSharedMemoryDecoderPath = RotatedPathContainingExists(
      RESOURCES_PATH, {"Memory", "MWPM", "InitIdeal", "Z", "ObservableIdeal", "PauliFrame", "Topology.bin"});
  EXPECT_TRUE(foundSharedMemoryDecoderPath)
      << "Ideal-SPAM memory decoding artifacts should be shared under the plain Memory "
      << "cache identity with explicit init/observable context.";
}

////////////////////////////////////////////////////////////
/// @brief Verifies worst case aggregation uses reference physical metric point.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, WorstCaseAggregationUsesReferencePhysicalMetricPoint) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults;
  constexpr const char* lateSpikeComponent = "Memory(+X)";
  for (const std::string& componentConfig : Memory::GetComponentCircuitConfigurations(MEMORY_WRST)) {
    const double lateY = ((componentConfig == lateSpikeComponent) ? 0.90 : 0.01);
    componentResults[componentConfig] = {{1e-4, 1e-3}, {0.01, lateY}};
  }

  const auto aggregated = Memory::AggregateData(MEMORY_WRST, componentResults, {-1, -1, -1}, 95.0);
  ASSERT_GE(aggregated.size(), 2U);
  ASSERT_EQ(aggregated[1].size(), 2U);
  EXPECT_GT(aggregated[1][1], 0.35) << "WRST should select the high-physical-metric reference point when that point "
                                    << "contains the first large component spread.";
}

////////////////////////////////////////////////////////////
/// @brief Verifies average memory fault outcomes deduplicate training contexts.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, AverageMemoryFaultOutcomesDeduplicateTrainingContexts) {
  const ScopedRotatedResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimRotatedMemoryDuplicateContextTest");
  const std::tuple<double, double, std::size_t> noiseRange{1e-5, 1e-5, 1};

  Memory memory(
      "Memory(AVG)",
      "Depolarizing[CircuitLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "RotatedSurfaceCode(3)",
      {"MWPM"},
      "StabilizerState",
      true);

  const std::vector<FaultEvent> faultEvents = memory.encoding().GetFaultOutcomes(memory.noise, "Memory(AVG)");
  const auto& errorCorrectionCode = dynamic_cast<const ErrorCorrectionCodeBase&>(memory.encoding());
  const std::vector<FaultEvent> xBasisFaultEvents = errorCorrectionCode.GetFaultOutcomesForInit(
      memory.noise, "Memory", BuildRotatedProjectionDecoderInitialization('X'));
  bool foundJointLogicalPauli = false;
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      for (const auto& [logicalQubit, corrections] : outcome.observables) {
        (void)logicalQubit;
        foundJointLogicalPauli =
            (foundJointLogicalPauli ||
             (std::find(corrections.begin(), corrections.end(), 'X') != corrections.end() &&
              std::find(corrections.begin(), corrections.end(), 'Z') != corrections.end()));
      }
    }
  }
  EXPECT_EQ(faultEvents.size(), xBasisFaultEvents.size())
      << "Each physical fault must contribute one joint decoder column, not one column per "
      << "logical measurement basis.";
  EXPECT_TRUE(foundJointLogicalPauli)
      << "Independent ideal X/Z probes should retain both components of a logical Pauli fault.";
}

////////////////////////////////////////////////////////////
/// @brief Verifies MWPM initializes from detector and observable fault outcomes.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, MwpmInitializesFromDetectorAndObservableFaultOutcomes) {
  const ScopedRotatedResourcesRoot resourcesRoot(
      GetTestScratchPath() / "FaultSimRotatedAmplitudeDampingFaultOutcomeTest");
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("AmplitudeDamping[Phenomenological]", ROTATED_TEST_NOISE_RANGE);
  InitializeRotatedEncoding(
      encoding,
      noise,
      BuildRotatedMemoryBody(),
      PauliEigenstate{{{0}, {'Z', true}}},
      PauliOperator{false, {}},
      "MemoryDetector");

  ASSERT_GT(noise.localization().GetEncodedLocalizedSchedule().size(), 0U);
  const std::vector<FaultEvent>& faultEvents = encoding().GetFaultOutcomes(noise, "MemoryDetector");
  ASSERT_FALSE(faultEvents.empty());

  std::size_t detectorColumns = 0;
  std::size_t observableColumns = 0;
  bool foundBranchedReset = false;
  for (const FaultEvent& faultEvent : faultEvents) {
    if (!faultEvent.synthetic) {
      double totalConditionalProbability = 0.0;
      std::set<std::uint64_t> branchIds;
      for (const FaultOutcome& outcome : faultEvent.outcomes) {
        totalConditionalProbability += outcome.probability;
        EXPECT_TRUE(branchIds.insert(outcome.branchId).second);
      }
      EXPECT_NEAR(totalConditionalProbability, 1.0, ROUNDING_TOLERANCE);
      if (faultEvent.faultOperationType == "RX" || faultEvent.faultOperationType == "RY" ||
          faultEvent.faultOperationType == "RZ" || faultEvent.faultOperationType == "R_X" ||
          faultEvent.faultOperationType == "R_Y" || faultEvent.faultOperationType == "R_Z") {
        foundBranchedReset = (foundBranchedReset || faultEvent.outcomes.size() > 1);
      }
    }
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      if (!outcome.detectors.empty()) {
        ++detectorColumns;
        for (const Detector& detector : outcome.detectors) {
          EXPECT_TRUE(detector.family == DetectorFamily::X_CHECK || detector.family == DetectorFamily::Z_CHECK);
        }
      }
      if (!outcome.observables.empty()) {
        ++observableColumns;
      }
    }
  }
  EXPECT_GT(detectorColumns, 0U);
  EXPECT_GT(observableColumns, 0U);
  EXPECT_TRUE(foundBranchedReset);

  Decoding decoding({"MWPM"});
  EXPECT_NO_THROW({ decoding.Initialize(faultEvents, noise); });
}

////////////////////////////////////////////////////////////
/// @brief MWPM runs record only MWPM results; no Native series is added.
////////////////////////////////////////////////////////////
TEST_F(RotatedSurfaceCodeTest, DecodeObservablesIncludesMwpmResults) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[Phenomenological]", ROTATED_TEST_NOISE_RANGE);
  constexpr const char* circuitId = "MemoryMwpmRun";
  InitializeRotatedEncoding(
      encoding,
      noise,
      BuildRotatedMemoryBody(),
      PauliEigenstate{{{0}, {'Z', true}}},
      PauliOperator{false, {}},
      circuitId);

  Decoding decoding({"MWPM"});
  InitializeRotatedDecoding(encoding, noise, decoding, circuitId);
  const auto results = encoding().Run(noise, decoding);

  EXPECT_FALSE(results.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  EXPECT_TRUE(results.acceptedTrials.contains("MWPM"));
  EXPECT_FALSE(results.acceptedTrials.at("MWPM").empty());
}
