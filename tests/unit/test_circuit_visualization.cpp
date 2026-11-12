////////////////////////////////////////////////////////////
/// @file test_circuit_visualization.cpp
/// @brief Pure spacetime mesh, visibility and native model export contracts.
///
/// Uses small synthetic surfaces to isolate geometric correctness from physical
/// compilation. Real experiment and rendering coverage lives in integration tests.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Visualization/CircuitTrace.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <cmath>
#include <fstream>
#include <gtest/gtest.h>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Projected-area determinant below which a triangle counts as edge-on and is skipped.
////////////////////////////////////////////////////////////
constexpr double DEGENERATE_TRIANGLE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Crossing triangles change front surface across their intersection.
////////////////////////////////////////////////////////////
TEST(SpacetimeMesh, CrossingFacesRequireSplitting) {
  const std::array<double, 4> red{1, 0, 0, 1};
  const std::array<double, 4> blue{0, 0, 1, 1};
  const std::vector<CircuitSpacetimeTriangle> mesh{
      {{{{-1, -1, -1}, {1, -1, 1}, {0, 1, 0}}}, red}, {{{{-1, -1, 1}, {1, -1, -1}, {0, 1, 0}}}, blue}};
  const auto ordered = GetCircuitSpacetimeDrawOrder(mesh, {0, 0, 1});
  EXPECT_GT(ordered.size(), mesh.size());
  EXPECT_LT(ordered.size(), 10U);
  for (double x : {-.3, .3}) {
    std::array<double, 4> visible{};
    for (const auto& tri : ordered) {
      const auto& a = tri.vertices[0];
      const auto& b = tri.vertices[1];
      const auto& c = tri.vertices[2];
      const double det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
      if (std::abs(det) < DEGENERATE_TRIANGLE_TOLERANCE) {
        continue;
      }
      const double u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (-c[1])) / det;
      const double v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (-c[1])) / det;
      if (u >= 0 && v >= 0 && u + v <= 1) {
        visible = tri.color;
      }
    }
    EXPECT_EQ(visible, (x > 0) ? red : blue);
  }
}

////////////////////////////////////////////////////////////
/// @brief Coplanar ordering is stable; degenerate geometry creates no spurious faces.
////////////////////////////////////////////////////////////
TEST(SpacetimeMesh, CoplanarAndDegenerateFaces) {
  const CircuitSpacetimeTriangle a{{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, {1, 0, 0, 1}};
  auto b = a;
  b.color = {0, 0, 1, .28};
  const CircuitSpacetimeTriangle empty{{{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}}, {0, 0, 0, 1}};
  const auto result = GetCircuitSpacetimeDrawOrder({a, b, empty}, {0, 0, 1});
  // Degenerate input is permitted, but must not contribute visible triangles.
  std::size_t nondegenerate = 0;
  for (const auto& tri : result) {
    if (tri.vertices[0] != tri.vertices[1]) {
      ++nondegenerate;
    }
  }
  EXPECT_EQ(nondegenerate, 2U);
  ASSERT_GE(result.size(), 2U);
  EXPECT_EQ(result[0].color, a.color);
  EXPECT_EQ(result[1].color, b.color);
  EXPECT_TRUE(GetCircuitSpacetimeDrawOrder({empty}, {0, 0, 1}).empty());
  EXPECT_THROW(GetCircuitSpacetimeDrawOrder({a}, {0, 0, 0}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Spatial windows and ideal temporal faces share exact distance normalization.
////////////////////////////////////////////////////////////
TEST(SpacetimeMesh, WindowsAndIdealCaps) {
  CircuitDiagramDescription d;
  d.spacetimeCodeDistance = 3;
  d.spacetimeReferenceRoundCycles = 8;
  d.spacetimeDefects = {
      {'X', {{0, 0, 0}, {3, 0, 0}, {3, 0, 24}, {0, 0, 24}}, false, {}},
      {'Z', {{0, 0, 24}, {3, 0, 24}, {3, 3, 24}, {0, 3, 24}}, true, "Ideal +X", true}};
  const auto mesh = BuildCircuitSpacetimeMesh(d);
  std::size_t opaque = 0;
  std::size_t ideal = 0;
  for (const auto& tri : mesh) {
    opaque += (tri.color[3] == 1);
    ideal += (tri.color[3] == .28);
    for (const auto& p : tri.vertices) {
      for (double v : p) {
        EXPECT_TRUE(std::isfinite(v));
      }
    }
    if (tri.color[0] == .95) {
      // Every red face triangle belongs to the frame, never the central opening.
      double x = 0;
      double z = 0;
      for (const auto& p : tri.vertices) {
        x += p[0] / 3;
        z += p[2] / 3;
      }
      EXPECT_TRUE(x <= .15 || x >= .85 || z <= .15 || z >= .85);
    }
  }
  EXPECT_GT(opaque, 0U);
  EXPECT_GT(ideal, 0U);
  d.spacetimeReferenceRoundCycles = 0;
  EXPECT_THROW(BuildCircuitSpacetimeMesh(d), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Tall and sloped windows retain equal model-space border widths; twists stay prominent.
////////////////////////////////////////////////////////////
TEST(SpacetimeMesh, UniformInsetsAndThickTwists) {
  CircuitDiagramDescription d;
  d.spacetimeCodeDistance = 1;
  d.spacetimeReferenceRoundCycles = 1;
  for (const double shear : {0.0, .4}) {
    const std::vector<std::array<double, 3>> corners{{0, 0, 0}, {1, 0, 0}, {1 + shear, 0, 4}, {shear, 0, 4}};
    d.spacetimeDefects = {{'X', corners, false, {}}};
    std::set<std::array<double, 3>> inner;
    for (const auto& tri : BuildCircuitSpacetimeMesh(d)) {
      if (tri.color[0] == .95) {
        for (const auto& p : tri.vertices) {
          if (std::find(corners.begin(), corners.end(), p) == corners.end()) {
            inner.insert(p);
          }
        }
      }
    }
    ASSERT_EQ(inner.size(), 4U);
    for (const auto& p : inner) {
      std::vector<double> distances;
      for (std::size_t i = 0; i < 4; ++i) {
        const auto& a = corners[i];
        const auto& b = corners[(i + 1) % 4];
        distances.push_back(
            std::abs((b[0] - a[0]) * (p[2] - a[2]) - (b[2] - a[2]) * (p[0] - a[0])) /
            std::hypot(b[0] - a[0], b[2] - a[2]));
      }
      std::sort(distances.begin(), distances.end());
      EXPECT_NEAR(distances[0], .06, ROUNDING_TOLERANCE);
      EXPECT_NEAR(distances[1], .06, ROUNDING_TOLERANCE);
    }
  }
  for (const bool ideal : {false, true}) {
    d.spacetimeDefects = {{'Y', {{0, 0, 0}, {0, 0, 1}}, false, {}, ideal}};
    double radius = 0;
    for (const auto& tri : BuildCircuitSpacetimeMesh(d)) {
      EXPECT_DOUBLE_EQ(tri.color[3], 1.0);
      for (const auto& p : tri.vertices) {
        radius = std::max({radius, std::abs(p[0]), std::abs(p[1])});
      }
    }
    EXPECT_DOUBLE_EQ(radius, .016);
  }
}

////////////////////////////////////////////////////////////
/// @brief Native Universal Scene Description (USD) export contains mesh geometry, explicit normals, opacity and
///        escaped metadata.
////////////////////////////////////////////////////////////
TEST(SpacetimeMesh, SelfContainedUsd) {
  CircuitDiagramDescription d;
  d.encodingIdentifier = "RotatedSurfaceCode(3) \"test\"";
  d.circuitConfig = "Memory(+Y)";
  d.noiseIdentifier = "Depolarizing[CodeCapacity]";
  d.noisePlacementIdentifier = "After";
  d.cachedPreparation = true;
  d.idealReadout = true;
  d.spacetimeCodeDistance = 3;
  d.spacetimeReferenceRoundCycles = 8;
  d.spacetimeDefects = {
      {'X', {{0, 0, 0}, {3, 0, 0}, {3, 3, 0}, {0, 3, 0}}, true, "Ideal Z", true},
      {'Y', {{0, 0, 0}, {3, 0, 0}}, false, "Ideal twist", true}};
  RenderScratch scratch;
  const auto path = scratch.directory / "model.usda";
  WriteCircuitSpacetimeUsd(d, BuildCircuitSpacetimeMesh(d), path);
  std::ifstream stream(path);
  const std::string bytes((std::istreambuf_iterator<char>(stream)), {});
  EXPECT_TRUE(bytes.starts_with("#usda 1.0"));
  EXPECT_NE(bytes.find("UsdPreviewSurface"), std::string::npos);
  EXPECT_NE(bytes.find("custom string circuit = \"Memory(+Y)\""), std::string::npos);
  EXPECT_NE(bytes.find("custom string noise = \"Depolarizing[CodeCapacity]\""), std::string::npos);
  EXPECT_NE(bytes.find("custom string noisePlacement = \"After\""), std::string::npos);
  EXPECT_NE(bytes.find("custom string preparation = \"ideal\""), std::string::npos);
  EXPECT_NE(bytes.find("custom string readout = \"ideal\""), std::string::npos);
  EXPECT_NE(bytes.find("inputs:opacity = 0.28"), std::string::npos);
  EXPECT_NE(bytes.find("inputs:opacity = 1\n"), std::string::npos);
  EXPECT_EQ(bytes.find("inputs:opacity = 0.65"), std::string::npos);
  EXPECT_NE(bytes.find("normal3f[] normals"), std::string::npos);
  EXPECT_NE(bytes.find("interpolation = \"vertex\""), std::string::npos);
  EXPECT_NE(bytes.find("doubleSided = true"), std::string::npos);
  EXPECT_NE(bytes.find("\\\"test\\\""), std::string::npos);
  EXPECT_EQ(bytes.find("asset inputs:"), std::string::npos);
  EXPECT_NE(bytes.find("inputs:useSpecularWorkflow = 1"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Circular tubes share round joins across records without changing path or radius.
////////////////////////////////////////////////////////////
TEST(SpacetimeMesh, RoundTwistJoins) {
  CircuitDiagramDescription d;
  d.spacetimeCodeDistance = 1;
  d.spacetimeReferenceRoundCycles = 1;
  d.spacetimeDefects = {{'Y', {{0, 0, 0}, {0, 0, 1}}, false, {}, true}, {'Y', {{0, 0, 1}, {1, 0, 1}}, false, {}}};
  const auto mesh = BuildCircuitSpacetimeMesh(d);
  // Two 16-sided cylinders and three (not four) 16-by-8 spherical joins.
  ASSERT_EQ(mesh.size(), 2U * 32 + 3U * 224);
  bool roundedOutsideCorner = false;
  for (const auto& tri : mesh) {
    EXPECT_DOUBLE_EQ(tri.color[3], 1);
    std::array<double, 3> a{};
    std::array<double, 3> b{};
    std::array<double, 3> outward{};
    for (std::size_t j = 0; j < 3; ++j) {
      a[j] = tri.vertices[1][j] - tri.vertices[0][j];
      b[j] = tri.vertices[2][j] - tri.vertices[0][j];
    }
    for (std::size_t j = 0; j < 3; ++j) {
      outward[j] = a[(j + 1) % 3] * b[(j + 2) % 3] - a[(j + 2) % 3] * b[(j + 1) % 3];
    }
    for (std::size_t i = 0; i < 3; ++i) {
      const auto& p = tri.vertices[i];
      const auto& n = tri.normals[i];
      EXPECT_NEAR(std::hypot(n[0], n[1], n[2]), 1, ROUNDING_TOLERANCE);
      EXPECT_GT(outward[0] * n[0] + outward[1] * n[1] + outward[2] * n[2], 0);
      const double first = std::hypot(p[0], p[1], p[2] - std::clamp(p[2], 0.0, 1.0));
      const double second = std::hypot(p[0] - std::clamp(p[0], 0.0, 1.0), p[1], p[2] - 1);
      EXPECT_LE(std::min(first, second), .016 + ROUNDING_TOLERANCE);
      roundedOutsideCorner |= (p[0] < -.005 && p[2] > 1.005);
    }
  }
  EXPECT_TRUE(roundedOutsideCorner);
  d.spacetimeDefects = {{'Y', {{0, 0, 0}, {0, 0, 1}, {1, 0, 1}}, false, {}}};
  const auto joined = BuildCircuitSpacetimeMesh(d);
  ASSERT_EQ(joined.size(), mesh.size());
  for (std::size_t i = 0; i < mesh.size(); ++i) {
    EXPECT_EQ(joined[i].vertices, mesh[i].vertices);
    EXPECT_EQ(joined[i].normals, mesh[i].normals);
  }
}

////////////////////////////////////////////////////////////
/// @brief A cap edge partway along an opposite-type face produces a twist; same-type joins and H-wall terminations
///        do not.
////////////////////////////////////////////////////////////
TEST(SpacetimeMesh, TwistsFollowSurfaceJunctions) {
  std::vector<CircuitSpacetimeDefect> faces{
      {'X', {{0, 0, 0}, {3, 0, 0}, {3, 0, 5}, {0, 0, 5}}, false, {}},
      {'Z', {{1, 0, 3}, {2, 0, 3}, {2, 2, 3}, {1, 2, 3}}, true, {}},
      {'X', {{0, 0, 5}, {3, 0, 5}, {3, 2, 5}, {0, 2, 5}}, true, {}}};
  RebuildCircuitSpacetimeTwists(faces);
  ASSERT_EQ(faces.size(), 4U);
  EXPECT_EQ(faces.back().vertices, (std::vector<std::array<double, 3>>{{1, 0, 3}, {2, 0, 3}}));
  RebuildCircuitSpacetimeTwists(faces);
  EXPECT_EQ(faces.size(), 4U);
  // A domain wall exchanging boundary types is not a spurious twist branch.
  faces.push_back({'H', {{1, 0, 3}, {2, 0, 3}, {2, 2, 3}, {1, 2, 3}}, false, {}});
  RebuildCircuitSpacetimeTwists(faces);
  EXPECT_EQ(std::count_if(faces.begin(), faces.end(), [](const auto& f) { return f.type == 'Y'; }), 0);
}
