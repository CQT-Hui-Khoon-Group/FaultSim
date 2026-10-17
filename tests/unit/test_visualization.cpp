////////////////////////////////////////////////////////////
/// @file test_visualization.cpp
/// @brief Tests for plotting helpers, output paths, and visualization configuration in FaultSim
///
/// Checks plot format maps, script generation, directory handling, and error paths for
/// visualization utilities used to summarize simulation results.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <iterator>
#include <sstream>
#include <test_paths.hpp>
#include <unordered_set>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Test fixture for Visualization tests
///
/// Provides an isolated temporary directory for generated scripts and plot outputs.
////////////////////////////////////////////////////////////
class VisualizationTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Create temporary test directory
      testDir = std::filesystem::temp_directory_path() / "FaultSimVisualizationTest";
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Remove the temporary directory and generated artifacts.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up test directory
      std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief Concurrent publishers expose one complete payload and clean every staging directory.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ConcurrentPublicationDoesNotSharePartialFiles) {
  const auto target = testDir / "concurrent-publication.bin";
  std::vector<std::future<void>> writers;
  for (int index = 0; index < 8; ++index) {
    writers.push_back(std::async(std::launch::async, [target, index] {
      RenderScratch::PublishBytes(std::string(65536, static_cast<char>('A' + index)), target);
    }));
  }
  for (auto& writer : writers) EXPECT_NO_THROW(writer.get());
  std::ifstream input(target, std::ios::binary);
  const std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  ASSERT_EQ(contents.size(), 65536U);
  EXPECT_GE(contents.front(), 'A');
  EXPECT_LE(contents.front(), 'H');
  EXPECT_EQ(contents, std::string(contents.size(), contents.front()));
  for (const auto& entry : std::filesystem::directory_iterator(testDir)) {
    EXPECT_EQ(entry.path(), target);
  }
}

////////////////////////////////////////////////////////////
/// @brief Assert equal column/row sizes and compare every numeric cell within tolerance.
///
/// @param actual Observed column-major series.
/// @param expected Expected column-major series.
/// @param tolerance Comparison tolerance.
////////////////////////////////////////////////////////////
static void ExpectSeriesNear(
    const std::vector<std::vector<double>>& actual,
    const std::vector<std::vector<double>>& expected,
    double tolerance = 1e-12) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t column = 0; column < expected.size(); ++column) {
    ASSERT_EQ(actual[column].size(), expected[column].size());
    for (std::size_t row = 0; row < expected[column].size(); ++row) {
      EXPECT_NEAR(actual[column][row], expected[column][row], tolerance) << "column=" << column << " row=" << row;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks strict locale-independent parsing of numeric plot data.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ReadDataUsesStrictLocaleIndependentNumbers) {
  const auto file = testDir / "numbers.txt";
  {
    std::ofstream out(file);
    out << "+1.25 -2.5e-3\r\n\t-0 +3E+2\n";
  }
  const auto data = ReadData(file);
  ASSERT_EQ(data.size(), 2U);
  EXPECT_DOUBLE_EQ(data[0][0], 1.25);
  EXPECT_DOUBLE_EQ(data[1][0], -0.0025);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(data[0][1]), 0x8000000000000000ULL);
  EXPECT_DOUBLE_EQ(data[1][1], 300);
  {
    std::ofstream out(file);
    out << "nan inf -inf\n";
  }
  const auto nonfinite = ReadData(file);
  ASSERT_EQ(nonfinite.size(), 3U);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(nonfinite[0][0]) & 0x7ff0000000000000ULL, 0x7ff0000000000000ULL);
  EXPECT_NE(std::bit_cast<std::uint64_t>(nonfinite[0][0]) & 0x000fffffffffffffULL, 0U);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(nonfinite[1][0]), 0x7ff0000000000000ULL);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(nonfinite[2][0]), 0xfff0000000000000ULL);
  for (const std::string text : {"1 bad\n", "1e999\n", "1 2\n3\n", "+\n", "+-1\n", "1,5\n"}) {
    {
      std::ofstream out(file);
      out << text;
    }
    EXPECT_THROW(ReadData(file), std::runtime_error) << text;
  }
}

////////////////////////////////////////////////////////////
/// @brief Buffered table serialization preserves scientific formatting and round-trip bits.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, WriteDataPreservesPrecisionAcrossBufferFlushes) {
  const auto file = testDir / "formatted.txt";
  const std::vector<double> values = {
      0.0,
      -0.0,
      1.0,
      -1.25,
      1e-300,
      1e300,
      0.9999,
      0.99999999,
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::denorm_min()};
  std::vector<std::vector<double>> columns(2);
  for (std::size_t i = 0; i < 5000; ++i) {
    columns[0].push_back(values[i % values.size()]);
    columns[1].push_back(double(i) / 7.0);
  }
  WriteData(file, columns);
  const auto actual = ReadData(file);
  ASSERT_EQ(actual.size(), columns.size());
  std::ifstream input(file);
  std::string line;
  for (std::size_t row = 0; row < columns[0].size(); ++row) {
    ASSERT_TRUE(std::getline(input, line));
    EXPECT_EQ(
        line,
        ToScientificString(columns[0][row], std::numeric_limits<double>::max_digits10) + '\t' +
            ToScientificString(columns[1][row], std::numeric_limits<double>::max_digits10));
    for (std::size_t col = 0; col < columns.size(); ++col)
      EXPECT_EQ(std::bit_cast<std::uint64_t>(actual[col][row]), std::bit_cast<std::uint64_t>(columns[col][row]));
  }
  EXPECT_FALSE(std::getline(input, line));
  EXPECT_THROW(WriteData(file, {{1, 2}, {3}}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief PLOT_EXTENSIONS constant
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotExtensions) {
  EXPECT_EQ(PLOT_EXTENSIONS.at("png"), "pngcairo");
  EXPECT_EQ(PLOT_EXTENSIONS.at("pdf"), "pdfcairo");
  EXPECT_EQ(PLOT_EXTENSIONS.at("svg"), "svg");

  EXPECT_EQ(PLOT_EXTENSIONS.size(), 3);
}

////////////////////////////////////////////////////////////
/// @brief COLORS constant
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, Colors) {
  EXPECT_EQ(COLORS.size(), 9);
  EXPECT_EQ(COLORS[0], "#FF0000");  // Red
  EXPECT_EQ(COLORS[1], "#0000FF");  // Blue
  EXPECT_EQ(COLORS[2], "#FFA500");  // Orange
  EXPECT_EQ(COLORS[3], "#FF00FF");  // Magenta
  EXPECT_EQ(COLORS[4], "#00FFFF");  // Cyan
  EXPECT_EQ(COLORS[5], "#00FFA5");  // Green-Cyan
  EXPECT_EQ(COLORS[6], "#A500FF");  // Purple
  EXPECT_EQ(COLORS[7], "#00FF00");  // Green
  EXPECT_EQ(COLORS[8], "#00A5FF");  // Blue-Green
}

////////////////////////////////////////////////////////////
/// @brief DASH_TYPES constant
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, DashTypes) {
  EXPECT_EQ(DASH_TYPES.size(), 6);
  for (std::size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(DASH_TYPES[i], i + 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief BINS constant
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, Bins) {
  EXPECT_EQ(BINS, 50);
}

////////////////////////////////////////////////////////////
/// @brief PlotCommandConfig struct
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotCommandConfigDefaultValues) {
  PlotCommandConfig config;
  EXPECT_FALSE(config.darkMode);

  EXPECT_EQ(config.plotExtension, "png");
  EXPECT_EQ(config.plotFont, "Arial,32");
  EXPECT_EQ(config.plotSize, "3240,1440");
  EXPECT_EQ(config.dependentVariable, "Logical Fidelity");
  EXPECT_EQ(config.yLabelFormat, "%1.1e");
  EXPECT_EQ(config.xLabelFormat, "%1.1e");
  EXPECT_TRUE(config.yLogScale);
  EXPECT_TRUE(config.xLogScale);
  EXPECT_EQ(config.keyFont, "Arial,20");
  EXPECT_FALSE(config.displayLinearReference);
  EXPECT_FALSE(config.enableY2Axis);
  EXPECT_EQ(config.y2Label, "Fault Probability");
  EXPECT_FALSE(config.y2LogScale);
  EXPECT_EQ(config.barFillPattern, 6);
  // Unspecified range defaults must not compare equal to zero.
  EXPECT_FALSE(config.xMin == 0.0);  // Should not be 0
  EXPECT_FALSE(config.xMax == 0.0);  // Should not be 0
  EXPECT_FALSE(config.yMin == 0.0);  // Should not be 0
  EXPECT_FALSE(config.yMax == 0.0);  // Should not be 0
  EXPECT_TRUE(config.dataFileInfo.empty());
}

////////////////////////////////////////////////////////////
/// @brief PlotCommandConfig custom values
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotCommandConfigCustomValues) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.plotExtension = "pdf";
  config.plotFont = "Times,24";
  config.plotSize = "1920,1080";
  config.dependentVariable = "Error Rate";
  config.independentVariable = "Noise Level";
  config.subtitle = "Test Configuration";
  config.yLabelFormat = "%2.2f";
  config.xLabelFormat = "%3.1e";
  config.xTics = "0,0.5,1";
  config.yTics = "0,0.1,0.2";
  config.xMinorTics = "0.1";
  config.yMinorTics = "0.05";
  config.yLogScale = false;
  config.xLogScale = false;
  config.displayLinearReference = true;
  config.xMin = 0.0;
  config.xMax = 1.0;
  config.yMin = 0.0;
  config.yMax = 0.5;
  config.keyFont = "Times,16";
  config.enableY2Axis = true;
  config.y2Label = "Probability";
  config.y2LogScale = true;
  config.barFillPattern = 3;

  EXPECT_EQ(config.plotExtension, "pdf");
  EXPECT_EQ(config.plotFont, "Times,24");
  EXPECT_EQ(config.plotSize, "1920,1080");
  EXPECT_EQ(config.dependentVariable, "Error Rate");
  EXPECT_EQ(config.independentVariable, "Noise Level");
  EXPECT_EQ(config.subtitle, "Test Configuration");
  EXPECT_EQ(config.yLabelFormat, "%2.2f");
  EXPECT_EQ(config.xLabelFormat, "%3.1e");
  EXPECT_EQ(config.xTics, "0,0.5,1");
  EXPECT_EQ(config.yTics, "0,0.1,0.2");
  EXPECT_EQ(config.xMinorTics, "0.1");
  EXPECT_EQ(config.yMinorTics, "0.05");
  EXPECT_FALSE(config.yLogScale);
  EXPECT_FALSE(config.xLogScale);
  EXPECT_TRUE(config.displayLinearReference);
  EXPECT_DOUBLE_EQ(config.xMin, 0.0);
  EXPECT_DOUBLE_EQ(config.xMax, 1.0);
  EXPECT_DOUBLE_EQ(config.yMin, 0.0);
  EXPECT_DOUBLE_EQ(config.yMax, 0.5);
  EXPECT_EQ(config.keyFont, "Times,16");
  EXPECT_TRUE(config.enableY2Axis);
  EXPECT_EQ(config.y2Label, "Probability");
  EXPECT_TRUE(config.y2LogScale);
  EXPECT_EQ(config.barFillPattern, 3);
}

////////////////////////////////////////////////////////////
/// @brief PlotCommandConfig data-file entries
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotCommandConfigDataFileInfo) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;

  // Add data file info
  config.dataFileInfo.push_back({"data1.txt", "1:2", "Series 1", "#FF0000", -1});
  config.dataFileInfo.push_back({"data2.txt", "1:3", "Series 2", "#0000FF", 2});

  EXPECT_EQ(config.dataFileInfo.size(), 2);

  auto& info1 = config.dataFileInfo[0];
  EXPECT_EQ(std::get<0>(info1), "data1.txt");
  EXPECT_EQ(std::get<1>(info1), "1:2");
  EXPECT_EQ(std::get<2>(info1), "Series 1");
  EXPECT_EQ(std::get<3>(info1), "#FF0000");
  EXPECT_EQ(std::get<4>(info1), -1);

  auto& info2 = config.dataFileInfo[1];
  EXPECT_EQ(std::get<0>(info2), "data2.txt");
  EXPECT_EQ(std::get<1>(info2), "1:3");
  EXPECT_EQ(std::get<2>(info2), "Series 2");
  EXPECT_EQ(std::get<3>(info2), "#0000FF");
  EXPECT_EQ(std::get<4>(info2), 2);
}

////////////////////////////////////////////////////////////
/// @brief HEXtoRGB function
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBBasic) {
  auto rgb = HEXtoRGB("#FF0000");
  EXPECT_EQ(std::get<0>(rgb), 255);  // R
  EXPECT_EQ(std::get<1>(rgb), 0);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HEXtoRGB("#00FF00");
  EXPECT_EQ(std::get<0>(rgb), 0);  // R
  EXPECT_EQ(std::get<1>(rgb), 255);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HEXtoRGB("#0000FF");
  EXPECT_EQ(std::get<0>(rgb), 0);  // R
  EXPECT_EQ(std::get<1>(rgb), 0);  // G
  EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

////////////////////////////////////////////////////////////
/// @brief HEXtoRGB mixed color values
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBMixed) {
  auto rgb = HEXtoRGB("#FFAA00");
  EXPECT_EQ(std::get<0>(rgb), 255);  // R
  EXPECT_EQ(std::get<1>(rgb), 170);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HEXtoRGB("#00FFFF");
  EXPECT_EQ(std::get<0>(rgb), 0);  // R
  EXPECT_EQ(std::get<1>(rgb), 255);  // G
  EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

////////////////////////////////////////////////////////////
/// @brief HEXtoRGB edge cases
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBEdgeCases) {
  auto rgb = HEXtoRGB("#000000");
  EXPECT_EQ(std::get<0>(rgb), 0);  // R
  EXPECT_EQ(std::get<1>(rgb), 0);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HEXtoRGB("#FFFFFF");
  EXPECT_EQ(std::get<0>(rgb), 255);  // R
  EXPECT_EQ(std::get<1>(rgb), 255);  // G
  EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

////////////////////////////////////////////////////////////
/// @brief RGBtoHEX function
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHEXBasic) {
  std::tuple<int, int, int> rgb{255, 0, 0};
  std::string hex = RGBtoHEX(rgb);
  EXPECT_EQ(hex, "#FF0000");

  rgb = {0, 255, 0};
  hex = RGBtoHEX(rgb);
  EXPECT_EQ(hex, "#00FF00");

  rgb = {0, 0, 255};
  hex = RGBtoHEX(rgb);
  EXPECT_EQ(hex, "#0000FF");
}

////////////////////////////////////////////////////////////
/// @brief RGBtoHEX mixed color values
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHEXMixed) {
  std::tuple<int, int, int> rgb{255, 170, 0};
  std::string hex = RGBtoHEX(rgb);
  EXPECT_EQ(hex, "#FFAA00");

  rgb = {0, 255, 255};
  hex = RGBtoHEX(rgb);
  EXPECT_EQ(hex, "#00FFFF");
}

////////////////////////////////////////////////////////////
/// @brief RGBtoHEX edge cases
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHEXEdgeCases) {
  std::tuple<int, int, int> rgb{0, 0, 0};
  std::string hex = RGBtoHEX(rgb);
  EXPECT_EQ(hex, "#000000");

  rgb = {255, 255, 255};
  hex = RGBtoHEX(rgb);
  EXPECT_EQ(hex, "#FFFFFF");
}

////////////////////////////////////////////////////////////
/// @brief RGBtoHSV function
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVBasic) {
  auto hsv = RGBtoHSV({255, 0, 0});  // Red
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);  // Hue
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);  // Saturation
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);  // Value

  hsv = RGBtoHSV({0, 255, 0});  // Green
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 120.0);  // Hue
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);  // Saturation
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);  // Value

  hsv = RGBtoHSV({0, 0, 255});  // Blue
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 240.0);  // Hue
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);  // Saturation
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);  // Value
}

////////////////////////////////////////////////////////////
/// @brief RGBtoHSV mixed color values
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVMixed) {
  auto hsv = RGBtoHSV({255, 255, 0});  // Yellow
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 60.0);  // Hue
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);  // Saturation
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);  // Value

  hsv = RGBtoHSV({255, 0, 255});  // Magenta
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 300.0);  // Hue
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);  // Saturation
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);  // Value
}

////////////////////////////////////////////////////////////
/// @brief RGBtoHSV edge cases
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVEdgeCases) {
  auto hsv = RGBtoHSV({0, 0, 0});  // Black
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);  // Hue (undefined, but should be 0)
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);  // Saturation
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 0.0);  // Value

  hsv = RGBtoHSV({255, 255, 255});  // White
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);  // Hue (undefined, but should be 0)
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);  // Saturation
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);  // Value
}

////////////////////////////////////////////////////////////
/// @brief HSVtoRGB function
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBBasic) {
  auto rgb = HSVtoRGB({0.0, 1.0, 1.0});  // Red
  EXPECT_EQ(std::get<0>(rgb), 255);  // R
  EXPECT_EQ(std::get<1>(rgb), 0);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HSVtoRGB({120.0, 1.0, 1.0});  // Green
  EXPECT_EQ(std::get<0>(rgb), 0);  // R
  EXPECT_EQ(std::get<1>(rgb), 255);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HSVtoRGB({240.0, 1.0, 1.0});  // Blue
  EXPECT_EQ(std::get<0>(rgb), 0);  // R
  EXPECT_EQ(std::get<1>(rgb), 0);  // G
  EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

////////////////////////////////////////////////////////////
/// @brief HSVtoRGB mixed color values
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBMixed) {
  auto rgb = HSVtoRGB({60.0, 1.0, 1.0});  // Yellow
  EXPECT_EQ(std::get<0>(rgb), 255);  // R
  EXPECT_EQ(std::get<1>(rgb), 255);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HSVtoRGB({300.0, 1.0, 1.0});  // Magenta
  EXPECT_EQ(std::get<0>(rgb), 255);  // R
  EXPECT_EQ(std::get<1>(rgb), 0);  // G
  EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

////////////////////////////////////////////////////////////
/// @brief HSVtoRGB edge cases
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBEdgeCases) {
  auto rgb = HSVtoRGB({0.0, 0.0, 0.0});  // Black
  EXPECT_EQ(std::get<0>(rgb), 0);  // R
  EXPECT_EQ(std::get<1>(rgb), 0);  // G
  EXPECT_EQ(std::get<2>(rgb), 0);  // B

  rgb = HSVtoRGB({0.0, 0.0, 1.0});  // White
  EXPECT_EQ(std::get<0>(rgb), 255);  // R
  EXPECT_EQ(std::get<1>(rgb), 255);  // G
  EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

////////////////////////////////////////////////////////////
/// @brief GetColorShades function
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GetColorShades) {
  std::string baseColor = "#FF0000";  // Red
  auto shades = GetColorShades(baseColor, 5);

  EXPECT_EQ(shades.size(), 5);
  // GetColorShades creates: 2 light shades, 1 base color, 2 dark shades
  // So the base color should be at index 2 (middle)
  EXPECT_EQ(shades[2], baseColor);  // Base color should be in the middle

  // All shades should be valid hex colors
  for (const auto& shade : shades) {
    EXPECT_EQ(shade.length(), 7);  // #RRGGBB format
    EXPECT_EQ(shade[0], '#');
    EXPECT_TRUE(std::all_of(shade.begin() + 1, shade.end(), ::isxdigit));
  }
}

////////////////////////////////////////////////////////////
/// @brief Distances share hue and shape while decoder and estimator comparisons retain distinct patterns.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MetricStylesSeparateVisualDimensions) {
  MetricSeriesStyles styles(true);
  for (const auto& circuit : {"Memory(AVG)", "Memory(+Z)"})
    for (const auto& noise : {"Depolarizing", "AmplitudeDamping"})
      for (const auto& encoding :
           {"RotatedSurfaceCode(3)",
            "RotatedSurfaceCode(5)",
            "RotatedSurfaceCode(7)",
            "SteaneCode(1|3)",
            "SteaneCode(2|3)"})
        for (const auto& backend : {"StabilizerState", "DensityMatrix", "StateVector"})
          styles.Register(circuit, noise, encoding, backend);
  const auto get =
      [&](const std::string& encoding, const std::string& decoder, const std::string& estimator, bool dark) {
        return styles.Get("Memory(AVG)", "Depolarizing", encoding, "StabilizerState", decoder, estimator, dark);
      };
  for (bool dark : {false, true}) {
    const auto d3 = get("RotatedSurfaceCode(3)", "MWPM", "NIS", dark);
    const auto d5 = get("RotatedSurfaceCode(5)", "MWPM", "NIS", dark);
    const auto d7 = get("RotatedSurfaceCode(7)", "MWPM", "NIS", dark);
    EXPECT_NE(d3.color, d5.color);
    EXPECT_NE(d5.color, d7.color);
    const auto [h3, s3, v3] = RGBtoHSV(HEXtoRGB(d3.color));
    const auto [h5, s5, v5] = RGBtoHSV(HEXtoRGB(d5.color));
    const auto [h7, s7, v7] = RGBtoHSV(HEXtoRGB(d7.color));
    EXPECT_NEAR(h3, h5, 1.0);
    EXPECT_NEAR(h3, h7, 1.0);
    EXPECT_GT(v3, v5);
    EXPECT_GT(v5, v7);
    EXPECT_EQ(d3.dashType, d7.dashType);
    EXPECT_EQ(d3.pointType, d7.pointType);
    const auto native = get("RotatedSurfaceCode(3)", "Native", "NIS", dark);
    EXPECT_EQ(native.color, d3.color);
    EXPECT_NE(native.dashType, d3.dashType);
    const auto general = get("RotatedSurfaceCode(3)", "MWPM(UniformGeneral)", "NIS", dark);
    const auto pauli = get("RotatedSurfaceCode(3)", "MWPM(UniformPauli)", "NIS", dark);
    EXPECT_NE(general.dashType, d3.dashType);
    EXPECT_NE(pauli.dashType, d3.dashType);
    EXPECT_NE(general.dashType, pauli.dashType);
    const auto is = get("RotatedSurfaceCode(3)", "MWPM", "IS", dark);
    const auto ris = get("RotatedSurfaceCode(3)", "MWPM", "RIS", dark);
    EXPECT_EQ(is.color, d3.color);
    EXPECT_NE(is.dashType, d3.dashType);
    EXPECT_NE(ris.dashType, is.dashType);
    EXPECT_EQ(is.pointType, d3.pointType);
    EXPECT_EQ(ris.pointType, d3.pointType);
  }
  const auto original = get("RotatedSurfaceCode(3)", "MWPM", "NIS", true).color;
  EXPECT_EQ(
      original,
      styles.Get("Memory(+Z)", "Depolarizing", "RotatedSurfaceCode(3)", "StabilizerState", "MWPM", "NIS", true).color);
  EXPECT_NE(
      original,
      styles.Get("Memory(AVG)", "AmplitudeDamping", "RotatedSurfaceCode(3)", "StabilizerState", "MWPM", "NIS", true)
          .color);
  EXPECT_NE(
      original,
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "DensityMatrix", "MWPM", "", true).color);
  EXPECT_EQ(
      get("RotatedSurfaceCode(3)", "MWPM", "NIS", true).dashType,
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "DensityMatrix", "MWPM", "", true).dashType);
  const auto stateVector = styles.Get(
      "Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "StateVector", "MWPM", "", true);
  EXPECT_NE(stateVector.color, original);
  EXPECT_NE(stateVector.color,
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "DensityMatrix", "MWPM", "", true).color);
  EXPECT_EQ(stateVector.dashType, get("RotatedSurfaceCode(3)", "MWPM", "NIS", true).dashType);
  EXPECT_EQ(get("SteaneCode(1|3)", "Native", "NIS", true).color, get("SteaneCode(2|3)", "Native", "NIS", true).color);
  EXPECT_NE(get("SteaneCode(1|3)", "Native", "NIS", true).pointType, get("SteaneCode(2|3)", "Native", "NIS", true).pointType);
  EXPECT_EQ(
      get("RotatedSurfaceCode(3)", "MWPM", "NIS", true).pointType - 1,
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "DensityMatrix", "MWPM", "", true).pointType);
}

////////////////////////////////////////////////////////////
/// @brief Noise colors and encoding shapes remain independent of localization and registration order.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MetricStylesShareNoiseAndEncodingIdentity) {
  MetricSeriesStyles forward, reverse;
  const std::vector<std::string> encodings{"None", "CliNR(2|1:10)", "CliNR(4|1:10)"};
  const std::vector<std::string> noises{"AmplitudeDamping[CircuitLevel(0)]", "AmplitudeDamping[CircuitLevel(1)]", "Unitary(Z)[CircuitLevel(0)]"};
  for (const auto& encoding : encodings)
    for (const auto& noise : noises)
      forward.Register("C", noise, encoding, "StabilizerState");
  for (auto encoding = encodings.rbegin(); encoding != encodings.rend(); ++encoding)
    for (auto noise = noises.rbegin(); noise != noises.rend(); ++noise)
      reverse.Register("C", *noise, *encoding, "StabilizerState");
  std::set<int> markers;
  std::set<int> patterns;
  std::set<std::string> colors;
  for (const auto& encoding : encodings) {
    const auto base = forward.Get("C", noises[0], encoding, "StabilizerState", "Native", "NIS", true);
    const auto localized = forward.Get("C", noises[1], encoding, "StabilizerState", "Native", "NIS", true);
    const auto unitary = forward.Get("C", noises[2], encoding, "StabilizerState", "Native", "NIS", true);
    const auto reordered = reverse.Get("C", noises[0], encoding, "StabilizerState", "Native", "NIS", true);
    EXPECT_EQ(base.color, localized.color);
    EXPECT_NE(base.color, unitary.color);
    EXPECT_EQ(base.pointType, unitary.pointType);
    EXPECT_EQ(base.dashType, unitary.dashType);
    EXPECT_NE(base.dashType, localized.dashType);
    EXPECT_EQ(base.color, reordered.color);
    EXPECT_EQ(base.pointType, reordered.pointType);
    EXPECT_EQ(base.dashType, reordered.dashType);
    markers.insert(base.pointType);
    patterns.insert(base.dashType);
    colors.insert(base.color);
  }
  EXPECT_EQ(markers.size(), 3u);
  EXPECT_EQ(patterns.size(), 3u);
  EXPECT_EQ(colors.size(), 1u);
}

////////////////////////////////////////////////////////////
/// @brief Palette extensions do not repeat after nine channels or depend on registration order.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MetricStylesExtendPaletteAndIsolateThemes) {
  MetricSeriesStyles forward, reverse;
  for (int i = 0; i < 30; ++i) {
    forward.Register("Circuit", "Noise" + std::to_string(i), "None", "StabilizerState");
    reverse.Register("Circuit", "Noise" + std::to_string(29 - i), "None", "StabilizerState");
  }
  std::unordered_set<std::string> colors;
  for (int i = 0; i < 30; ++i) {
    const auto noise = "Noise" + std::to_string(i);
    const auto a = forward.Get("Circuit", noise, "None", "StabilizerState", "Native", "NIS", true);
    const auto b = reverse.Get("Circuit", noise, "None", "StabilizerState", "Native", "NIS", true);
    EXPECT_EQ(a.color, b.color);
    colors.insert(a.color);
  }
  EXPECT_EQ(colors.size(), 30u);
  MetricSeriesStyles distances;
  distances.Register("C", "N", "RotatedSurfaceCode(3)", "S");
  distances.Register("C", "N", "RotatedSurfaceCode(7)", "S");
  const auto light = distances.Get("C", "N", "RotatedSurfaceCode(7)", "S", "MWPM", "IS", false);
  const auto dark = distances.Get("C", "N", "RotatedSurfaceCode(7)", "S", "MWPM", "IS", true);
  EXPECT_NE(light.color, dark.color);
  EXPECT_EQ(light.color, distances.Get("C", "N", "RotatedSurfaceCode(7)", "S", "MWPM", "IS", false).color);
  EXPECT_THROW(distances.Get("missing", "N", "None", "S", "MWPM", "IS", true), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Single-decoder plots default to solid lines without changing color or markers.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MetricStylesDefaultToSolid) {
  MetricSeriesStyles single, comparison(true);
  single.Register("C", "N", "RotatedSurfaceCode(3)", "S");
  comparison.Register("C", "N", "RotatedSurfaceCode(3)", "S");
  for (const auto& decoder : {"Native", "MWPM"}) {
    for (bool dark : {false, true}) {
      const auto solid = single.Get("C", "N", "RotatedSurfaceCode(3)", "S", decoder, "NIS", dark);
      const auto compared = comparison.Get("C", "N", "RotatedSurfaceCode(3)", "S", decoder, "NIS", dark);
      EXPECT_EQ(solid.dashType, 1);
      EXPECT_EQ(compared.dashType, (std::string(decoder) == "MWPM") ? 2 : 1);
      EXPECT_EQ(solid.color, compared.color);
      EXPECT_EQ(solid.pointType, compared.pointType);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Marker overrides apply to observations and legend keys without marking fit grids.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MetricMarkerOverridesRender) {
  const auto data = testDir / "marker-data.txt";
  {
    std::ofstream out(data);
    out << "1 0.3 0.2 0.4\n2 0.6 0.5 0.7\n";
  }
  for (bool dark : {false, true}) {
    PlotCommandConfig config;
    config.darkMode = dark;
    config.imageFilename = (testDir / (dark ? "markers-dark.png" : "markers-light.png")).string();
    config.plotSize = "800,400";
    config.plotFont = "Arial,12";
    config.keyFont = "Arial,10";
    config.xMin = 0.5;
    config.xMax = 2.5;
    config.yMin = 0;
    config.yMax = 1;
    config.dataFileInfo = {
        {data.string(), "1:2", "Fit IS", "#EE6600", 2},
        {data.string(), "1:2:3:4", "Evaluated IS", "#EE6600", -1},
        {data.string(), "1:2", "RIS", "#DD88AA", 1}};
    config.dataSeriesStyles = {{0, "linespoints-key"}, {1, "yerrorbars"}, {2, "linespoints"}};
    config.dataSeriesPointTypes = {{0, 5}, {1, 5}, {2, 9}};
    const auto command = BuildGnuplotCommand(config);
    EXPECT_NE(command.find("keyentry with linespoints lw 2 lc rgb '#EE6600' dt 2 pt 5 ps 1.3"), std::string::npos);
    EXPECT_NE(command.find("with yerrorbars pt 5 ps 1.3"), std::string::npos);
    EXPECT_NE(command.find("with linespoints pt 9 ps 1.3"), std::string::npos);
    EXPECT_EQ(command.find("with linespoints pt 5"), std::string::npos);
    EXPECT_NO_THROW(ExecuteGnuplotCommand(command));
    EXPECT_TRUE(std::filesystem::exists(config.imageFilename));
  }
}

////////////////////////////////////////////////////////////
/// @brief GetColorShades single shade
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GetColorShadesSingle) {
  std::string baseColor = "#00FF00";  // Green
  auto shades = GetColorShades(baseColor, 1);

  EXPECT_EQ(shades.size(), 1);
  EXPECT_EQ(shades[0], baseColor);
}

////////////////////////////////////////////////////////////
/// @brief GetColorShades multiple shades
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GetColorShadesMany) {
  std::string baseColor = "#0000FF";  // Blue
  auto shades = GetColorShades(baseColor, 10);

  EXPECT_EQ(shades.size(), 10);
  // GetColorShades creates: 4 light shades, 1 base color, 5 dark shades
  // So the base color should be at index 4 (middle)
  EXPECT_EQ(shades[4], baseColor);

  // All shades should be different from each other
  std::unordered_set<std::string> uniqueShades(shades.begin(), shades.end());
  EXPECT_EQ(uniqueShades.size(), 10);
}

////////////////////////////////////////////////////////////
/// @brief MakeMonoSubtitle function
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleNone) {
  std::string subtitle = MakeMonoSubtitle(false, "Circuit1", false, "Decoder1", false, "Noise1", false, "Encoding1");
  EXPECT_TRUE(subtitle.empty());
}

////////////////////////////////////////////////////////////
/// @brief MakeMonoSubtitle single field
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleSingle) {
  std::string subtitle = MakeMonoSubtitle(true, "Circuit1", false, "Decoder1", false, "Noise1", false, "Encoding1");
  EXPECT_EQ(subtitle, "Circuit: Circuit1");
}

////////////////////////////////////////////////////////////
/// @brief MakeMonoSubtitle multiple fields
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleMultiple) {
  std::string subtitle = MakeMonoSubtitle(true, "Circuit1", true, "Decoder1", true, "Noise1", true, "Encoding1");
  // MakeMonoSubtitle processes parameters in order: encoding, decoder, noise, circuit
  EXPECT_EQ(subtitle, "Encoding: Encoding1 | Decoder: Decoder1 | Noise: Noise1 | Circuit: Circuit1");
}

////////////////////////////////////////////////////////////
/// @brief MakeMonoSubtitle partial fields
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitlePartial) {
  std::string subtitle = MakeMonoSubtitle(false, "Circuit1", true, "Decoder1", false, "Noise1", true, "Encoding1");
  EXPECT_EQ(subtitle, "Encoding: Encoding1 | Decoder: Decoder1");
}

////////////////////////////////////////////////////////////
/// @brief GetTimestamp function
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, TimestampHasCalendarAndMicrosecondFormat) {
  std::string timestamp1 = GetTimestamp();
  std::string timestamp2 = GetTimestamp();

  // Check the first timestamp's format; uniqueness is not asserted.
  // Format should be: MM-DD-YYYY-HH-MM-SS-XXXXXX (where XXXXXX is microseconds)
  EXPECT_EQ(timestamp1.length(), 26);  // 2-2-4-2-2-2-6 + 6 hyphens = 26

  // Check format
  EXPECT_EQ(timestamp1[2], '-');
  EXPECT_EQ(timestamp1[5], '-');
  EXPECT_EQ(timestamp1[10], '-');
  EXPECT_EQ(timestamp1[13], '-');
  EXPECT_EQ(timestamp1[16], '-');
  EXPECT_EQ(timestamp1[19], '-');
}

////////////////////////////////////////////////////////////
/// @brief Short headings and intentional breaks are preserved and safely quoted.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HeadingWrapPreservesShortTextAndExplicitBreaks) {
  EXPECT_EQ(FormatGnuplotHeading("Short | heading"), "\"Short | heading\"");
  EXPECT_EQ(FormatGnuplotHeading("Title\\nMetadata"), "\"Title\\nMetadata\"");
  EXPECT_EQ(FormatGnuplotHeading("Title\nMetadata"), "\"Title\\nMetadata\"");
  EXPECT_EQ(FormatGnuplotHeading("A \"quote\""), "\"A \\\"quote\\\"\"");
}

////////////////////////////////////////////////////////////
/// @brief Long metadata wraps at field separators; width and font control the budget.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HeadingWrapAdaptsToAvailableWidth) {
  const std::string metadata =
      "Encoding: RotatedSurfaceCode(3) | Decoder: MWPM | Noise: Depolarizing[CircuitLevel(0)] | Circuit: Memory(AVG) | "
      "Simulator: StabilizerState | Noise Placement: After | Estimator: NIS";
  const auto heading = FormatGnuplotHeading("Logical Infidelity vs Channel Infidelity\n" + metadata);
  EXPECT_NE(heading.find("\\n"), std::string::npos);
  EXPECT_EQ(std::count(heading.begin(), heading.end(), '\\'), 2);
  for (const auto& field : {"Encoding:", "Decoder:", "Noise:", "Circuit:", "Simulator:", "After", "NIS"})
    EXPECT_NE(heading.find(field), std::string::npos);
  const auto narrow = FormatGnuplotHeading(metadata, "800,600", "Arial,32");
  const auto largeFont = FormatGnuplotHeading(metadata, "3240,1440", "Arial,80");
  EXPECT_GT(std::count(narrow.begin(), narrow.end(), '\\'), 1);
  EXPECT_GT(std::count(largeFont.begin(), largeFont.end(), '\\'), 1);
  EXPECT_EQ(FormatGnuplotHeading("Short", "bad", "bad"), "\"Short\"");
}

////////////////////////////////////////////////////////////
/// @brief Probability coverage must not hide low-k ideal strata or invent fidelity data.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, FaultCountRangeUsesFullMassOutsideRequestedInterval) {
  const std::vector<std::vector<double>> p{{0, 1, 2, 3, 4, 5}, {0.09, 0.10, 0.25, 0.25, 0.20, 0.11}};
  const auto range = ComputeSignificantFaultCountRange(p, {{0, 0}, {1, 0}}, {{0, 1}, {1, 1}}, 0.99);
  EXPECT_DOUBLE_EQ(range.first, -0.5);
  EXPECT_DOUBLE_EQ(range.second, 5.5);
  EXPECT_EQ(ComputeSignificantFaultCountRange(p, {}, {}, 0.99, "2:4"), range);
  const std::vector<std::vector<double>> rareZero{{0, 1, 2, 3}, {1e-8, 0.2, 0.5, 0.29999999}};
  EXPECT_DOUBLE_EQ(ComputeSignificantFaultCountRange(rareZero, {}, {}, 0.99).first, 0.5);
}

////////////////////////////////////////////////////////////
/// @brief Equal x-limits are padded while explicit singleton error bars override shading.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, SingletonRangesAndExplicitErrorBars) {
  PlotCommandConfig cfg;
  cfg.imageFilename = (testDir / "singleton.svg").string();
  cfg.plotExtension = "svg";
  cfg.xMin = cfg.xMax = .001;
  cfg.xLogScale = true;
  cfg.useErrorBarsForUncertainty = false;
  cfg.dataFileInfo.emplace_back("point.txt", "1:2:4:5", "singleton", "red", -1);
  cfg.dataSeriesStyles[0] = "yerrorbars";
  auto command = BuildGnuplotCommand(cfg);
  EXPECT_NE(command.find("set xrange [0.0005:0.002]"), std::string::npos);
  EXPECT_NE(command.find("with yerrorbars"), std::string::npos);
  cfg.xLogScale = false;
  EXPECT_NE(BuildGnuplotCommand(cfg).find("set xrange [0.00095:0.00105]"), std::string::npos);
  cfg.xMin = cfg.xMax = 0;
  EXPECT_NE(BuildGnuplotCommand(cfg).find("set xrange [-0.5:0.5]"), std::string::npos);
  cfg.xMin = .001;
  cfg.xMax = .01;
  EXPECT_NE(BuildGnuplotCommand(cfg).find("set xrange [0.001:0.01]"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Basic plot configuration retains its title and series.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandBasic) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Noise Level";
  config.dataFileInfo.push_back({"data.txt", "1:2", "Test Series", "#FF0000", -1});

  std::string command = BuildGnuplotCommand(config);

  // Should contain basic gnuplot commands
  EXPECT_TRUE(command.find("set terminal") != std::string::npos);
  EXPECT_TRUE(command.find("set output") != std::string::npos);
  EXPECT_TRUE(command.find("set xlabel") != std::string::npos);
  EXPECT_TRUE(command.find("set ylabel") != std::string::npos);
  EXPECT_TRUE(command.find("plot") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Dense legends get a separate bottom area; untitled bands do not count.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, DenseLegendPreservesPlotArea) {
  PlotCommandConfig config;
  config.plotExtension = "png";
  for (int i = 0; i < 30; ++i) {
    config.dataFileInfo.push_back({"data.txt", "1:2", "Series " + std::to_string(i), "red", 1});
  }
  const auto dense = BuildGnuplotCommand(config);
  EXPECT_NE(dense.find("size 3240,2188"), std::string::npos);
  EXPECT_NE(dense.find("set key outside bottom center horizontal columns 2"), std::string::npos);
  EXPECT_NE(dense.find("set lmargin at screen 0.08\nset rmargin at screen 0.92"), std::string::npos);
  for (auto& series : config.dataFileInfo)
    std::get<2>(series).clear();
  std::get<2>(config.dataFileInfo.front()) = "Estimate";
  const auto small = BuildGnuplotCommand(config);
  EXPECT_NE(small.find("size 3240,1440"), std::string::npos);
  EXPECT_NE(small.find("set key outside right"), std::string::npos);
  EXPECT_EQ(small.find("set lmargin at screen"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command log scales.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandLogScales) {
  PlotCommandConfig linearBoth;
  linearBoth.darkMode = TEST_PLOT_DARK_MODE;
  linearBoth.imageFilename = "test.png";
  linearBoth.independentVariable = "X";
  linearBoth.dependentVariable = "Y";
  linearBoth.xLogScale = false;
  linearBoth.yLogScale = false;
  linearBoth.dataFileInfo.push_back({"d.txt", "1:2", "S", "#000000", -1});
  const std::string cmdLinear = BuildGnuplotCommand(linearBoth);
  EXPECT_EQ(cmdLinear.find("set logscale x"), std::string::npos);
  EXPECT_EQ(cmdLinear.find("set logscale y"), std::string::npos);

  PlotCommandConfig logBoth = linearBoth;
  logBoth.xLogScale = true;
  logBoth.yLogScale = true;
  const std::string cmdLog = BuildGnuplotCommand(logBoth);
  EXPECT_NE(cmdLog.find("set logscale x"), std::string::npos);
  EXPECT_NE(cmdLog.find("set logscale y"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command uses decade labels for multi decade log x axis.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandUsesDecadeLabelsForMultiDecadeLogXAxis) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Channel Infidelity";
  config.dependentVariable = "Logical Infidelity";
  config.xLogScale = true;
  config.yLogScale = false;
  config.xMin = 1e-5;
  config.xMax = 1e-1;
  config.dataFileInfo.push_back({"data.txt", "1:2", "Series", "#FF0000", -1});

  const std::string command = BuildGnuplotCommand(config);

  EXPECT_NE(command.find("set xtics (\"1.0e-05\" 1e-05 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-04\" 0.0001 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-03\" 0.001 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-02\" 0.01 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-01\" 0.1 0"), std::string::npos);
  EXPECT_NE(command.find("\"\" 2e-05 1"), std::string::npos);
  EXPECT_NE(command.find("\"\" 0.02 1"), std::string::npos);
  EXPECT_EQ(command.find("\"2.0e-02\""), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command labels only range ends for single decade log x axis.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandLabelsOnlyRangeEndsForSingleDecadeLogXAxis) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Channel Infidelity";
  config.dependentVariable = "Logical Infidelity";
  config.xLogScale = true;
  config.yLogScale = false;
  config.xMin = 2e-2;
  config.xMax = 9e-2;
  config.dataFileInfo.push_back({"data.txt", "1:2", "Series", "#FF0000", -1});

  const std::string command = BuildGnuplotCommand(config);

  EXPECT_NE(command.find("set xtics (\"2.0e-02\" 0.02 0"), std::string::npos);
  EXPECT_NE(command.find("\"9.0e-02\" 0.09 0"), std::string::npos);
  EXPECT_NE(command.find("\"\" 0.03 0"), std::string::npos);
  EXPECT_NE(command.find("\"\" 0.021 1"), std::string::npos);
  EXPECT_NE(command.find("\"\" 0.029 1"), std::string::npos);
  EXPECT_EQ(command.find("\"3.0e-02\""), std::string::npos);
  EXPECT_EQ(command.find("\"8.0e-02\""), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command applies generated log tics to y axis.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandAppliesGeneratedLogTicsToYAxis) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Channel Infidelity";
  config.dependentVariable = "Logical Infidelity";
  config.xLogScale = false;
  config.yLogScale = true;
  config.yMin = 1e-4;
  config.yMax = 1e-2;
  config.dataFileInfo.push_back({"data.txt", "1:2", "Series", "#FF0000", -1});

  const std::string command = BuildGnuplotCommand(config);

  EXPECT_NE(command.find("set ytics (\"1.0e-04\" 0.0001 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-03\" 0.001 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-02\" 0.01 0"), std::string::npos);
  EXPECT_NE(command.find("\"\" 0.002 1"), std::string::npos);
  EXPECT_EQ(command.find("\"2.0e-03\""), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command applies generated log tics to y2 axis.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandAppliesGeneratedLogTicsToY2Axis) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Fault Count";
  config.dependentVariable = "Logical Infidelity";
  config.xLogScale = false;
  config.yLogScale = false;
  config.enableY2Axis = true;
  config.y2LogScale = true;
  config.y2Min = 1e-3;
  config.y2Max = 1e-1;
  config.dataFileInfo.push_back({"data.txt", "1:2", "Series", "#FF0000", -1});

  const std::string command = BuildGnuplotCommand(config);

  EXPECT_NE(command.find("set y2tics (\"1.0e-03\" 0.001 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-02\" 0.01 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-01\" 0.1 0"), std::string::npos);
  EXPECT_NE(command.find("\"\" 0.002 1"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command preserves explicit ticks on log axis.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandPreservesExplicitTicksOnLogAxis) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Channel Infidelity";
  config.dependentVariable = "Logical Infidelity";
  config.xLogScale = true;
  config.yLogScale = false;
  config.xMin = 1e-5;
  config.xMax = 1e-1;
  config.xTics = "(\"custom\" 0.01)";
  config.dataFileInfo.push_back({"data.txt", "1:2", "Series", "#FF0000", -1});

  const std::string command = BuildGnuplotCommand(config);

  EXPECT_NE(command.find("set xtics (\"custom\" 0.01)"), std::string::npos);
  EXPECT_EQ(command.find("set xtics (\"1.0e-05\""), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Tiny log-axis values remain distinct, bounded, and labeled across wide ranges.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, TinyProbabilityTicksRemainDistinctAndReadable) {
  std::vector<LogTic> ticks;
  AddLogTic(ticks, 1e-30, "low", 0, 1e-30, 1.0);
  AddLogTic(ticks, 1e-20, "middle", 0, 1e-30, 1.0);
  AddLogTic(ticks, 1e-30 * (1.0 + 1e-12), "duplicate", 0, 1e-30, 1.0);
  AddLogTic(ticks, 1e-31, "outside", 0, 1e-30, 1.0);
  ASSERT_EQ(ticks.size(), 2u);
  EXPECT_EQ(ticks[0].label, "low");
  EXPECT_EQ(ticks[1].label, "middle");

  PlotCommandConfig config;
  config.enableY2Axis = true;
  config.y2LogScale = true;
  config.y2Min = 1e-30;
  config.y2Max = 1.0;
  const std::string command = BuildGnuplotCommand(config);
  EXPECT_NE(command.find("\"1.0e-30\" 1e-30 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e-18\" 1e-18 0"), std::string::npos);
  EXPECT_NE(command.find("\"1.0e+00\" 1 0"), std::string::npos);
  EXPECT_EQ(command.find("\"1.0e-29\""), std::string::npos);
  EXPECT_NE(command.find("\"\" 1e-29 0"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build rejection ranges gnuplot command uses generated log ticks.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildRejectionRangesGnuplotCommandUsesGeneratedLogTicks) {
  const std::string command = BuildRejectionRangesGnuplotCommand(
      "plot.png",
      "data.txt",
      "Rejection Ranges",
      {{1, "Scheme"}},
      "png",
      "Worst-Case Channel Infidelity",
      2e-2,
      9e-2,
      TEST_PLOT_DARK_MODE);

  EXPECT_NE(command.find("set xtics (\"2.0e-02\" 0.02 0"), std::string::npos);
  EXPECT_NE(command.find("\"9.0e-02\" 0.09 0"), std::string::npos);
  EXPECT_NE(command.find("\"\" 0.03 0"), std::string::npos);
  EXPECT_EQ(command.find("\"3.0e-02\""), std::string::npos);
  EXPECT_NE(command.find("w points pt 7"), std::string::npos);
  EXPECT_NE(command.find("solid 0.8"), std::string::npos);
  EXPECT_EQ(command.find("A_{min}"), std::string::npos);
  EXPECT_EQ(command.find("$9, $10, $8"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify generated logarithmic ticks render to a nonempty file with the PNG signature.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandGeneratedLogTicsRenderWithGnuplot) {
  if (std::system("command -v gnuplot >/dev/null 2>&1") != 0) {
    GTEST_SKIP() << "gnuplot not found on PATH";
  }

  const std::filesystem::path dataFile = testDir / "log_tics_data.txt";
  const std::filesystem::path imageFile = testDir / "log_tics_smoke.png";
  std::ofstream data(dataFile);
  data << "0.02 0.01\n"
       << "0.09 0.02\n";
  data.close();

  PlotCommandConfig config;

  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = imageFile.string();
  config.independentVariable = "Channel Infidelity";
  config.dependentVariable = "Logical Infidelity";
  config.xLogScale = true;
  config.yLogScale = true;
  config.xMin = 2e-2;
  config.xMax = 9e-2;
  config.yMin = 1e-2;
  config.yMax = 2e-2;
  config.dataFileInfo.push_back({dataFile.string(), "1:2", "Series", "#FF0000", -1});

  ExecuteGnuplotCommand(BuildGnuplotCommand(config));

  ASSERT_TRUE(std::filesystem::exists(imageFile));
  ASSERT_GT(std::filesystem::file_size(imageFile), 8u);
  std::ifstream image(imageFile, std::ios::binary);
  std::string signature(8, '\0');
  image.read(signature.data(), 8);
  ASSERT_EQ(image.gcount(), 8);
  EXPECT_EQ(signature, std::string("\x89PNG\r\n\x1a\n", 8));
}

////////////////////////////////////////////////////////////
/// @brief BuildGnuplotCommand with box plots
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandWithBoxes) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Noise Level";
  config.dataFileInfo.push_back({"data.txt", "1:2", "Test Series", "#FF0000", -1});

  std::string command = BuildGnuplotCommand(config, true);

  // Should contain box plotting
  EXPECT_TRUE(command.find("with boxes") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief BuildGnuplotCommand with multiple series
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandMultipleSeries) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Noise Level";
  config.dataFileInfo.push_back({"data1.txt", "1:2", "Series 1", "#FF0000", -1});
  config.dataFileInfo.push_back({"data2.txt", "1:3", "Series 2", "#0000FF", 2});

  std::string command = BuildGnuplotCommand(config);

  // Should contain both data files
  EXPECT_TRUE(command.find("data1.txt") != std::string::npos);
  EXPECT_TRUE(command.find("data2.txt") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command preserves same color with different dash types.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandPreservesSameColorWithDifferentDashTypes) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Channel Infidelity";
  config.dependentVariable = "Logical Infidelity";
  config.dataFileInfo.push_back(
      {"statevector.txt", "1:2", "Noise: Depolarizing | Simulator: StateVector", "#FF0000", 1});
  config.dataFileInfo.push_back(
      {"densitymatrix.txt", "1:2", "Noise: Depolarizing | Simulator: DensityMatrix", "#FF0000", 2});

  const std::string command = BuildGnuplotCommand(config);

  EXPECT_NE(command.find("statevector.txt' using 1:2 with lines lw 2 lc rgb '#FF0000' dt 1"), std::string::npos);
  EXPECT_NE(command.find("densitymatrix.txt' using 1:2 with lines lw 2 lc rgb '#FF0000' dt 2"), std::string::npos);
  EXPECT_NE(command.find("Simulator: StateVector"), std::string::npos);
  EXPECT_NE(command.find("Simulator: DensityMatrix"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command linear reference is unlabeled and follows the neutral theme.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandLinearReferenceIsUnlabeledNeutralDashed) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Channel Infidelity";
  config.dependentVariable = "Logical Infidelity";
  config.displayLinearReference = true;
  config.dataFileInfo.push_back({"data.txt", "1:2", "Curve", "#FF0000", -1});

  const std::string command = BuildGnuplotCommand(config);

  EXPECT_NE(command.find("x with lines lw 2 lc rgb '#ffffff' dt 2 notitle"), std::string::npos);
  EXPECT_EQ(command.find("Linear Reference"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify build gnuplot command dual axis bars and error bars.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandDualAxisBarsAndErrorBars) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Fault Count";
  config.dependentVariable = "Logical Infidelity";
  config.xLogScale = true;
  config.yLogScale = false;
  config.enableY2Axis = true;
  config.y2Label = "Fault Probability";
  config.y2LogScale = true;
  config.barFillPattern = 3;
  config.dataFileInfo.push_back({"prob.txt", "1:2", "P(k)", "#666666", -1});
  config.dataSeriesStyles[0] = "boxes";
  config.dataSeriesAxes[0] = "x1y2";
  config.dataFileInfo.push_back({"exact.txt", "1:2:3:4", "Exact", "#FF0000", -1});
  config.dataSeriesStyles[1] = "yerrorbars";
  config.dataFileInfo.push_back({"fit.txt", "1:2", "Fit", "#0000FF", -1});
  config.dataSeriesStyles[2] = "lines";

  const std::string command = BuildGnuplotCommand(config);
  EXPECT_NE(command.find("set y2label 'Fault Probability'"), std::string::npos);
  EXPECT_NE(command.find("set logscale y2"), std::string::npos);
  EXPECT_NE(command.find("with boxes fs transparent pattern 3"), std::string::npos);
  EXPECT_NE(command.find("axes x1y2"), std::string::npos);
  EXPECT_NE(command.find("with yerrorbars"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Gnuplot execution produces a nonempty PNG artifact.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ExecuteGnuplotCommand) {
  // Test with a simple gnuplot command that should not fail.
  // Use a file terminal to avoid dumping ASCII plot text to test stdout.
  std::filesystem::path outFile = testDir / "gnuplot_smoke.png";
  std::string command = "set terminal pngcairo background rgb 'black'\n" + TestGnuplotTheme() + "set output '" +
      outFile.string() +
      "'\n"
      "plot sin(x)\n";

  ASSERT_NO_THROW(ExecuteGnuplotCommand(command));
  ASSERT_TRUE(std::filesystem::exists(outFile));
  EXPECT_GT(std::filesystem::file_size(outFile), 100u);
}

////////////////////////////////////////////////////////////
/// @brief Shared sessions preserve standalone pixels across themes, axes, labels and legends.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, SharedGnuplotSessionsPreserveStandaloneOutputs) {
  const auto dataPath = testDir / "session_data.txt";
  {
    std::ofstream data(dataPath);
    data << "1 0.2 0.1 0.3\n2 0.4 0.3 0.5\n3 0.6 0.5 0.7\n";
  }
  std::vector<std::string> sessions(2);
  std::vector<std::string> standaloneBytes;
  for (int index = 0; index < 8; ++index) {
    PlotCommandConfig cfg;
    cfg.plotSize = "640,480";
    cfg.plotFont = "Arial,12";
    cfg.keyFont = "Arial,10";
    cfg.imageFilename = (testDir / ("session_" + std::to_string(index) + ".png")).string();
    cfg.darkMode = (index % 2 == 0);
    cfg.xLogScale = cfg.yLogScale = (index % 3 == 0);
    cfg.enableY2Axis = (index % 2 == 0);
    cfg.y2LogScale = cfg.enableY2Axis;
    cfg.useErrorBarsForUncertainty = (index % 2 != 0);
    cfg.dataFileInfo = {
        {dataPath.string(), cfg.useErrorBarsForUncertainty ? "1:2:3:4" : "1:3:4", "", "#FF0000", -1},
        {dataPath.string(), "1:2", "Curve", "#FF0000", 1}};
    if (cfg.enableY2Axis) {
      cfg.dataSeriesStyles[1] = "boxes";
      cfg.dataSeriesAxes[1] = "x1y2";
    }
    if (index == 0) {
      for (int entry = 0; entry < 13; ++entry) {
        cfg.dataFileInfo.emplace_back(dataPath.string(), "1:2", "Extra " + std::to_string(entry), "#0000FF", 1);
      }
    }
    const auto command = BuildGnuplotCommand(cfg);
    const std::string prefix = "unset output\nreset session\n";
    const std::string suffix = "unset output\n";
    ASSERT_TRUE(command.starts_with(prefix));
    ASSERT_TRUE(command.ends_with(suffix));
    // Reproduce the previous one-process-per-plot path without session guards.
    ASSERT_NO_THROW(
        ExecuteGnuplotCommand(command.substr(prefix.size(), command.size() - prefix.size() - suffix.size())));
    std::ifstream image(cfg.imageFilename, std::ios::binary);
    standaloneBytes.emplace_back(std::istreambuf_iterator<char>(image), std::istreambuf_iterator<char>());
    ASSERT_GT(standaloneBytes.back().size(), 100u);
    sessions[index / 4] += command;
  }
  // Deliberately dirty each session before its first plot.
  for (auto& session : sessions)
    session = "set label 99 'MUST NOT LEAK' at screen 0.5,0.5\nset lmargin 30\n" + session;
  ASSERT_NO_THROW(ExecuteGnuplotCommands(sessions));
  for (int index = 0; index < 8; ++index) {
    std::ifstream image(testDir / ("session_" + std::to_string(index) + ".png"), std::ios::binary);
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>(image), {}), standaloneBytes[index]) << index;
  }
}

////////////////////////////////////////////////////////////
/// @brief Sequential and parallel rendering preserve every independent output and its bytes.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RenderQueuePreservesSequentialOutputs) {
  for (const bool parallel : {false, true}) {
    EXPECT_NO_THROW(ExecuteGnuplotCommands({}));
    std::vector<std::string> commands;
    for (int index = 0; index < 8; ++index) {
      const auto path = testDir / ((parallel ? "parallel" : "serial") + std::to_string(index) + ".png");
      commands.push_back(
          "set terminal pngcairo size 320,240 background rgb 'black'\n" + TestGnuplotTheme() + "set output '" +
          path.string() + "'\nplot sin(x)+" + std::to_string(index) + "\n");
    }
    if (parallel) {
      ASSERT_NO_THROW(ExecuteGnuplotCommands(commands));
    } else {
      for (const auto& command : commands)
        ASSERT_NO_THROW(ExecuteGnuplotCommand(command));
    }
  }
  for (int index = 0; index < 8; ++index) {
    std::ifstream serial(testDir / ("serial" + std::to_string(index) + ".png"), std::ios::binary);
    std::ifstream parallel(testDir / ("parallel" + std::to_string(index) + ".png"), std::ios::binary);
    const std::string expected{std::istreambuf_iterator<char>(serial), {}};
    const std::string actual{std::istreambuf_iterator<char>(parallel), {}};
    ASSERT_GT(expected.size(), 100u);
    EXPECT_EQ(actual, expected);
  }
}

////////////////////////////////////////////////////////////
/// @brief Renderer failures are reported after the other independent jobs have completed.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RenderQueueReportsFailuresAfterJoining) {
  EXPECT_THROW(ExecuteGnuplotCommand("undefined_faultsim_command\n"), std::runtime_error);
  const auto path = testDir / "completed_parallel.png";
  const std::vector<std::string> commands{
      "undefined_faultsim_command\n",
      "set terminal pngcairo background rgb 'black'\n" + TestGnuplotTheme() + "set output '" + path.string() +
          "'\nplot x\n"};
  EXPECT_THROW(ExecuteGnuplotCommands(commands), std::runtime_error);
  ASSERT_TRUE(std::filesystem::exists(path));
  EXPECT_GT(std::filesystem::file_size(path), 100u);
}

////////////////////////////////////////////////////////////
/// @brief Fault-count preparation closes data files without rendering; queued scripts produce both plots.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, FaultCountPreparationDefersRendering) {
  ApplyTestPathRedirects();
  const auto configPath = testDir / "prepare.ini";
  {
    std::ofstream config(configPath);
    config << "[CodeInit]\nCircuitLayouts = Memory(+Z)\nEncodings = None\n"
           << "Noises = Depolarizing\nDecoders = Native\nSimulators = StabilizerState\n"
           << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
           << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
           << "MinPhysicalMetric = 1e-3\nMaxPhysicalMetric = 1e-3\nResolution = 1\n"
           << "[DataProcessing]\nDarkMode = True\nSweepFactors = FaultCount\nConfidenceLevel = 95\nEstimator = NIS\n"
           << "Simulate = False\nCollate = False\nVisualize = False\n"
           << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
           << "DataDirectory = " << GetTestDataPath().string() << '\n'
           << "LogsDirectory = " << GetTestLoggingPath().string() << '\n';
  }
  const std::string filename = configPath.string();
  const char* argv[] = {"FaultSim", filename.c_str()};
  const Configurator config(2, const_cast<char**>(argv));
  const std::vector<std::vector<double>> probabilities{{0, 1, 2}, {0.7, 0.2, 0.1}};
  const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exact{
      {"NIS", {{"Memory(+Z)", {{0, 1, 2}, {1, 0.5, 0.2}, {0, 0.01, 0.02}, {1, 0.3, 0.1}, {1, 0.7, 0.3}}}}}};
  // This preparation-only fixture explicitly has no fitted series to load.
  decltype(exact) noFit{{"NIS", {}}};
  const auto commands = PrepareFaultCountPlotsForTarget(
      config,
      "Memory(+Z)",
      "None",
      "Depolarizing",
      "Native",
      testDir,
      "expectation",
      "variance",
      probabilities,
      {},
      exact,
      noFit,
      {"Memory(+Z)"},
      "NIS",
      1e-3,
      0.99,
      "0:2",
      1e-12);
  ASSERT_EQ(commands.size(), 2u);
  EXPECT_NE(commands[0].find("fc rgb '#FF0000'"), std::string::npos);
  EXPECT_NE(commands[0].find("lc rgb '#FF0000'"), std::string::npos);
  EXPECT_EQ(commands[0].find("#0000FF"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(testDir / "expectation.png"));
  EXPECT_FALSE(std::filesystem::exists(testDir / "variance.png"));
  std::size_t dataFiles = 0;
  for (const auto& entry : std::filesystem::directory_iterator(testDir)) {
    if (entry.path().extension() == ".txt") {
      std::ifstream data(entry.path());
      const std::string contents{std::istreambuf_iterator<char>(data), {}};
      EXPECT_FALSE(contents.empty());
      ++dataFiles;
    }
  }
  EXPECT_EQ(dataFiles, 2u);  // Probability table and one shared exact table.
  EXPECT_NE(commands[0].find("_Exact.txt' using 1:2:4:5"), std::string::npos);
  EXPECT_NE(commands[1].find("_Exact.txt' using 1:3"), std::string::npos);
  ASSERT_NO_THROW(ExecuteGnuplotCommands(commands));
  ASSERT_TRUE(std::filesystem::exists(testDir / "expectation.png"));
  ASSERT_TRUE(std::filesystem::exists(testDir / "variance.png"));
  EXPECT_GT(std::filesystem::file_size(testDir / "expectation.png"), 100u);
  EXPECT_GT(std::filesystem::file_size(testDir / "variance.png"), 100u);
}

////////////////////////////////////////////////////////////
/// @brief Visible fits retain fractional samples, clip-crossing segments and missing-data gaps.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotRangePreservesSegmentsAndGaps) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::vector<double>> series{{0, 1, 2, 2.5, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, nan, 7, 8}};
  const auto cropped = FilterPlotRange(series, 2.2, 3.2);
  EXPECT_EQ(cropped[0], (std::vector<double>{2, 2.5, 3, 4, 5}));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(cropped[1].back()), std::bit_cast<std::uint64_t>(nan));
  EXPECT_EQ(FilterPlotRange({{0, 10}, {1, 2}}, 4, 6)[0], (std::vector<double>{0, 10}));
  EXPECT_TRUE(FilterPlotRange({{0, 1}, {1, 2}}, 4, 6)[0].empty());
  EXPECT_EQ(FilterPlotRange({{2}, {1}}, 2, 2)[0], (std::vector<double>{2}));
  EXPECT_THROW(FilterPlotRange({{1, 2}, {1}}, 0, 3), std::invalid_argument);
  EXPECT_THROW(FilterPlotRange(series, 3, 2), std::invalid_argument);
  EXPECT_TRUE(FilterPlotRange({}, 0, 3).empty());
}

////////////////////////////////////////////////////////////
/// @brief Cropping and local staging preserve visible curve/band pixels, including clipped segments.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotRangeAndScratchPreservePixels) {
  const auto original = testDir / "full.txt";
  const auto trimmed = testDir / "trimmed.txt";
  const std::vector<std::vector<double>> data{
      {0, 1, 2, 2.5, 3, 4, 5, 6},
      {0, .2, .5, .4, .9, .6, .5, .7},
      {0, .1, .4, .3, .8, .5, .4, .6},
      {.1, .3, .6, .5, 1, .7, .6, .8}};
  WriteData(original, data);
  WriteData(trimmed, FilterPlotRange(data, 2.2, 3.2));
  PlotCommandConfig cfg;
  cfg.xMin = 2.2;
  cfg.xMax = 3.2;
  cfg.yMin = 0;
  cfg.yMax = 1;
  cfg.plotExtension = "png";
  cfg.imageFilename = (testDir / "original.png").string();
  cfg.dataFileInfo = {{original.string(), "1:3:4", "", "red", -1}, {original.string(), "1:2", "curve", "red", 1}};
  cfg.dataSeriesStyles[0] = "filledcurves";
  ExecuteGnuplotCommand(BuildGnuplotCommand(cfg));
  cfg.imageFilename = (testDir / "cropped.png").string();
  for (auto& term : cfg.dataFileInfo)
    std::get<0>(term) = trimmed.string();
  ExecuteGnuplotCommands({BuildGnuplotCommand(cfg)});
  const auto read = [](const auto& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  EXPECT_EQ(read(testDir / "original.png"), read(testDir / "cropped.png"));
  EXPECT_FALSE(std::filesystem::exists(testDir / "cropped.png.part"));
}

////////////////////////////////////////////////////////////
/// @brief color conversion round-trip
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ColorConversionRoundTrip) {
  // Test RGB -> HEX -> RGB round trip
  std::tuple<int, int, int> original{123, 45, 67};
  std::string hex = RGBtoHEX(original);
  auto converted = HEXtoRGB(hex);

  EXPECT_EQ(std::get<0>(converted), std::get<0>(original));
  EXPECT_EQ(std::get<1>(converted), std::get<1>(original));
  EXPECT_EQ(std::get<2>(converted), std::get<2>(original));
}

////////////////////////////////////////////////////////////
/// @brief HSV Conversion Round Trip
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVConversionRoundTrip) {
  // Test RGB -> HSV -> RGB round trip (with some tolerance for rounding)
  std::tuple<int, int, int> original{123, 45, 67};
  auto hsv = RGBtoHSV(original);
  auto converted = HSVtoRGB(hsv);

  // Allow for small rounding differences
  EXPECT_NEAR(std::get<0>(converted), std::get<0>(original), 1);
  EXPECT_NEAR(std::get<1>(converted), std::get<1>(original), 1);
  EXPECT_NEAR(std::get<2>(converted), std::get<2>(original), 1);
}

////////////////////////////////////////////////////////////
/// @brief edge cases for color functions
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ColorEdgeCases) {
  // Test with edge case RGB values
  auto hsv = RGBtoHSV({0, 0, 0});
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);  // Saturation should be 0 for black
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 0.0);  // Value should be 0 for black

  hsv = RGBtoHSV({255, 255, 255});
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);  // Saturation should be 0 for white
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);  // Value should be 1 for white
}

////////////////////////////////////////////////////////////
/// @brief Verify compute significant fault count range zero variance exclusion.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, AutomaticFaultCountRangeRetainsZeroVarianceStrata) {
  const std::vector<std::vector<double>> probabilitySeries = {{0.0, 1.0, 2.0, 3.0}, {0.4, 0.3, 0.2, 0.1}};
  const std::unordered_map<std::size_t, double> varianceByFaultCount = {{0, 0.0}, {1, 0.0}};

  const auto range = ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "");

  EXPECT_DOUBLE_EQ(range.first, -0.5);
  EXPECT_DOUBLE_EQ(range.second, 3.5);
}

////////////////////////////////////////////////////////////
/// @brief Verify can aggregate fault count across components requires matching grids.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, CanAggregateFaultCountAcrossComponentsRequiresMatchingGrids) {
  FaultCountData a;
  a.exact = {{0, 1, 2}, {1, 0.8, 0.5}, {0, 0.01, 0.01}, {1, 0.7, 0.4}, {1, 0.9, 0.6}, {100, 100, 100}};
  a.fit = {{0, 1, 2}, {1, 0.8, 0.5}, {0, 0.01, 0.01}, {1, 0.7, 0.4}, {1, 0.9, 0.6}};
  a.probability = {{0, 1, 2}, {0.8, 0.15, 0.05}};
  auto b = a;
  EXPECT_TRUE(CanAggregateFaultCountAcrossComponents({a, b}));
  b.exact[0] = {0, 1, 3};
  EXPECT_FALSE(CanAggregateFaultCountAcrossComponents({a, b}));
  b = a;
  b.probability[1] = {0.7, 0.25, 0.05};
  EXPECT_FALSE(CanAggregateFaultCountAcrossComponents({a, b}));
  b = a;
  b.exact[0].clear();
  EXPECT_FALSE(CanAggregateFaultCountAcrossComponents({a, b}));
  a.conditional = true;
  a.acceptance = {{0, 1, 2}, {0.8, 0.15, 0.05}, {1, 0.7, 0.4}};
  b = a;
  EXPECT_TRUE(CanAggregateFaultCountAcrossComponents({a, b}));
  b.acceptance[2][1] = 0.6;
  EXPECT_FALSE(CanAggregateFaultCountAcrossComponents({a, b}));
}

////////////////////////////////////////////////////////////
/// @brief Verify aggregate composite fault count maps keeps memory worst fault count output in fidelity space.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, AggregateCompositeFaultCountMapsKeepsMemoryWorstFaultCountOutputInFidelitySpace) {
  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> fitByEstimator;

  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  std::vector<std::vector<double>> referenceComponentSeries;
  std::string referenceComponentConfig;
  for (std::size_t inputStateIndex = 0; inputStateIndex < states.size(); ++inputStateIndex) {
    for (std::size_t projectionStateIndex = 0; projectionStateIndex < states.size(); ++projectionStateIndex) {
      const auto& inputState = states[inputStateIndex];
      const auto& projectionState = states[projectionStateIndex];
      const std::string componentConfig =
          "Memory(" + Memory::NormalizeArgumentFormat(inputState + "|" + projectionState) + ")";
      const bool zDiagonal =
          ((inputStateIndex == 4 && projectionStateIndex == 4) || (inputStateIndex == 5 && projectionStateIndex == 5));
      const std::vector<double> fidelity = {zDiagonal ? 0.0 : 1.0};
      const std::vector<double> lowerCI = {zDiagonal ? 0.0 : 0.99};
      const std::vector<double> upperCI = {zDiagonal ? 0.01 : 1.0};
      const double variance = ((inputStateIndex == projectionStateIndex) ? 0.01 : 0.001);
      fitByEstimator["NIS"][componentConfig] = {{0.0}, fidelity, {variance}, lowerCI, upperCI};
      if (referenceComponentConfig.empty()) {
        referenceComponentConfig = componentConfig;
        referenceComponentSeries = fitByEstimator["NIS"][componentConfig];
      }
    }
  }

  AggregateCompositeFaultCountMaps("Memory(WRST)", {"NIS"}, 95.0, exactByEstimator, fitByEstimator);

  ASSERT_TRUE(fitByEstimator.contains("NIS"));
  ASSERT_TRUE(fitByEstimator.at("NIS").contains("Memory(WRST)"));
  const auto& aggregated = fitByEstimator.at("NIS").at("Memory(WRST)");
  ASSERT_GE(aggregated.size(), 5u);
  ASSERT_EQ(aggregated[0].size(), 1u);
  for (std::size_t index = 0; index < aggregated[0].size(); ++index) {
    EXPECT_DOUBLE_EQ(aggregated[0][index], 0.0);
    EXPECT_LE(aggregated[3][index], aggregated[1][index] + 1e-12);
    EXPECT_GE(aggregated[4][index], aggregated[1][index] - 1e-12);
    EXPECT_GE(aggregated[1][index], 0.0);
    EXPECT_LE(aggregated[1][index], 1.0);
  }
  ExpectSeriesNear(fitByEstimator.at("NIS").at(referenceComponentConfig), referenceComponentSeries);
}

////////////////////////////////////////////////////////////
/// @brief Verify aggregate composite fault count maps does not complement non worst memory.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, AggregateCompositeFaultCountMapsDoesNotComplementNonWorstMemory) {
  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> fitByEstimator;
  exactByEstimator["NIS"]["Memory(+X)"] = {{0.0, 2.0}, {0.90, 0.70}, {1e-6, 1e-6}, {0.89, 0.69}, {0.91, 0.71}};
  exactByEstimator["NIS"]["Memory(-X)"] = {{0.0, 2.0}, {0.80, 0.60}, {1e-6, 1e-6}, {0.79, 0.59}, {0.81, 0.61}};

  AggregateCompositeFaultCountMaps("Memory(AVG)", {"NIS"}, 95.0, exactByEstimator, fitByEstimator);

  ASSERT_TRUE(exactByEstimator.at("NIS").contains("Memory(AVG)"));
  const auto& aggregated = exactByEstimator.at("NIS").at("Memory(AVG)");
  ASSERT_GE(aggregated.size(), 5u);
  ASSERT_EQ(aggregated[1].size(), 2u);
  EXPECT_NEAR(aggregated[1][0], 0.85, 1e-12);
  EXPECT_NEAR(aggregated[1][1], 0.65, 1e-12);
  EXPECT_NEAR(exactByEstimator.at("NIS").at("Memory(+X)")[1][0], 0.90, 1e-12);
  EXPECT_NEAR(exactByEstimator.at("NIS").at("Memory(-X)")[1][0], 0.80, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Verify build fault count trial count labels aggregates overlapping components.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, TrialCountLabelsAverageOverlappingComponentCounts) {
  const std::vector<std::vector<double>> componentA = {
      {0.0, 1.0, 2.0}, {1.0, 0.5, 0.1}, {0.0, 0.01, 0.02}, {1.0, 0.4, 0.05}, {1.0, 0.6, 0.15}, {0.0, 100.0, 200.0}};
  const std::vector<std::vector<double>> componentB = {
      {1.0, 2.0}, {0.5, 0.1}, {0.01, 0.02}, {0.4, 0.05}, {0.6, 0.15}, {80.0, 240.0}};

  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
  exactByEstimator["NIS"]["CircuitA"] = componentA;
  exactByEstimator["NIS"]["CircuitB"] = componentB;

  const auto labels = BuildFaultCountTrialCountLabels(exactByEstimator, "NIS", {"CircuitA", "CircuitB"}, -0.5, 2.5);

  ASSERT_EQ(labels.size(), 2u);
  EXPECT_EQ(labels[0].first, 1);
  EXPECT_EQ(labels[0].second, "90");
  EXPECT_EQ(labels[1].first, 2);
  EXPECT_EQ(labels[1].second, "220");
  const auto clippedLabels =
      BuildFaultCountTrialCountLabels(exactByEstimator, "NIS", {"CircuitA", "CircuitB"}, -0.5, 1.5);
  ASSERT_EQ(clippedLabels.size(), 1u);
  EXPECT_EQ(clippedLabels[0].first, 1u);
}

////////////////////////////////////////////////////////////
/// @brief Verify build fault count trial count labels skips zero trial strata.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildFaultCountTrialCountLabelsSkipsZeroTrialStrata) {
  const std::vector<std::vector<double>> collated = {
      {0.0, 1.0}, {1.0, 0.5}, {0.0, 0.01}, {1.0, 0.4}, {1.0, 0.6}, {0.0, 100.0}};
  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
  exactByEstimator["NIS"]["CircuitA"] = collated;

  const auto labels = BuildFaultCountTrialCountLabels(exactByEstimator, "NIS", {"CircuitA"}, -0.5, 1.5);

  ASSERT_EQ(labels.size(), 1u);
  EXPECT_EQ(labels[0].first, 1);
  EXPECT_EQ(labels[0].second, "100");
}

////////////////////////////////////////////////////////////
/// @brief Verify sort and filter probability series for fault count bars.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, SortAndFilterProbabilitySeriesForFaultCountBars) {
  const std::vector<std::vector<double>> unsortedSeries = {{1.0, 2.0, 0.0, 3.0}, {0.2, 0.3, 0.4, 0.1}};

  const auto sortedSeries = SortProbabilitySeriesByFaultCount(unsortedSeries);
  ASSERT_EQ(sortedSeries.size(), 2u);
  ASSERT_EQ(sortedSeries[0].size(), 4u);
  EXPECT_DOUBLE_EQ(sortedSeries[0][0], 0.0);
  EXPECT_DOUBLE_EQ(sortedSeries[0][1], 1.0);
  EXPECT_DOUBLE_EQ(sortedSeries[0][2], 2.0);
  EXPECT_DOUBLE_EQ(sortedSeries[0][3], 3.0);
  EXPECT_DOUBLE_EQ(sortedSeries[1][0], 0.4);
  EXPECT_DOUBLE_EQ(sortedSeries[1][1], 0.2);
  EXPECT_DOUBLE_EQ(sortedSeries[1][2], 0.3);
  EXPECT_DOUBLE_EQ(sortedSeries[1][3], 0.1);

  const auto filteredSeries = FilterProbabilitySeriesToXRange(sortedSeries, -0.5, 2.5);
  ASSERT_EQ(filteredSeries.size(), 2u);
  ASSERT_EQ(filteredSeries[0].size(), 3u);
  EXPECT_DOUBLE_EQ(filteredSeries[0][0], 0.0);
  EXPECT_DOUBLE_EQ(filteredSeries[0][1], 1.0);
  EXPECT_DOUBLE_EQ(filteredSeries[0][2], 2.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify compute significant fault count range fixed top k and threshold.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ComputeSignificantFaultCountRangeFixedTopKAndThreshold) {
  const std::vector<std::vector<double>> probabilitySeries = {{0.0, 1.0, 2.0, 3.0, 4.0}, {0.5, 0.2, 0.15, 0.1, 0.05}};
  const std::unordered_map<std::size_t, double> varianceByFaultCount = {{0, 0.0}, {1, 0.0}};

  const auto autoRange = ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "");
  EXPECT_DOUBLE_EQ(autoRange.first, -0.5);
  EXPECT_DOUBLE_EQ(autoRange.second, 4.5);

  const auto fixedRange = ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "2:5");
  EXPECT_DOUBLE_EQ(fixedRange.first, -0.5);
  EXPECT_DOUBLE_EQ(fixedRange.second, 5.5);

  const auto topKRange = ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "2");
  EXPECT_DOUBLE_EQ(topKRange.first, -0.5);
  EXPECT_DOUBLE_EQ(topKRange.second, 1.5);

  const std::vector<std::vector<double>> thresholdProbabilitySeries = {
      {0.0, 1.0, 2.0, 3.0, 4.0}, {0.6, 1e-3, 1e-5, 2e-4, 1e-4}};
  const auto thresholdRange = ComputeSignificantFaultCountRange(thresholdProbabilitySeries, {}, {}, 0.99, "1e-4");
  EXPECT_DOUBLE_EQ(thresholdRange.first, -0.5);
  EXPECT_DOUBLE_EQ(thresholdRange.second, 3.5);

  EXPECT_THROW(
      ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "8:2"),
      std::invalid_argument);
  EXPECT_THROW(
      ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "0"), std::invalid_argument);
  EXPECT_THROW(
      ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "-1"),
      std::invalid_argument);
  EXPECT_THROW(
      ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "2.0"),
      std::invalid_argument);
  EXPECT_THROW(
      ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "not-number"),
      std::invalid_argument);
  EXPECT_THROW(
      ComputeSignificantFaultCountRange(thresholdProbabilitySeries, {}, {}, 0.99, "0.9"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Neutral colors adapt without modifying chromatic colors or light-mode input.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ThemeColorsPreserveChromaticSeries) {
  EXPECT_EQ(ThemePlotColor("black", true), "white");
  EXPECT_EQ(ThemePlotColor("white", true), "black");
  EXPECT_EQ(ThemePlotColor("#202020", true), "#dfdfdf");
  for (const auto& color : COLORS) {
    EXPECT_EQ(ThemePlotColor(color, true), color);
    EXPECT_EQ(ThemePlotColor(color, false), color);
  }
  EXPECT_EQ(ThemePlotColor("#202020", false), "#202020");
}

////////////////////////////////////////////////////////////
/// @brief Themes preserve input data and plot styles across repeated PNG, SVG, and PDF exports.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, DarkAndLightPlotsRenderWithoutThemeLeakage) {
  ApplyTestPathRedirects();
  const auto directory = std::filesystem::absolute(GetTestResultsPath() / "DarkMode");
  std::filesystem::create_directories(directory);
  const auto dataFile = directory / "curve.txt";
  const std::string values = "1 0.2 0.1 0.3\n2 0.4 0.3 0.5\n3 0.6 0.5 0.7\n";
  {
    std::ofstream data(dataFile);
    data << values;
  }
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.xLogScale = config.yLogScale = false;
  config.plotFont = "Arial,14";
  config.keyFont = "Arial,12";
  config.independentVariable = "Fault Count";
  config.displayLinearReference = true;
  config.dataFileInfo = {
      {dataFile.string(), "1:3:4", "", "#FF0000", -1},
      {dataFile.string(), "1:2", "Measured", "#FF0000", -1},
      {dataFile.string(), "1:2", "Probability", "#666666", -1}};
  config.dataSeriesStyles[2] = "boxes";
  const auto originalSeries = config.dataFileInfo;
  for (const auto* extension : {"png", "svg", "pdf"}) {
    config.plotExtension = extension;
    config.plotSize = ((config.plotExtension == "pdf") ? "8in,5in" : "960,600");
    std::string firstDark;
    for (const bool dark : {true, false, true}) {
      config.darkMode = dark;
      config.imageFilename = (directory / ((dark ? "dark." : "light.") + config.plotExtension)).string();
      const auto command = BuildGnuplotCommand(config);
      EXPECT_NE(command.find(dark ? "background rgb 'black'" : "background rgb 'white'"), std::string::npos);
      EXPECT_NE(command.find(dark ? "set border lc rgb 'white'" : "set border lc rgb 'black'"), std::string::npos);
      EXPECT_NE(command.find(dark ? "box lc rgb 'white'" : "box lc rgb 'black'"), std::string::npos);
      EXPECT_NE(command.find("filledcurves fs transparent solid 0.2 fc rgb '#FF0000'"), std::string::npos);
      EXPECT_NE(command.find("with lines lw 2 lc rgb '#FF0000'"), std::string::npos);
      EXPECT_NE(command.find("with boxes"), std::string::npos);
      if (dark) {
        if (firstDark.empty())
          firstDark = command;
        else
          EXPECT_EQ(command, firstDark);
      }
      {
        std::ofstream script(config.imageFilename + ".gnuplot");
        script << command;
      }
      ASSERT_NO_THROW(ExecuteGnuplotCommand(command));
      EXPECT_GT(std::filesystem::file_size(config.imageFilename), 100U);
    }
  }
  EXPECT_EQ(config.dataFileInfo, originalSeries);
  std::ifstream data(dataFile);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(data), {}), values);
}

////////////////////////////////////////////////////////////
/// @brief Rejection diagrams retain identical interval expressions in either theme.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RejectionRangeThemesPreserveIntervals) {
  const auto light = BuildRejectionRangesGnuplotCommand(
      "r.png", "r.txt", "Ranges", {{1, "Scheme"}}, "png", "Channel Infidelity", 0.001, 0.01, false);
  const auto dark = BuildRejectionRangesGnuplotCommand(
      "r.png", "r.txt", "Ranges", {{1, "Scheme"}}, "png", "Channel Infidelity", 0.001, 0.01, true);
  EXPECT_NE(dark.find("background rgb 'black'"), std::string::npos);
  EXPECT_NE(light.find("background rgb 'white'"), std::string::npos);
  const auto begin = light.find("plot ");
  const auto end = light.find("'' u 1:2");
  EXPECT_EQ(light.substr(begin, end - begin), dark.substr(dark.find("plot "), end - begin));
}
