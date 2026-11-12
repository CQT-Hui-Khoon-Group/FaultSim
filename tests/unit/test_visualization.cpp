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
#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <iterator>
#include <set>
#include <test_paths.hpp>
#include <unordered_set>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for results that equal their expected value up to floating-point rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Largest hue difference, in degrees, between colors that count as one hue after 8-bit red-green-blue
///        (RGB) rounding.
////////////////////////////////////////////////////////////
constexpr double HUE_TOLERANCE_DEGREES = 1.0;

////////////////////////////////////////////////////////////
/// @brief Largest difference, in 8-bit RGB units, after a lossy color-space round trip.
////////////////////////////////////////////////////////////
constexpr int RGB_ROUND_TRIP_TOLERANCE = 1;

////////////////////////////////////////////////////////////
/// @class VisualizationTest
/// @brief Test fixture for Visualization tests
///
/// Provides an isolated temporary directory for generated scripts and plot outputs.
////////////////////////////////////////////////////////////
class VisualizationTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimVisualizationTest";
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes the temporary directory and generated artifacts.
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
  for (auto& writer : writers) {
    EXPECT_NO_THROW(writer.get());
  }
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
/// @brief Asserts equal column/row sizes and compares every numeric cell within tolerance.
///
/// @param actual Observed column-major series.
/// @param expected Expected column-major series.
/// @param tolerance Comparison tolerance.
////////////////////////////////////////////////////////////
static void ExpectSeriesNear(
    const std::vector<std::vector<double>>& actual,
    const std::vector<std::vector<double>>& expected,
    double tolerance = ROUNDING_TOLERANCE) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t column = 0; column < expected.size(); ++column) {
    ASSERT_EQ(actual[column].size(), expected[column].size());
    for (std::size_t row = 0; row < expected[column].size(); ++row) {
      EXPECT_NEAR(actual[column][row], expected[column][row], tolerance) << "column=" << column << " row=" << row;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Plot data parse with signs, exponents and non-finite words in any locale, and malformed or out-of-range
///        numbers and ragged rows throw.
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
    for (std::size_t col = 0; col < columns.size(); ++col) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(actual[col][row]), std::bit_cast<std::uint64_t>(columns[col][row]));
    }
  }
  EXPECT_FALSE(std::getline(input, line));
  EXPECT_THROW(WriteData(file, {{1, 2}, {3}}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief The plot-extension map sends png, pdf and svg to the pngcairo, pdfcairo and svg terminals and holds no
///        other extension.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotExtensions) {
  EXPECT_EQ(PLOT_EXTENSIONS.at("png"), "pngcairo");
  EXPECT_EQ(PLOT_EXTENSIONS.at("pdf"), "pdfcairo");
  EXPECT_EQ(PLOT_EXTENSIONS.at("svg"), "svg");

  EXPECT_EQ(PLOT_EXTENSIONS.size(), 3);
}

////////////////////////////////////////////////////////////
/// @brief The series palette holds its nine colors in their fixed order.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, Colors) {
  EXPECT_EQ(COLORS.size(), 9);
  EXPECT_EQ(COLORS[0], "#FF0000");
  EXPECT_EQ(COLORS[1], "#0000FF");
  EXPECT_EQ(COLORS[2], "#FFA500");
  EXPECT_EQ(COLORS[3], "#FF00FF");
  EXPECT_EQ(COLORS[4], "#00FFFF");
  EXPECT_EQ(COLORS[5], "#00FFA5");
  EXPECT_EQ(COLORS[6], "#A500FF");
  EXPECT_EQ(COLORS[7], "#00FF00");
  EXPECT_EQ(COLORS[8], "#00A5FF");
}

////////////////////////////////////////////////////////////
/// @brief The dash-type list holds the six GNUplot dash types 1 to 6 in order.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, DashTypes) {
  EXPECT_EQ(DASH_TYPES.size(), 6);
  for (std::size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(DASH_TYPES[i], i + 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief A default plot configuration selects Portable Network Graphics (PNG) at 3240x1440 in Arial with logarithmic
///        axes, no second axis and no data files, and leaves its axis ranges unset.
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
  EXPECT_FALSE(config.xMin == 0.0);
  EXPECT_FALSE(config.xMax == 0.0);
  EXPECT_FALSE(config.yMin == 0.0);
  EXPECT_FALSE(config.yMax == 0.0);
  EXPECT_TRUE(config.dataFileInfo.empty());
}

////////////////////////////////////////////////////////////
/// @brief Custom terminal, font, size, labels, subtitle, number formats, tics, minor tics, ranges, key font, second
///        axis, bar fill pattern and linear reference each appear in the generated plot script, and disabled log
///        scales emit no logscale command.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotCommandConfigCustomValues) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "custom.pdf";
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
  config.dataFileInfo.push_back({"bars.txt", "1:2", "Bars", "#FF0000", -1});
  config.dataSeriesStyles[0] = "boxes";

  const std::string command = BuildGnuplotCommand(config);
  for (const char* expected :
       {"set terminal pdfcairo enhanced font 'Times,24' size 1920,1080 ",
        "set output 'custom.pdf'\n",
        "Test Configuration",
        "set xlabel 'Noise Level'\n",
        "set ylabel 'Error Rate'\n",
        "set format y '%2.2f'\n",
        "set format x '%3.1e'\n",
        "set xtics 0,0.5,1\n",
        "set ytics 0,0.1,0.2\n",
        "set mxtics 0.1\n",
        "set mytics 0.05\n",
        "set y2label 'Probability'\n",
        "set logscale y2\n",
        "set xrange [0:1]\n",
        "set yrange [0:0.5]\n",
        " font 'Times,16' box ",
        "'bars.txt' using 1:2 with boxes fs ",
        "pattern 3 border ",
        "x with lines lw 2 lc rgb '"}) {
    EXPECT_NE(command.find(expected), std::string::npos) << expected << "\n" << command;
  }
  EXPECT_EQ(command.find("set logscale x\n"), std::string::npos) << command;
  EXPECT_EQ(command.find("set logscale y\n"), std::string::npos) << command;
}

////////////////////////////////////////////////////////////
/// @brief Each data-file entry becomes one plot clause, in entry order, with its file, columns, color, dash type and
///        title; an entry without a dash type gets none.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, PlotCommandConfigDataFileInfo) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "series.png";

  config.dataFileInfo.push_back({"data1.txt", "1:2", "Series 1", "#FF0000", -1});
  config.dataFileInfo.push_back({"data2.txt", "1:3", "Series 2", "#0000FF", 2});

  const std::string command = BuildGnuplotCommand(config);
  const std::string first = "'data1.txt' using 1:2 with lines lw 2 lc rgb '" +
      ThemePlotColor("#FF0000", TEST_PLOT_DARK_MODE) + "' title 'Series 1'";
  const std::string second = "'data2.txt' using 1:3 with lines lw 2 lc rgb '" +
      ThemePlotColor("#0000FF", TEST_PLOT_DARK_MODE) + "' dt 2 title 'Series 2'";
  const auto firstPosition = command.find(first);
  const auto secondPosition = command.find(second);
  ASSERT_NE(firstPosition, std::string::npos) << command;
  ASSERT_NE(secondPosition, std::string::npos) << command;
  EXPECT_LT(firstPosition, secondPosition);
}

////////////////////////////////////////////////////////////
/// @brief Hexadecimal primary colors convert to their RGB components.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBBasic) {
  auto rgb = HEXtoRGB("#FF0000");
  EXPECT_EQ(std::get<0>(rgb), 255);
  EXPECT_EQ(std::get<1>(rgb), 0);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HEXtoRGB("#00FF00");
  EXPECT_EQ(std::get<0>(rgb), 0);
  EXPECT_EQ(std::get<1>(rgb), 255);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HEXtoRGB("#0000FF");
  EXPECT_EQ(std::get<0>(rgb), 0);
  EXPECT_EQ(std::get<1>(rgb), 0);
  EXPECT_EQ(std::get<2>(rgb), 255);
}

////////////////////////////////////////////////////////////
/// @brief Hexadecimal mixed colors convert to their RGB components.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBMixed) {
  auto rgb = HEXtoRGB("#FFAA00");
  EXPECT_EQ(std::get<0>(rgb), 255);
  EXPECT_EQ(std::get<1>(rgb), 170);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HEXtoRGB("#00FFFF");
  EXPECT_EQ(std::get<0>(rgb), 0);
  EXPECT_EQ(std::get<1>(rgb), 255);
  EXPECT_EQ(std::get<2>(rgb), 255);
}

////////////////////////////////////////////////////////////
/// @brief Hexadecimal black and white convert to all-zero and all-255 RGB components.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBEdgeCases) {
  auto rgb = HEXtoRGB("#000000");
  EXPECT_EQ(std::get<0>(rgb), 0);
  EXPECT_EQ(std::get<1>(rgb), 0);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HEXtoRGB("#FFFFFF");
  EXPECT_EQ(std::get<0>(rgb), 255);
  EXPECT_EQ(std::get<1>(rgb), 255);
  EXPECT_EQ(std::get<2>(rgb), 255);
}

////////////////////////////////////////////////////////////
/// @brief RGB primary colors convert to upper-case hexadecimal strings.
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
/// @brief RGB mixed colors convert to upper-case hexadecimal strings.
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
/// @brief RGB black and white convert to \#000000 and \#FFFFFF.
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
/// @brief RGB primary colors convert to hue-saturation-value (HSV) triples with hues 0, 120 and 240 degrees.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVBasic) {
  auto hsv = RGBtoHSV({255, 0, 0});
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);

  hsv = RGBtoHSV({0, 255, 0});
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 120.0);
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);

  hsv = RGBtoHSV({0, 0, 255});
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 240.0);
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief RGB yellow and magenta convert to HSV hues of 60 and 300 degrees at full saturation and value.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVMixed) {
  auto hsv = RGBtoHSV({255, 255, 0});
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 60.0);
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);

  hsv = RGBtoHSV({255, 0, 255});
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 300.0);
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief RGB black and white convert to zero hue and saturation, with values 0 and 1.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVEdgeCases) {
  auto hsv = RGBtoHSV({0, 0, 0});
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);  // Hue (undefined, but should be 0)
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 0.0);

  hsv = RGBtoHSV({255, 255, 255});
  EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);  // Hue (undefined, but should be 0)
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief HSV hues of 0, 120 and 240 degrees at full saturation and value convert to the RGB primary colors.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBBasic) {
  auto rgb = HSVtoRGB({0.0, 1.0, 1.0});
  EXPECT_EQ(std::get<0>(rgb), 255);
  EXPECT_EQ(std::get<1>(rgb), 0);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HSVtoRGB({120.0, 1.0, 1.0});
  EXPECT_EQ(std::get<0>(rgb), 0);
  EXPECT_EQ(std::get<1>(rgb), 255);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HSVtoRGB({240.0, 1.0, 1.0});
  EXPECT_EQ(std::get<0>(rgb), 0);
  EXPECT_EQ(std::get<1>(rgb), 0);
  EXPECT_EQ(std::get<2>(rgb), 255);
}

////////////////////////////////////////////////////////////
/// @brief HSV hues of 60 and 300 degrees convert to RGB yellow and magenta.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBMixed) {
  auto rgb = HSVtoRGB({60.0, 1.0, 1.0});
  EXPECT_EQ(std::get<0>(rgb), 255);
  EXPECT_EQ(std::get<1>(rgb), 255);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HSVtoRGB({300.0, 1.0, 1.0});
  EXPECT_EQ(std::get<0>(rgb), 255);
  EXPECT_EQ(std::get<1>(rgb), 0);
  EXPECT_EQ(std::get<2>(rgb), 255);
}

////////////////////////////////////////////////////////////
/// @brief HSV values 0 and 1 at zero saturation convert to RGB black and white.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBEdgeCases) {
  auto rgb = HSVtoRGB({0.0, 0.0, 0.0});
  EXPECT_EQ(std::get<0>(rgb), 0);
  EXPECT_EQ(std::get<1>(rgb), 0);
  EXPECT_EQ(std::get<2>(rgb), 0);

  rgb = HSVtoRGB({0.0, 0.0, 1.0});
  EXPECT_EQ(std::get<0>(rgb), 255);
  EXPECT_EQ(std::get<1>(rgb), 255);
  EXPECT_EQ(std::get<2>(rgb), 255);
}

////////////////////////////////////////////////////////////
/// @brief Five shades of a color are \#RRGGBB strings with the base color in the middle.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GetColorShades) {
  std::string baseColor = "#FF0000";
  auto shades = GetColorShades(baseColor, 5);

  EXPECT_EQ(shades.size(), 5);
  // GetColorShades creates: 2 light shades, 1 base color, 2 dark shades
  // So the base color should be at index 2 (middle)
  EXPECT_EQ(shades[2], baseColor);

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
  for (const auto& circuit : {"Memory(AVG)", "Memory(+Z)"}) {
    for (const auto& noise : {"Depolarizing", "AmplitudeDamping"}) {
      for (const auto& encoding :
           {"RotatedSurfaceCode(3)",
            "RotatedSurfaceCode(5)",
            "RotatedSurfaceCode(7)",
            "SteaneCode(1|3)",
            "SteaneCode(2|3)"}) {
        for (const auto& backend : {"StabilizerState", "DensityMatrix", "StateVector"}) {
          styles.Register(circuit, noise, encoding, backend);
        }
      }
    }
  }
  const auto GetStyle =
      [&](const std::string& encoding, const std::string& decoder, const std::string& estimator, bool dark) {
        return styles.Get("Memory(AVG)", "Depolarizing", encoding, "StabilizerState", decoder, estimator, dark);
      };
  for (bool dark : {false, true}) {
    const auto d3 = GetStyle("RotatedSurfaceCode(3)", "MWPM", "NIS", dark);
    const auto d5 = GetStyle("RotatedSurfaceCode(5)", "MWPM", "NIS", dark);
    const auto d7 = GetStyle("RotatedSurfaceCode(7)", "MWPM", "NIS", dark);
    EXPECT_NE(d3.color, d5.color);
    EXPECT_NE(d5.color, d7.color);
    const auto [h3, s3, v3] = RGBtoHSV(HEXtoRGB(d3.color));
    const auto [h5, s5, v5] = RGBtoHSV(HEXtoRGB(d5.color));
    const auto [h7, s7, v7] = RGBtoHSV(HEXtoRGB(d7.color));
    EXPECT_NEAR(h3, h5, HUE_TOLERANCE_DEGREES);
    EXPECT_NEAR(h3, h7, HUE_TOLERANCE_DEGREES);
    EXPECT_GT(v3, v5);
    EXPECT_GT(v5, v7);
    EXPECT_EQ(d3.dashType, d7.dashType);
    EXPECT_EQ(d3.pointType, d7.pointType);
    const auto native = GetStyle("RotatedSurfaceCode(3)", "Native", "NIS", dark);
    EXPECT_EQ(native.color, d3.color);
    EXPECT_NE(native.dashType, d3.dashType);
    const auto general = GetStyle("RotatedSurfaceCode(3)", "MWPM(UniformGeneral)", "NIS", dark);
    const auto pauli = GetStyle("RotatedSurfaceCode(3)", "MWPM(UniformPauli)", "NIS", dark);
    EXPECT_NE(general.dashType, d3.dashType);
    EXPECT_NE(pauli.dashType, d3.dashType);
    EXPECT_NE(general.dashType, pauli.dashType);
    const auto is = GetStyle("RotatedSurfaceCode(3)", "MWPM", "IS", dark);
    const auto ris = GetStyle("RotatedSurfaceCode(3)", "MWPM", "RIS", dark);
    EXPECT_EQ(is.color, d3.color);
    EXPECT_NE(is.dashType, d3.dashType);
    EXPECT_NE(ris.dashType, is.dashType);
    EXPECT_EQ(is.pointType, d3.pointType);
    EXPECT_EQ(ris.pointType, d3.pointType);
  }
  const auto original = GetStyle("RotatedSurfaceCode(3)", "MWPM", "NIS", true).color;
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
      GetStyle("RotatedSurfaceCode(3)", "MWPM", "NIS", true).dashType,
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "DensityMatrix", "MWPM", "", true).dashType);
  const auto stateVector =
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "StateVector", "MWPM", "", true);
  EXPECT_NE(stateVector.color, original);
  EXPECT_NE(
      stateVector.color,
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "DensityMatrix", "MWPM", "", true).color);
  EXPECT_EQ(stateVector.dashType, GetStyle("RotatedSurfaceCode(3)", "MWPM", "NIS", true).dashType);
  EXPECT_EQ(
      GetStyle("SteaneCode(1|3)", "Native", "NIS", true).color,
      GetStyle("SteaneCode(2|3)", "Native", "NIS", true).color);
  EXPECT_NE(
      GetStyle("SteaneCode(1|3)", "Native", "NIS", true).pointType,
      GetStyle("SteaneCode(2|3)", "Native", "NIS", true).pointType);
  EXPECT_EQ(
      GetStyle("RotatedSurfaceCode(3)", "MWPM", "NIS", true).pointType - 1,
      styles.Get("Memory(AVG)", "Depolarizing", "RotatedSurfaceCode(3)", "DensityMatrix", "MWPM", "", true).pointType);
}

////////////////////////////////////////////////////////////
/// @brief Noise colors and encoding shapes remain independent of localization and registration order.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MetricStylesShareNoiseAndEncodingIdentity) {
  MetricSeriesStyles forward;
  MetricSeriesStyles reverse;
  const std::vector<std::string> encodings{"None", "CliNR(2|1:10)", "CliNR(4|1:10)"};
  const std::vector<std::string> noises{
      "AmplitudeDamping[CircuitLevel(0)]", "AmplitudeDamping[CircuitLevel(1)]", "Unitary(Z)[CircuitLevel(0)]"};
  for (const auto& encoding : encodings) {
    for (const auto& noise : noises) {
      forward.Register("C", noise, encoding, "StabilizerState");
    }
  }
  for (auto encoding = encodings.rbegin(); encoding != encodings.rend(); ++encoding) {
    for (auto noise = noises.rbegin(); noise != noises.rend(); ++noise) {
      reverse.Register("C", *noise, *encoding, "StabilizerState");
    }
  }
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
  MetricSeriesStyles forward;
  MetricSeriesStyles reverse;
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
  MetricSeriesStyles single;
  MetricSeriesStyles comparison(true);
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
/// @brief One shade of a color is the color itself.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GetColorShadesSingle) {
  std::string baseColor = "#00FF00";
  auto shades = GetColorShades(baseColor, 1);

  EXPECT_EQ(shades.size(), 1);
  EXPECT_EQ(shades[0], baseColor);
}

////////////////////////////////////////////////////////////
/// @brief Ten shades of a color are distinct, with the base color at index 4.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GetColorShadesMany) {
  std::string baseColor = "#0000FF";
  auto shades = GetColorShades(baseColor, 10);

  EXPECT_EQ(shades.size(), 10);
  // GetColorShades creates: 4 light shades, 1 base color, 5 dark shades
  // So the base color should be at index 4 (middle)
  EXPECT_EQ(shades[4], baseColor);

  std::unordered_set<std::string> uniqueShades(shades.begin(), shades.end());
  EXPECT_EQ(uniqueShades.size(), 10);
}

////////////////////////////////////////////////////////////
/// @brief A subtitle with no shared field is empty.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleNone) {
  std::string subtitle = MakeMonoSubtitle(false, "Circuit1", false, "Decoder1", false, "Noise1", false, "Encoding1");
  EXPECT_TRUE(subtitle.empty());
}

////////////////////////////////////////////////////////////
/// @brief A subtitle with only a shared circuit names that circuit.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleSingle) {
  std::string subtitle = MakeMonoSubtitle(true, "Circuit1", false, "Decoder1", false, "Noise1", false, "Encoding1");
  EXPECT_EQ(subtitle, "Circuit: Circuit1");
}

////////////////////////////////////////////////////////////
/// @brief A subtitle with every field shared lists encoding, decoder, noise and circuit in that order.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleMultiple) {
  std::string subtitle = MakeMonoSubtitle(true, "Circuit1", true, "Decoder1", true, "Noise1", true, "Encoding1");
  // MakeMonoSubtitle processes parameters in order: encoding, decoder, noise, circuit
  EXPECT_EQ(subtitle, "Encoding: Encoding1 | Decoder: Decoder1 | Noise: Noise1 | Circuit: Circuit1");
}

////////////////////////////////////////////////////////////
/// @brief A subtitle with a shared decoder and encoding lists only those two fields, encoding first.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitlePartial) {
  std::string subtitle = MakeMonoSubtitle(false, "Circuit1", true, "Decoder1", false, "Noise1", true, "Encoding1");
  EXPECT_EQ(subtitle, "Encoding: Encoding1 | Decoder: Decoder1");
}

////////////////////////////////////////////////////////////
/// @brief GetTimestamp returns 26 characters with hyphens where MM-DD-YYYY-HH-MM-SS-XXXXXX separates its fields.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, TimestampHasCalendarAndMicrosecondFormat) {
  std::string timestamp = GetTimestamp();

  // Format should be: MM-DD-YYYY-HH-MM-SS-XXXXXX (where XXXXXX is microseconds)
  EXPECT_EQ(timestamp.length(), 26);  // 2-2-4-2-2-2-6 + 6 hyphens = 26

  EXPECT_EQ(timestamp[2], '-');
  EXPECT_EQ(timestamp[5], '-');
  EXPECT_EQ(timestamp[10], '-');
  EXPECT_EQ(timestamp[13], '-');
  EXPECT_EQ(timestamp[16], '-');
  EXPECT_EQ(timestamp[19], '-');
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
  for (const auto& field : {"Encoding:", "Decoder:", "Noise:", "Circuit:", "Simulator:", "After", "NIS"}) {
    EXPECT_NE(heading.find(field), std::string::npos);
  }
  const auto narrow = FormatGnuplotHeading(metadata, "800,600", "Arial,32");
  const auto largeFont = FormatGnuplotHeading(metadata, "3240,1440", "Arial,80");
  EXPECT_GT(std::count(narrow.begin(), narrow.end(), '\\'), 1);
  EXPECT_GT(std::count(largeFont.begin(), largeFont.end(), '\\'), 1);
  EXPECT_EQ(FormatGnuplotHeading("Short", "bad", "bad"), "\"Short\"");
}

////////////////////////////////////////////////////////////
/// @brief Automatic and a:b ranges both widen to the coverage target, and a negligible k = 0 stratum is left out.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, FaultCountRangeUsesFullMassOutsideRequestedInterval) {
  const std::vector<std::vector<double>> p{{0, 1, 2, 3, 4, 5}, {0.09, 0.10, 0.25, 0.25, 0.20, 0.11}};
  const auto range = ComputeSignificantFaultCountRange(p, 0.99);
  EXPECT_DOUBLE_EQ(range.first, -0.5);
  EXPECT_DOUBLE_EQ(range.second, 5.5);
  EXPECT_EQ(ComputeSignificantFaultCountRange(p, 0.99, "2:4"), range);
  const std::vector<std::vector<double>> rareZero{{0, 1, 2, 3}, {1e-8, 0.2, 0.5, 0.29999999}};
  EXPECT_DOUBLE_EQ(ComputeSignificantFaultCountRange(rareZero, 0.99).first, 0.5);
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
/// @brief A basic plot configuration emits terminal, output, axis-label and plot commands.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandBasic) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Noise Level";
  config.dataFileInfo.push_back({"data.txt", "1:2", "Test Series", "#FF0000", -1});

  std::string command = BuildGnuplotCommand(config);

  EXPECT_TRUE(command.find("set terminal") != std::string::npos);
  EXPECT_TRUE(command.find("set output") != std::string::npos);
  EXPECT_TRUE(command.find("set xlabel") != std::string::npos);
  EXPECT_TRUE(command.find("set ylabel") != std::string::npos);
  EXPECT_TRUE(command.find("plot") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief A series without a style override throws for one column, four columns without error-bar uncertainty and
///        five columns, while four columns with error-bar uncertainty and an explicit yerrorbars override build.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandRejectsUnsupportedColumnCounts) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  for (const char* columns : {"2", "1:2:3:4", "1:2:3:4:5"}) {
    config.dataFileInfo = {{"data.txt", columns, "Series", "#FF0000", -1}};
    EXPECT_THROW(BuildGnuplotCommand(config), std::invalid_argument) << columns;
  }
  config.dataFileInfo = {{"data.txt", "1:2:3:4", "Series", "#FF0000", -1}};
  config.useErrorBarsForUncertainty = true;
  EXPECT_NE(BuildGnuplotCommand(config).find("'data.txt' using 1:2:3:4 with yerrorbars"), std::string::npos);
  config.useErrorBarsForUncertainty = false;
  config.dataSeriesStyles[0] = "yerrorbars";
  EXPECT_NE(BuildGnuplotCommand(config).find("'data.txt' using 1:2:3:4 with yerrorbars"), std::string::npos);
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
  for (auto& series : config.dataFileInfo) {
    std::get<2>(series).clear();
  }
  std::get<2>(config.dataFileInfo.front()) = "Estimate";
  const auto small = BuildGnuplotCommand(config);
  EXPECT_NE(small.find("size 3240,1440"), std::string::npos);
  EXPECT_NE(small.find("set key outside right"), std::string::npos);
  EXPECT_EQ(small.find("set lmargin at screen"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Linear axes emit no logscale command, and logarithmic x and y axes emit one each.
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
/// @brief A logarithmic x axis spanning several decades labels each decade and leaves the minor tics unlabeled.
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
/// @brief A logarithmic x axis within one decade labels only its two range ends.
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
/// @brief A logarithmic y axis gets generated decade labels and unlabeled minor tics.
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
/// @brief A logarithmic second y axis gets generated decade labels and unlabeled minor tics.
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
/// @brief Explicit x tics on a logarithmic axis replace the generated decade labels.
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
/// @brief The rejection-range plot labels only the ends of a one-decade logarithmic axis and draws reference points
///        without an acceptance-bound label.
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
/// @brief A plot with generated logarithmic tics renders to a nonempty file with the Portable Network Graphics
///        (PNG) signature.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandGeneratedLogTicsRenderWithGnuplot) {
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
/// @brief Requesting boxes draws a two-column series as boxes.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandWithBoxes) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Noise Level";
  config.dataFileInfo.push_back({"data.txt", "1:2", "Test Series", "#FF0000", -1});

  std::string command = BuildGnuplotCommand(config, true);

  EXPECT_TRUE(command.find("with boxes") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Every series data file appears in the plot command.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildGnuplotCommandMultipleSeries) {
  PlotCommandConfig config;
  config.darkMode = TEST_PLOT_DARK_MODE;
  config.imageFilename = "test.png";
  config.independentVariable = "Noise Level";
  config.dataFileInfo.push_back({"data1.txt", "1:2", "Series 1", "#FF0000", -1});
  config.dataFileInfo.push_back({"data2.txt", "1:3", "Series 2", "#0000FF", 2});

  std::string command = BuildGnuplotCommand(config);

  EXPECT_TRUE(command.find("data1.txt") != std::string::npos);
  EXPECT_TRUE(command.find("data2.txt") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Two series of one color keep their own dash types and simulator labels.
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
/// @brief The linear reference is an untitled dashed line in the theme's neutral color.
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
/// @brief Bars on the second y axis use the fill pattern, and error-bar and line series stay on the first axis.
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
  // Use a file terminal to avoid dumping American Standard Code for Information Interchange (ASCII) plot text to
  // test stdout.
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
    // Run the same plot as a standalone process without session guards, for comparison.
    ASSERT_NO_THROW(
        ExecuteGnuplotCommand(command.substr(prefix.size(), command.size() - prefix.size() - suffix.size())));
    std::ifstream image(cfg.imageFilename, std::ios::binary);
    standaloneBytes.emplace_back(std::istreambuf_iterator<char>(image), std::istreambuf_iterator<char>());
    ASSERT_GT(standaloneBytes.back().size(), 100u);
    sessions[index / 4] += command;
  }
  // Deliberately dirty each session before its first plot.
  for (auto& session : sessions) {
    session = "set label 99 'MUST NOT LEAK' at screen 0.5,0.5\nset lmargin 30\n" + session;
  }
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
      for (const auto& command : commands) {
        ASSERT_NO_THROW(ExecuteGnuplotCommand(command));
      }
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
      exact,
      noFit,
      {"Memory(+Z)"},
      "NIS",
      1e-3,
      0.99,
      "0:2");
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
  for (auto& term : cfg.dataFileInfo) {
    std::get<0>(term) = trimmed.string();
  }
  ExecuteGnuplotCommands({BuildGnuplotCommand(cfg)});
  const auto ReadContents = [](const auto& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  EXPECT_EQ(ReadContents(testDir / "original.png"), ReadContents(testDir / "cropped.png"));
  EXPECT_FALSE(std::filesystem::exists(testDir / "cropped.png.part"));
}

////////////////////////////////////////////////////////////
/// @brief An RGB color survives an RGB to hexadecimal to RGB round trip exactly.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ColorConversionRoundTrip) {
  std::tuple<int, int, int> original{123, 45, 67};
  std::string hex = RGBtoHEX(original);
  auto converted = HEXtoRGB(hex);

  EXPECT_EQ(std::get<0>(converted), std::get<0>(original));
  EXPECT_EQ(std::get<1>(converted), std::get<1>(original));
  EXPECT_EQ(std::get<2>(converted), std::get<2>(original));
}

////////////////////////////////////////////////////////////
/// @brief A red-green-blue (RGB) color survives an RGB to hue-saturation-value (HSV) to RGB round trip within one
///        unit per channel.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, HSVConversionRoundTrip) {
  // Test RGB -> HSV -> RGB round trip (with some tolerance for rounding)
  std::tuple<int, int, int> original{123, 45, 67};
  auto hsv = RGBtoHSV(original);
  auto converted = HSVtoRGB(hsv);

  EXPECT_NEAR(std::get<0>(converted), std::get<0>(original), RGB_ROUND_TRIP_TOLERANCE);
  EXPECT_NEAR(std::get<1>(converted), std::get<1>(original), RGB_ROUND_TRIP_TOLERANCE);
  EXPECT_NEAR(std::get<2>(converted), std::get<2>(original), RGB_ROUND_TRIP_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Black and white convert to zero saturation, with HSV values 0 and 1.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ColorEdgeCases) {
  auto hsv = RGBtoHSV({0, 0, 0});
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 0.0);

  hsv = RGBtoHSV({255, 255, 255});
  EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);
  EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Automatic fault-count ranges keep every stratum needed to reach the coverage target.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, AutomaticFaultCountRangeKeepsEveryStratumNeededForCoverage) {
  const std::vector<std::vector<double>> probabilitySeries = {{0.0, 1.0, 2.0, 3.0}, {0.4, 0.3, 0.2, 0.1}};

  const auto range = ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "");

  EXPECT_DOUBLE_EQ(range.first, -0.5);
  EXPECT_DOUBLE_EQ(range.second, 3.5);
}

////////////////////////////////////////////////////////////
/// @brief Components aggregate only when their fault-count grids, fault-count probabilities P(k) and, for rejecting
///        components, acceptance probabilities P(A|k) agree.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, CanAggregateFaultCountAcrossComponentsRequiresMatchingGridsAndLaws) {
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
/// @brief The worst-case memory aggregate stays a fidelity in [0, 1] with ordered bounds, and its component series are
///        left unchanged.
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
      const std::vector<double> fidelity = {(zDiagonal ? 0.0 : 1.0)};
      const std::vector<double> lowerCI = {(zDiagonal ? 0.0 : 0.99)};
      const std::vector<double> upperCI = {(zDiagonal ? 0.01 : 1.0)};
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
    EXPECT_LE(aggregated[3][index], aggregated[1][index] + ROUNDING_TOLERANCE);
    EXPECT_GE(aggregated[4][index], aggregated[1][index] - ROUNDING_TOLERANCE);
    EXPECT_GE(aggregated[1][index], 0.0);
    EXPECT_LE(aggregated[1][index], 1.0);
  }
  ExpectSeriesNear(fitByEstimator.at("NIS").at(referenceComponentConfig), referenceComponentSeries);
}

////////////////////////////////////////////////////////////
/// @brief The average-memory aggregate is the mean of its component fidelities, not their complement, and the
///        components are left unchanged.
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
  EXPECT_NEAR(aggregated[1][0], 0.85, ROUNDING_TOLERANCE);
  EXPECT_NEAR(aggregated[1][1], 0.65, ROUNDING_TOLERANCE);
  EXPECT_NEAR(exactByEstimator.at("NIS").at("Memory(+X)")[1][0], 0.90, ROUNDING_TOLERANCE);
  EXPECT_NEAR(exactByEstimator.at("NIS").at("Memory(-X)")[1][0], 0.80, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Trial-count labels average the counts of components that share a fault count and keep only fault counts
///        inside the x range.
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
/// @brief Trial-count labels leave out fault counts with no trials.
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
/// @brief Probability series sort by fault count with their probabilities, and filtering keeps the fault counts inside
///        the x range.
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
/// @brief The significant fault-count range follows the coverage target, an a:b range, a top-k count or a
///        probability threshold, and rejects reversed, nonpositive, fractional, malformed and too-large selections.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ComputeSignificantFaultCountRangeFixedTopKAndThreshold) {
  const std::vector<std::vector<double>> probabilitySeries = {{0.0, 1.0, 2.0, 3.0, 4.0}, {0.5, 0.2, 0.15, 0.1, 0.05}};

  const auto autoRange = ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "");
  EXPECT_DOUBLE_EQ(autoRange.first, -0.5);
  EXPECT_DOUBLE_EQ(autoRange.second, 4.5);

  const auto fixedRange = ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "2:5");
  EXPECT_DOUBLE_EQ(fixedRange.first, -0.5);
  EXPECT_DOUBLE_EQ(fixedRange.second, 5.5);

  const auto topKRange = ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "2");
  EXPECT_DOUBLE_EQ(topKRange.first, -0.5);
  EXPECT_DOUBLE_EQ(topKRange.second, 1.5);

  const std::vector<std::vector<double>> thresholdProbabilitySeries = {
      {0.0, 1.0, 2.0, 3.0, 4.0}, {0.6, 1e-3, 1e-5, 2e-4, 1e-4}};
  const auto thresholdRange = ComputeSignificantFaultCountRange(thresholdProbabilitySeries, 0.99, "1e-4");
  EXPECT_DOUBLE_EQ(thresholdRange.first, -0.5);
  EXPECT_DOUBLE_EQ(thresholdRange.second, 3.5);

  EXPECT_THROW(ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "8:2"), std::invalid_argument);
  EXPECT_THROW(ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "0"), std::invalid_argument);
  EXPECT_THROW(ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "-1"), std::invalid_argument);
  EXPECT_THROW(ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "2.0"), std::invalid_argument);
  EXPECT_THROW(ComputeSignificantFaultCountRange(probabilitySeries, 0.99, "not-number"), std::invalid_argument);
  EXPECT_THROW(ComputeSignificantFaultCountRange(thresholdProbabilitySeries, 0.99, "0.9"), std::invalid_argument);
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
/// @brief Themes preserve input data and plot styles across repeated PNG, Scalable Vector Graphics (SVG), and
///        Portable Document Format (PDF) exports.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, DarkAndLightPlotsRenderWithoutThemeLeakage) {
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
        if (firstDark.empty()) {
          firstDark = command;
        } else {
          EXPECT_EQ(command, firstDark);
        }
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

////////////////////////////////////////////////////////////
/// @brief GNUplot single-quoted literals double every apostrophe, keep backslashes, and reject line breaks.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GnuplotSingleQuotedDoublesApostrophes) {
  EXPECT_EQ(GnuplotSingleQuoted("plain"), "'plain'");
  EXPECT_EQ(GnuplotSingleQuoted(""), "''");
  EXPECT_EQ(GnuplotSingleQuoted("Mark's 'data'\\n"), "'Mark''s ''data''\\n'");
  EXPECT_THROW(GnuplotSingleQuoted("two\nlines"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Plot scripts quote output and data paths containing an apostrophe, and the staged renderer writes the
///        figure at that path.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, GnuplotScriptsQuotePathsWithApostrophes) {
  const auto directory = testDir / "Mark's plots";
  std::filesystem::create_directories(directory);
  const auto dataPath = directory / "it's data.txt";
  {
    std::ofstream data(dataPath);
    data << "1 0.2 0.1 0.3\n2 0.4 0.3 0.5\n";
  }
  PlotCommandConfig cfg;
  cfg.plotSize = "640,480";
  cfg.plotFont = "Arial,12";
  cfg.keyFont = "Arial,10";
  cfg.darkMode = TEST_PLOT_DARK_MODE;
  cfg.imageFilename = (directory / "it's plot.png").string();
  cfg.dataFileInfo = {{dataPath.string(), "1:2", "Mark's curve", "#FF0000", 1}};
  const auto command = BuildGnuplotCommand(cfg);
  const auto quotedDirectory = GnuplotSingleQuoted(directory.string());
  const auto directoryText = quotedDirectory.substr(1, quotedDirectory.size() - 2);
  EXPECT_NE(command.find("set output '" + directoryText + "/it''s plot.png'\n"), std::string::npos) << command;
  EXPECT_NE(command.find("'" + directoryText + "/it''s data.txt' using 1:2"), std::string::npos) << command;
  EXPECT_NE(command.find("title 'Mark''s curve'"), std::string::npos) << command;
  const auto rejection = BuildRejectionRangesGnuplotCommand(
      cfg.imageFilename,
      dataPath.string(),
      "Ranges",
      {{1, "Mark's scheme"}},
      "png",
      "Channel Infidelity",
      1e-3,
      1e-2,
      TEST_PLOT_DARK_MODE);
  EXPECT_NE(rejection.find("set output '" + directoryText + "/it''s plot.png'\n"), std::string::npos) << rejection;
  EXPECT_NE(rejection.find("plot '" + directoryText + "/it''s data.txt' u 1:2"), std::string::npos) << rejection;
  EXPECT_NE(rejection.find("'Mark''s scheme' 1"), std::string::npos) << rejection;
  ASSERT_NO_THROW(ExecuteGnuplotCommands({command}));
  ASSERT_TRUE(std::filesystem::exists(cfg.imageFilename));
  EXPECT_GT(std::filesystem::file_size(cfg.imageFilename), 100u);
}

////////////////////////////////////////////////////////////
/// @brief A collated folder is current only when its saved settings equal the current ones; a stale folder prints
///        nothing at the informational level and one note per folder in verbose mode. Missing and unreadable data
///        files read as absent.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, CollatedFolderIsCurrentRequiresMatchingSettings) {
  const auto folder = testDir / "collated";
  std::filesystem::create_directories(folder);
  std::set<std::filesystem::path> warned;
  LOGGING = Logging::INFO;
  testing::internal::CaptureStderr();
  const bool missing = CollatedFolderIsCurrent(folder, "current", warned);
  const std::string informational = testing::internal::GetCapturedStderr();
  warned.clear();
  LOGGING = Logging::VERBOSE;
  testing::internal::CaptureStderr();
  WriteCollationSettings(folder, "other");
  const bool differing = CollatedFolderIsCurrent(folder, "current", warned);
  const bool repeated = CollatedFolderIsCurrent(folder, "current", warned);
  const std::string verbose = testing::internal::GetCapturedStderr();
  WriteCollationSettings(folder, "current");
  const bool matching = CollatedFolderIsCurrent(folder, "current", warned);
  EXPECT_FALSE(missing);
  EXPECT_FALSE(differing);
  EXPECT_FALSE(repeated);
  EXPECT_TRUE(matching);
  EXPECT_TRUE(informational.empty()) << informational;
  EXPECT_EQ(warned.size(), 1u);
  EXPECT_TRUE(warned.contains(folder));
  const auto first = verbose.find(folder.string());
  ASSERT_NE(first, std::string::npos) << verbose;
  EXPECT_EQ(verbose.find(folder.string(), first + 1), std::string::npos) << verbose;
  EXPECT_FALSE(ReadCollatedDataIfReadable(folder / "absent.txt").has_value());
  {
    std::ofstream damaged(folder / "damaged.txt");
    damaged << "0.1 not-a-number\n";
  }
  EXPECT_FALSE(ReadCollatedDataIfReadable(folder / "damaged.txt").has_value());
  WriteData(folder / "valid.txt", {{1e-3}, {0.1}});
  const auto valid = ReadCollatedDataIfReadable(folder / "valid.txt");
  ASSERT_TRUE(valid.has_value());
  EXPECT_EQ(valid->size(), 2u);
}

////////////////////////////////////////////////////////////
/// @brief A fit file with a not-a-number (NaN) row reads back with ReadCollatedDataIfReadable();
///        InterpolateCollatedColumns() returns a matching row unchanged, interpolates past the NaN row, returns NaN
///        statistics at the NaN row and for a bracket touching it, and throws for a target outside the data and for
///        too few columns.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, InterpolateCollatedColumnsPassesNaNRowsThrough) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto file = testDir / "nan_fit.txt";
  WriteData(
      file,
      {{1e-3, 2e-3, 3e-3, 4e-3},
       {nan, 0.2, 0.3, 0.5},
       {nan, 1e-4, 2e-4, 4e-4},
       {nan, 0.1, 0.2, 0.4},
       {nan, 0.3, 0.4, 0.6}});
  const auto columns = ReadCollatedDataIfReadable(file);
  ASSERT_TRUE(columns.has_value());

  const EstimatorStats matched = InterpolateCollatedColumns(*columns, 2e-3);
  EXPECT_DOUBLE_EQ(matched.mean, 0.2);
  EXPECT_DOUBLE_EQ(matched.variance, 1e-4);
  EXPECT_DOUBLE_EQ(matched.lowerCI, 0.1);
  EXPECT_DOUBLE_EQ(matched.upperCI, 0.3);

  const EstimatorStats interpolated = InterpolateCollatedColumns(*columns, 3.5e-3);
  EXPECT_NEAR(interpolated.mean, 0.4, ROUNDING_TOLERANCE);
  EXPECT_NEAR(interpolated.variance, 3e-4, ROUNDING_TOLERANCE);
  EXPECT_NEAR(interpolated.lowerCI, 0.3, ROUNDING_TOLERANCE);
  EXPECT_NEAR(interpolated.upperCI, 0.5, ROUNDING_TOLERANCE);

  EXPECT_TRUE(std::isnan(InterpolateCollatedColumns(*columns, 1e-3).mean));
  EXPECT_TRUE(std::isnan(InterpolateCollatedColumns(*columns, 1.5e-3).mean));
  EXPECT_THROW(InterpolateCollatedColumns(*columns, 5e-3), std::runtime_error);
  EXPECT_THROW(InterpolateCollatedColumns({{1e-3}, {0.1}}, 1e-3), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The channel-infidelity view skips a collated folder whose saved settings differ from the configuration and
///        a fit file that cannot be read, renders no plot for either, prints nothing at the informational level, and
///        in verbose mode counts them as "from other collation settings" and "missing" in its skip summary.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, ChannelInfidelitySkipsFolderWithOtherCollationSettings) {
  const auto config = testDir / "stale.ini";
  {
    std::ofstream out(config);
    out << "[CodeInit]\nCircuitLayouts = Memory(+Z)\nEncodings = None\n"
        << "Noises = Depolarizing\nDecoders = Native\nSimulators = StabilizerState\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\nMaxPhysicalMetric = 1e-2\nResolution = 2\n"
        << "[DataProcessing]\nEstimator = NIS\nConfidenceLevel = 99\nPlotExtension = png\n"
        << "Simulate = False\nCollate = False\nVisualize = True\nSweepFactors = ChannelInfidelity(WRST)\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << (testDir / "Logs").string() << '\n';
  }
  const std::string filename = config.string();
  const char* argv[] = {"FaultSim", filename.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  ApplyTestPathRedirects();
  LOGGING = Logging::INFO;
  const auto experimentPath = Experiment::GetExperimentPath(
      cfg.circuitConfigs.front(),
      cfg.encodings.front(),
      cfg.noises.front(),
      cfg.physicalMetric,
      "StabilizerState",
      cfg.decoders.front(),
      cfg.noisePlacement,
      cfg.decompositionApproximationTolerance);
  const auto folder = RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::remove_all(folder);
  std::filesystem::create_directories(folder);
  const std::vector<std::vector<double>> fit = {{1e-3, 1e-2}, {0.1, 0.2}, {1e-4, 1e-4}, {0.09, 0.19}, {0.11, 0.21}};
  WriteData(folder / "NIS_Fit_Data.txt", fit);
  WriteData(folder / "NIS_Collated_Data.txt", fit);
  WriteCollationSettings(folder, ConfiguredCollationSettings(cfg, "StabilizerState") + " stale");
  const auto plots = RESULTS_PATH / "Visualizations" / "ChannelInfidelity" /
      SanitizeFilenameToken("ChannelInfidelity(WRST)") / experimentPath;
  std::filesystem::remove_all(plots);

  ////////////////////////////////////////////////////////////
  /// @brief Runs the view at a logging level and returns what it printed to standard error.
  ////////////////////////////////////////////////////////////
  const auto Visualize = [&](Logging level) {
    LOGGING = level;
    testing::internal::CaptureStderr();
    testing::internal::CaptureStdout();
    EXPECT_NO_THROW(VisualizeChannelInfidelitySweepCurves(cfg, "ChannelInfidelity(WRST)"));
    (void)testing::internal::GetCapturedStdout();
    return testing::internal::GetCapturedStderr();
  };
  const std::string staleQuiet = Visualize(Logging::INFO);
  const std::string staleVerbose = Visualize(Logging::VERBOSE);
  WriteCollationSettings(folder, ConfiguredCollationSettings(cfg, "StabilizerState"));
  {
    std::ofstream damaged(folder / "NIS_Fit_Data.txt", std::ios::trunc);
    damaged << "0.001 0.1 damaged\n";
  }
  const std::string damagedQuiet = Visualize(Logging::INFO);
  const std::string damagedVerbose = Visualize(Logging::VERBOSE);
  EXPECT_TRUE(staleQuiet.empty()) << staleQuiet;
  EXPECT_NE(staleVerbose.find("skipping collated outputs in " + folder.string()), std::string::npos) << staleVerbose;
  EXPECT_NE(staleVerbose.find("(0 missing, 0 malformed, 1 from other collation settings)"), std::string::npos)
      << staleVerbose;
  EXPECT_TRUE(damagedQuiet.empty()) << damagedQuiet;
  EXPECT_NE(damagedVerbose.find("(1 missing, 0 malformed, 0 from other collation settings)"), std::string::npos)
      << damagedVerbose;
  EXPECT_FALSE(std::filesystem::exists(plots) && !std::filesystem::is_empty(plots));
  std::filesystem::remove_all(folder);
}
