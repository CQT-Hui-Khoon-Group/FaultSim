////////////////////////////////////////////////////////////
/// @file test_visualization.cpp
/// @brief Tests for plotting helpers, output paths, and visualization configuration in FaultSim
///
/// Checks plot format maps, script generation, directory handling, and error paths for
/// visualization utilities used to summarize simulation results.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <visualization_test_theme.hpp>
#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>
#include <test_paths.hpp>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <sstream>
#include <unordered_set>

///////////////////////////////////////////
/// @brief Test fixture for Visualization tests
///
/// Provides an isolated temporary directory for generated scripts and plot outputs.
///////////////////////////////////////////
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
            EXPECT_NEAR(actual[column][row], expected[column][row], tolerance)
                << "column=" << column << " row=" << row;
        }
    }
}

///////////////////////////////////////////
/// @brief PLOT_EXTENSIONS constant
///////////////////////////////////////////
TEST_F(VisualizationTest, PlotExtensions) {
    EXPECT_EQ(PLOT_EXTENSIONS.at("png"), "pngcairo");
    EXPECT_EQ(PLOT_EXTENSIONS.at("pdf"), "pdfcairo");
    EXPECT_EQ(PLOT_EXTENSIONS.at("svg"), "svg");
    
    EXPECT_EQ(PLOT_EXTENSIONS.size(), 3);
}

///////////////////////////////////////////
/// @brief COLORS constant
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief DASH_TYPES constant
///////////////////////////////////////////
TEST_F(VisualizationTest, DashTypes) {
    EXPECT_EQ(DASH_TYPES.size(), 6);
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(DASH_TYPES[i], i + 1);
    }
}

///////////////////////////////////////////
/// @brief BINS constant
///////////////////////////////////////////
TEST_F(VisualizationTest, Bins) {
    EXPECT_EQ(BINS, 50);
}

///////////////////////////////////////////
/// @brief PlotCommandConfig struct
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief PlotCommandConfig custom values
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief PlotCommandConfig data-file entries
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief HEXtoRGB function
///////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBBasic) {
    auto rgb = HEXtoRGB("#FF0000");
    EXPECT_EQ(std::get<0>(rgb), 255);  // R
    EXPECT_EQ(std::get<1>(rgb), 0);    // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HEXtoRGB("#00FF00");
    EXPECT_EQ(std::get<0>(rgb), 0);    // R
    EXPECT_EQ(std::get<1>(rgb), 255);  // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HEXtoRGB("#0000FF");
    EXPECT_EQ(std::get<0>(rgb), 0);    // R
    EXPECT_EQ(std::get<1>(rgb), 0);    // G
    EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

///////////////////////////////////////////
/// @brief HEXtoRGB mixed color values
///////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBMixed) {
    auto rgb = HEXtoRGB("#FFAA00");
    EXPECT_EQ(std::get<0>(rgb), 255);  // R
    EXPECT_EQ(std::get<1>(rgb), 170);  // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HEXtoRGB("#00FFFF");
    EXPECT_EQ(std::get<0>(rgb), 0);    // R
    EXPECT_EQ(std::get<1>(rgb), 255);  // G
    EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

///////////////////////////////////////////
/// @brief HEXtoRGB edge cases
///////////////////////////////////////////
TEST_F(VisualizationTest, HEXtoRGBEdgeCases) {
    auto rgb = HEXtoRGB("#000000");
    EXPECT_EQ(std::get<0>(rgb), 0);    // R
    EXPECT_EQ(std::get<1>(rgb), 0);    // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HEXtoRGB("#FFFFFF");
    EXPECT_EQ(std::get<0>(rgb), 255);  // R
    EXPECT_EQ(std::get<1>(rgb), 255);  // G
    EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

///////////////////////////////////////////
/// @brief RGBtoHEX function
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief RGBtoHEX mixed color values
///////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHEXMixed) {
    std::tuple<int, int, int> rgb{255, 170, 0};
    std::string hex = RGBtoHEX(rgb);
    EXPECT_EQ(hex, "#FFAA00");
    
    rgb = {0, 255, 255};
    hex = RGBtoHEX(rgb);
    EXPECT_EQ(hex, "#00FFFF");
}

///////////////////////////////////////////
/// @brief RGBtoHEX edge cases
///////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHEXEdgeCases) {
    std::tuple<int, int, int> rgb{0, 0, 0};
    std::string hex = RGBtoHEX(rgb);
    EXPECT_EQ(hex, "#000000");
    
    rgb = {255, 255, 255};
    hex = RGBtoHEX(rgb);
    EXPECT_EQ(hex, "#FFFFFF");
}

///////////////////////////////////////////
/// @brief RGBtoHSV function
///////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVBasic) {
    auto hsv = RGBtoHSV({255, 0, 0});  // Red
    EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);      // Hue
    EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);      // Saturation
    EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);      // Value
    
    hsv = RGBtoHSV({0, 255, 0});  // Green
    EXPECT_DOUBLE_EQ(std::get<0>(hsv), 120.0);    // Hue
    EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);      // Saturation
    EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);      // Value
    
    hsv = RGBtoHSV({0, 0, 255});  // Blue
    EXPECT_DOUBLE_EQ(std::get<0>(hsv), 240.0);    // Hue
    EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);      // Saturation
    EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);      // Value
}

///////////////////////////////////////////
/// @brief RGBtoHSV mixed color values
///////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVMixed) {
    auto hsv = RGBtoHSV({255, 255, 0});  // Yellow
    EXPECT_DOUBLE_EQ(std::get<0>(hsv), 60.0);     // Hue
    EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);      // Saturation
    EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);      // Value
    
    hsv = RGBtoHSV({255, 0, 255});  // Magenta
    EXPECT_DOUBLE_EQ(std::get<0>(hsv), 300.0);    // Hue
    EXPECT_DOUBLE_EQ(std::get<1>(hsv), 1.0);      // Saturation
    EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);      // Value
}

///////////////////////////////////////////
/// @brief RGBtoHSV edge cases
///////////////////////////////////////////
TEST_F(VisualizationTest, RGBtoHSVEdgeCases) {
    auto hsv = RGBtoHSV({0, 0, 0});  // Black
    EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);      // Hue (undefined, but should be 0)
    EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);      // Saturation
    EXPECT_DOUBLE_EQ(std::get<2>(hsv), 0.0);      // Value
    
    hsv = RGBtoHSV({255, 255, 255});  // White
    EXPECT_DOUBLE_EQ(std::get<0>(hsv), 0.0);      // Hue (undefined, but should be 0)
    EXPECT_DOUBLE_EQ(std::get<1>(hsv), 0.0);      // Saturation
    EXPECT_DOUBLE_EQ(std::get<2>(hsv), 1.0);      // Value
}

///////////////////////////////////////////
/// @brief HSVtoRGB function
///////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBBasic) {
    auto rgb = HSVtoRGB({0.0, 1.0, 1.0});  // Red
    EXPECT_EQ(std::get<0>(rgb), 255);  // R
    EXPECT_EQ(std::get<1>(rgb), 0);    // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HSVtoRGB({120.0, 1.0, 1.0});  // Green
    EXPECT_EQ(std::get<0>(rgb), 0);    // R
    EXPECT_EQ(std::get<1>(rgb), 255);  // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HSVtoRGB({240.0, 1.0, 1.0});  // Blue
    EXPECT_EQ(std::get<0>(rgb), 0);    // R
    EXPECT_EQ(std::get<1>(rgb), 0);    // G
    EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

///////////////////////////////////////////
/// @brief HSVtoRGB mixed color values
///////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBMixed) {
    auto rgb = HSVtoRGB({60.0, 1.0, 1.0});  // Yellow
    EXPECT_EQ(std::get<0>(rgb), 255);  // R
    EXPECT_EQ(std::get<1>(rgb), 255);  // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HSVtoRGB({300.0, 1.0, 1.0});  // Magenta
    EXPECT_EQ(std::get<0>(rgb), 255);  // R
    EXPECT_EQ(std::get<1>(rgb), 0);    // G
    EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

///////////////////////////////////////////
/// @brief HSVtoRGB edge cases
///////////////////////////////////////////
TEST_F(VisualizationTest, HSVtoRGBEdgeCases) {
    auto rgb = HSVtoRGB({0.0, 0.0, 0.0});  // Black
    EXPECT_EQ(std::get<0>(rgb), 0);    // R
    EXPECT_EQ(std::get<1>(rgb), 0);    // G
    EXPECT_EQ(std::get<2>(rgb), 0);    // B
    
    rgb = HSVtoRGB({0.0, 0.0, 1.0});  // White
    EXPECT_EQ(std::get<0>(rgb), 255);  // R
    EXPECT_EQ(std::get<1>(rgb), 255);  // G
    EXPECT_EQ(std::get<2>(rgb), 255);  // B
}

///////////////////////////////////////////
/// @brief GetColorShades function
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief GetColorShades single shade
///////////////////////////////////////////
TEST_F(VisualizationTest, GetColorShadesSingle) {
    std::string baseColor = "#00FF00";  // Green
    auto shades = GetColorShades(baseColor, 1);
    
    EXPECT_EQ(shades.size(), 1);
    EXPECT_EQ(shades[0], baseColor);
}

///////////////////////////////////////////
/// @brief GetColorShades multiple shades
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief MakeMonoSubtitle function
///////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleNone) {
    std::string subtitle = MakeMonoSubtitle(false, "Circuit1", false, "Decoder1", 
                                           false, "Noise1", false, "Encoding1");
    EXPECT_TRUE(subtitle.empty());
}

///////////////////////////////////////////
/// @brief MakeMonoSubtitle single field
///////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleSingle) {
    std::string subtitle = MakeMonoSubtitle(true, "Circuit1", false, "Decoder1", 
                                           false, "Noise1", false, "Encoding1");
    EXPECT_EQ(subtitle, "Circuit: Circuit1");
}

///////////////////////////////////////////
/// @brief MakeMonoSubtitle multiple fields
///////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitleMultiple) {
    std::string subtitle = MakeMonoSubtitle(true, "Circuit1", true, "Decoder1", 
                                           true, "Noise1", true, "Encoding1");
    // MakeMonoSubtitle processes parameters in order: encoding, decoder, noise, circuit
    EXPECT_EQ(subtitle, "Encoding: Encoding1 | Decoder: Decoder1 | Noise: Noise1 | Circuit: Circuit1");
}

///////////////////////////////////////////
/// @brief MakeMonoSubtitle partial fields
///////////////////////////////////////////
TEST_F(VisualizationTest, MakeMonoSubtitlePartial) {
    std::string subtitle = MakeMonoSubtitle(false, "Circuit1", true, "Decoder1", 
                                           false, "Noise1", true, "Encoding1");
    EXPECT_EQ(subtitle, "Encoding: Encoding1 | Decoder: Decoder1");
}

///////////////////////////////////////////
/// @brief GetTimestamp function
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief BuildGnuplotCommand function
///////////////////////////////////////////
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
        9e-2, TEST_PLOT_DARK_MODE);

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

///////////////////////////////////////////
/// @brief BuildGnuplotCommand with box plots
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief BuildGnuplotCommand with multiple series
///////////////////////////////////////////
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

    EXPECT_NE(
        command.find("x with lines lw 2 lc rgb '#ffffff' dt 2 notitle"),
        std::string::npos);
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

///////////////////////////////////////////
/// @brief Gnuplot execution produces a nonempty PNG artifact.
///////////////////////////////////////////
TEST_F(VisualizationTest, ExecuteGnuplotCommand) {
    // Test with a simple gnuplot command that should not fail.
    // Use a file terminal to avoid dumping ASCII plot text to test stdout.
    std::filesystem::path outFile = testDir / "gnuplot_smoke.png";
    std::string command =
        "set terminal pngcairo background rgb 'black'\n" + TestGnuplotTheme() +
        "set output '" + outFile.string() + "'\n"
        "plot sin(x)\n";
    
    ASSERT_NO_THROW(ExecuteGnuplotCommand(command));
    ASSERT_TRUE(std::filesystem::exists(outFile));
    EXPECT_GT(std::filesystem::file_size(outFile), 100u);
}

////////////////////////////////////////////////////////////
/// @brief Sequential and parallel rendering preserve every independent output and its bytes.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, RenderQueuePreservesSequentialOutputs) {
    for (const bool parallel : {false, true}) {
        EXPECT_NO_THROW(ExecuteGnuplotCommands({}, parallel));
        std::vector<std::string> commands;
        for (int index = 0; index < 8; ++index) {
            const auto path = testDir / ((parallel ? "parallel" : "serial") + std::to_string(index) + ".png");
            commands.push_back("set terminal pngcairo size 320,240 background rgb 'black'\n" + TestGnuplotTheme() + "set output '" + path.string() +
                "'\nplot sin(x)+" + std::to_string(index) + "\n");
        }
        ASSERT_NO_THROW(ExecuteGnuplotCommands(commands, parallel));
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
    for (const bool parallel : {false, true}) {
        const auto path = testDir / (parallel ? "completed_parallel.png" : "completed_serial.png");
        const std::vector<std::string> commands{
            "undefined_faultsim_command\n",
            "set terminal pngcairo background rgb 'black'\n" + TestGnuplotTheme() + "set output '" + path.string() + "'\nplot x\n"};
        EXPECT_THROW(ExecuteGnuplotCommands(commands, parallel), std::runtime_error);
        ASSERT_TRUE(std::filesystem::exists(path));
        EXPECT_GT(std::filesystem::file_size(path), 100u);
    }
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
    const auto commands = PrepareFaultCountPlotsForTarget(config, "Memory(+Z)", "None", "Depolarizing", "Native",
        testDir, "expectation", "variance", probabilities, {}, exact, {}, {"Memory(+Z)"}, "NIS", 1e-3, 0.99, "0:2", 1e-12);
    ASSERT_EQ(commands.size(), 2u);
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
    EXPECT_GE(dataFiles, 3u);
    ASSERT_NO_THROW(ExecuteGnuplotCommands(commands, true));
    ASSERT_TRUE(std::filesystem::exists(testDir / "expectation.png"));
    ASSERT_TRUE(std::filesystem::exists(testDir / "variance.png"));
    EXPECT_GT(std::filesystem::file_size(testDir / "expectation.png"), 100u);
    EXPECT_GT(std::filesystem::file_size(testDir / "variance.png"), 100u);
}

///////////////////////////////////////////
/// @brief color conversion round-trip
///////////////////////////////////////////
TEST_F(VisualizationTest, ColorConversionRoundTrip) {
    // Test RGB -> HEX -> RGB round trip
    std::tuple<int, int, int> original{123, 45, 67};
    std::string hex = RGBtoHEX(original);
    auto converted = HEXtoRGB(hex);
    
    EXPECT_EQ(std::get<0>(converted), std::get<0>(original));
    EXPECT_EQ(std::get<1>(converted), std::get<1>(original));
    EXPECT_EQ(std::get<2>(converted), std::get<2>(original));
}

///////////////////////////////////////////
/// @brief HSV Conversion Round Trip
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief edge cases for color functions
///////////////////////////////////////////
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
    const std::vector<std::vector<double>> probabilitySeries = {
        {0.0, 1.0, 2.0, 3.0},
        {0.4, 0.3, 0.2, 0.1}};
    const std::unordered_map<std::size_t, double> varianceByFaultCount = {{0, 0.0}, {1, 0.0}};

    const auto range = ComputeSignificantFaultCountRange(
        probabilitySeries,
        varianceByFaultCount,
        {},
        0.99,
        "");

    EXPECT_DOUBLE_EQ(range.first, -0.5);
    EXPECT_DOUBLE_EQ(range.second, 3.5);
}

////////////////////////////////////////////////////////////
/// @brief Verify can aggregate fault count across components requires matching grids.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, CanAggregateFaultCountAcrossComponentsRequiresMatchingGrids) {
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> fitByEstimator;
    exactByEstimator["NIS"]["Random(Unitary|5|1)"] = {{0.0, 1.0, 2.0}, {}, {}, {}, {}, {}};
    exactByEstimator["NIS"]["Random(Unitary|10|1)"] = {{0.0, 1.0, 2.0, 3.0}, {}, {}, {}, {}, {}};

    EXPECT_FALSE(CanAggregateFaultCountAcrossComponents(
        exactByEstimator, fitByEstimator, {"Random(Unitary|5|1)", "Random(Unitary|10|1)"}, {"NIS"}));

    exactByEstimator["NIS"]["Random(Unitary|10|1)"] = {{0.0, 1.0, 2.0}, {}, {}, {}, {}, {}};
    fitByEstimator["NIS"]["Random(Unitary|5|1)"] = {{0.0, 1.0, 2.0}, {}, {}, {}, {}};
    fitByEstimator["NIS"]["Random(Unitary|10|1)"] = {{0.0, 1.0, 2.0}, {}, {}, {}, {}};
    EXPECT_TRUE(CanAggregateFaultCountAcrossComponents(
        exactByEstimator, fitByEstimator, {"Random(Unitary|5|1)", "Random(Unitary|10|1)"}, {"NIS"}));

    fitByEstimator["NIS"]["Random(Unitary|10|1)"] = {{0.0, 1.0, 2.0, 3.0}, {}, {}, {}, {}};
    EXPECT_FALSE(CanAggregateFaultCountAcrossComponents(
        exactByEstimator, fitByEstimator, {"Random(Unitary|5|1)", "Random(Unitary|10|1)"}, {"NIS"}));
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
                (inputStateIndex == 4 && projectionStateIndex == 4) ||
                (inputStateIndex == 5 && projectionStateIndex == 5);
            const std::vector<double> fidelity = {zDiagonal ? 0.0 : 1.0};
            const std::vector<double> lowerCI = {zDiagonal ? 0.0 : 0.99};
            const std::vector<double> upperCI = {zDiagonal ? 0.01 : 1.0};
            const double variance = inputStateIndex == projectionStateIndex ? 0.01 : 0.001;
            fitByEstimator["NIS"][componentConfig] = {
                {0.0},
                fidelity,
                {variance},
                lowerCI,
                upperCI};
            if (referenceComponentConfig.empty()) {
                referenceComponentConfig = componentConfig;
                referenceComponentSeries = fitByEstimator["NIS"][componentConfig];
            }
        }
    }

    AggregateCompositeFaultCountMaps(
        "Memory(WRST)",
        {"NIS"},
        95.0,
        exactByEstimator,
        fitByEstimator);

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
    exactByEstimator["NIS"]["Memory(+X)"] = {
        {0.0, 2.0},
        {0.90, 0.70},
        {1e-6, 1e-6},
        {0.89, 0.69},
        {0.91, 0.71}};
    exactByEstimator["NIS"]["Memory(-X)"] = {
        {0.0, 2.0},
        {0.80, 0.60},
        {1e-6, 1e-6},
        {0.79, 0.59},
        {0.81, 0.61}};

    AggregateCompositeFaultCountMaps(
        "Memory(AVG)",
        {"NIS"},
        95.0,
        exactByEstimator,
        fitByEstimator);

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
        {0.0, 1.0, 2.0},
        {1.0, 0.5, 0.1},
        {0.0, 0.01, 0.02},
        {1.0, 0.4, 0.05},
        {1.0, 0.6, 0.15},
        {0.0, 100.0, 200.0}};
    const std::vector<std::vector<double>> componentB = {
        {1.0, 2.0},
        {0.5, 0.1},
        {0.01, 0.02},
        {0.4, 0.05},
        {0.6, 0.15},
        {80.0, 240.0}};

    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
    exactByEstimator["NIS"]["CircuitA"] = componentA;
    exactByEstimator["NIS"]["CircuitB"] = componentB;

    const auto labels = BuildFaultCountTrialCountLabels(
        exactByEstimator,
        "NIS",
        {"CircuitA", "CircuitB"},
        -0.5,
        2.5);

    ASSERT_EQ(labels.size(), 2u);
    EXPECT_EQ(labels[0].first, 1);
    EXPECT_EQ(labels[0].second, "90");
    EXPECT_EQ(labels[1].first, 2);
    EXPECT_EQ(labels[1].second, "220");
}

////////////////////////////////////////////////////////////
/// @brief Verify build fault count trial count labels skips zero trial strata.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, BuildFaultCountTrialCountLabelsSkipsZeroTrialStrata) {
    const std::vector<std::vector<double>> collated = {
        {0.0, 1.0},
        {1.0, 0.5},
        {0.0, 0.01},
        {1.0, 0.4},
        {1.0, 0.6},
        {0.0, 100.0}};
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
    exactByEstimator["NIS"]["CircuitA"] = collated;

    const auto labels = BuildFaultCountTrialCountLabels(
        exactByEstimator,
        "NIS",
        {"CircuitA"},
        -0.5,
        1.5);

    ASSERT_EQ(labels.size(), 1u);
    EXPECT_EQ(labels[0].first, 1);
    EXPECT_EQ(labels[0].second, "100");
}

////////////////////////////////////////////////////////////
/// @brief Verify sort and filter probability series for fault count bars.
////////////////////////////////////////////////////////////
TEST_F(VisualizationTest, SortAndFilterProbabilitySeriesForFaultCountBars) {
    const std::vector<std::vector<double>> unsortedSeries = {
        {1.0, 2.0, 0.0, 3.0},
        {0.2, 0.3, 0.4, 0.1}};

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
    const std::vector<std::vector<double>> probabilitySeries = {
        {0.0, 1.0, 2.0, 3.0, 4.0},
        {0.5, 0.2, 0.15, 0.1, 0.05}};
    const std::unordered_map<std::size_t, double> varianceByFaultCount = {{0, 0.0}, {1, 0.0}};

    const auto autoRange = ComputeSignificantFaultCountRange(
        probabilitySeries,
        varianceByFaultCount,
        {},
        0.99,
        "");
    EXPECT_DOUBLE_EQ(autoRange.first, -0.5);
    EXPECT_DOUBLE_EQ(autoRange.second, 4.5);

    const auto fixedRange = ComputeSignificantFaultCountRange(
        probabilitySeries,
        varianceByFaultCount,
        {},
        0.99,
        "2:5");
    EXPECT_DOUBLE_EQ(fixedRange.first, 1.5);
    EXPECT_DOUBLE_EQ(fixedRange.second, 5.5);

    const auto topKRange = ComputeSignificantFaultCountRange(
        probabilitySeries,
        varianceByFaultCount,
        {},
        0.99,
        "2");
    EXPECT_DOUBLE_EQ(topKRange.first, -0.5);
    EXPECT_DOUBLE_EQ(topKRange.second, 1.5);

    const std::vector<std::vector<double>> thresholdProbabilitySeries = {
        {0.0, 1.0, 2.0, 3.0, 4.0},
        {0.6, 1e-3, 1e-5, 2e-4, 1e-4}};
    const auto thresholdRange = ComputeSignificantFaultCountRange(
        thresholdProbabilitySeries,
        {},
        {},
        0.99,
        "1e-4");
    EXPECT_DOUBLE_EQ(thresholdRange.first, -0.5);
    EXPECT_DOUBLE_EQ(thresholdRange.second, 3.5);

    EXPECT_THROW(
        ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "8:2"),
        std::invalid_argument);
    EXPECT_THROW(
        ComputeSignificantFaultCountRange(probabilitySeries, varianceByFaultCount, {}, 0.99, "0"),
        std::invalid_argument);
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
        ComputeSignificantFaultCountRange(thresholdProbabilitySeries, {}, {}, 0.99, "0.9"),
        std::invalid_argument);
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
    { std::ofstream data(dataFile); data << values; }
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
        config.plotSize = config.plotExtension == "pdf" ? "8in,5in" : "960,600";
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
                if (firstDark.empty()) firstDark = command;
                else EXPECT_EQ(command, firstDark);
            }
            { std::ofstream script(config.imageFilename + ".gnuplot"); script << command; }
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
    const auto light = BuildRejectionRangesGnuplotCommand("r.png", "r.txt", "Ranges", {{1, "Scheme"}},
        "png", "Channel Infidelity", 0.001, 0.01, false);
    const auto dark = BuildRejectionRangesGnuplotCommand("r.png", "r.txt", "Ranges", {{1, "Scheme"}},
        "png", "Channel Infidelity", 0.001, 0.01, true);
    EXPECT_NE(dark.find("background rgb 'black'"), std::string::npos);
    EXPECT_NE(light.find("background rgb 'white'"), std::string::npos);
    const auto begin = light.find("plot ");
    const auto end = light.find("'' u 1:2");
    EXPECT_EQ(light.substr(begin, end - begin), dark.substr(dark.find("plot "), end - begin));
}
