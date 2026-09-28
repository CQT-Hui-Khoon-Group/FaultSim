////////////////////////////////////////////////////////////
/// @file visualization_test_theme.hpp
/// @brief Shared appearance settings for test-generated figures.
///
/// Supplies the common theme used by test-generated visualization artifacts.
/// Tests request the same background and foreground policy through the production
/// GNUplot theme helper rather than duplicating renderer settings.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef VISUALIZATION_TEST_THEME_HPP
#define VISUALIZATION_TEST_THEME_HPP

#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <sstream>

////////////////////////////////////////////////////////////
/// @brief Test figures use dark mode unless a test explicitly exercises the light theme.
////////////////////////////////////////////////////////////
inline constexpr bool TEST_PLOT_DARK_MODE = true;

////////////////////////////////////////////////////////////
/// @brief Returns foreground defaults for test scripts that select their own terminal.
///
/// The caller supplies its canvas background and any visible legend styling.
///
/// @return GNUplot theme commands for the configured test theme.
////////////////////////////////////////////////////////////
std::string TestGnuplotTheme();

#endif  // VISUALIZATION_TEST_THEME_HPP
