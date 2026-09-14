////////////////////////////////////////////////////////////
/// @file visualization_test_theme.hpp
/// @brief Shared default appearance for test-generated figures.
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
/// The caller supplies its canvas background and any visible legend styling.
////////////////////////////////////////////////////////////
inline std::string TestGnuplotTheme() {
  std::ostringstream theme;
  WriteGnuplotTheme(theme, TEST_PLOT_DARK_MODE);
  return theme.str();
}

#endif  // VISUALIZATION_TEST_THEME_HPP
