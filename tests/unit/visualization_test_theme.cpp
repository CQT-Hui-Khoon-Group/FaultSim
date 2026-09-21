////////////////////////////////////////////////////////////
/// @file visualization_test_theme.cpp
/// @brief Shared appearance settings for test-generated figures.
///
/// Supplies the common theme used by test-generated visualization artifacts.
/// Tests request the same background and foreground policy through the production
/// GNUplot theme helper rather than duplicating renderer settings.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "../visualization_test_theme.hpp"

std::string TestGnuplotTheme() {
  std::ostringstream theme;
  WriteGnuplotTheme(theme, TEST_PLOT_DARK_MODE);
  return theme.str();
}
