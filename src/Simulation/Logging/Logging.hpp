////////////////////////////////////////////////////////////
/// @file Logging.hpp
/// @brief Defines logging levels and utility functions for the program.
///
/// This file declares the `Logging` enum class, global verbosity variables,
/// and utility functions for controlling log output.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef LOGGING_HPP
#define LOGGING_HPP

#include <filesystem>
#include <iostream>
#include <sstream>

////////////////////////////////////////////////////////////
/// Global path for saving log files or simulation output directories
////////////////////////////////////////////////////////////
extern std::filesystem::path LOGGING_PATH;

////////////////////////////////////////////////////////////
/// @enum Logging
/// @brief Enumeration for different levels of logging verbosity.
///
/// The Logging enum class defines the supported verbosity levels for runtime messages.
////////////////////////////////////////////////////////////
enum class Logging {
  /// Suppresses normal log output.
  NONE,
  /// Emits standard informational messages.
  INFO,
  /// Emits detailed diagnostic messages.
  VERBOSE };

////////////////////////////////////////////////////////////
/// Global verbosity level controlling runtime logging output
////////////////////////////////////////////////////////////
extern Logging LOGGING;

////////////////////////////////////////////////////////////
/// @brief Checks if the logging level is set to `NONE`.
/// @return true if the logging level is `NONE`, false otherwise.
////////////////////////////////////////////////////////////
bool Quiet();

////////////////////////////////////////////////////////////
/// @brief Checks if the logging level is set to `VERBOSE`.
/// @return true if the logging level is `VERBOSE`, false otherwise.
////////////////////////////////////////////////////////////
bool Verbose();

#endif  // LOGGING_HPP
