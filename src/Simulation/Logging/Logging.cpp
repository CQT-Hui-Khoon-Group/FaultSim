////////////////////////////////////////////////////////////
/// @file Logging.cpp
/// @brief Defines the global verbosity level for logging messages.
///
/// This file contains the definition of the global variable `LOGGING`, which determines the current verbosity level
/// for logging messages in the program. By default, the verbosity level is set to `INFO`, enabling standard
/// informational messages.
/// The verbosity can be modified at runtime (e.g., via command-line arguments or configuration files) to control the
/// amount of output.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Logging.hpp"

Logging LOGGING = Logging::INFO;

bool Quiet() {
  return LOGGING == Logging::NONE;
}

bool Verbose() {
  return LOGGING == Logging::VERBOSE;
}
