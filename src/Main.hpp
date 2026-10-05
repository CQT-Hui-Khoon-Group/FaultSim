////////////////////////////////////////////////////////////
/// @file Main.hpp
/// @brief Main program function declarations and workflow orchestration for FaultSim.
///
/// Declarations for user interface messaging, simulation workflow orchestration,
/// data collation, visualization, and program lifecycle management.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef MAIN_HPP
#define MAIN_HPP

class Configurator;

////////////////////////////////////////////////////////////
/// @brief Displays a welcome message to the user.
///
/// Suppressed when Quiet() is true.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Welcome(const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Simulates the different parameter permutations.
///
/// Does nothing when simulation is disabled. Resolves composite circuits and encodings,
/// and dispatches to stabilizer fault sampling or direct QuEST evolution.
/// Warns about unsupported decoders and skips configurations with none remaining.
/// Simulation exceptions propagate to the caller.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Simulate(const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Collates the data collected for the specified parameters.
///
/// Does nothing when collation is disabled. Reports individual configuration failures
/// to stderr and continues with the remaining configurations.
/// Reuses fresh concrete results already processed during this invocation across parent
/// configurations, including when forced regeneration is requested.
/// Silently excludes decoders unsupported by any required concrete component.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Collate(const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Graphs the results for the specified parameters.
///
/// Does nothing when visualization is disabled; visualization exceptions propagate.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Visualize(const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Displays a concluding remark.
///
/// Suppressed when Quiet() is true.
////////////////////////////////////////////////////////////
void Conclude();

#endif  // MAIN_HPP
