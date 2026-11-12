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
/// Does nothing when simulation is disabled. Resolves composite circuits and encodings, and dispatches
/// StabilizerState runs to fault-count sampling and other backends to direct channel simulation.
/// In verbose mode, warns about registered decoders an encoding does not support; skips configurations with no
/// supported decoder remaining. An unknown decoder name and simulation exceptions propagate to the caller.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Simulate(const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Collates the data collected for the specified parameters.
///
/// Does nothing when collation is disabled or when every sweep factor is CircuitDiagrams. Reports individual
/// configuration failures to stderr and continues with the remaining configurations.
/// Reuses fresh concrete direct-backend results already processed during this invocation across parent
/// configurations, including when forced regeneration is requested; StabilizerState results are rebuilt each
/// time they are requested.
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
