////////////////////////////////////////////////////////////
/// @file Main.hpp
/// @brief Main program function declarations and workflow orchestration for FaultSim.
///
/// Declarations for user interface messaging, simulation workflow orchestration,
/// data collation, visualization, and program lifecycle management.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef MAIN_HPP
#define MAIN_HPP

class Configurator;

////////////////////////////////////////////////////////////
/// @brief Displays a welcome message to the user.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Welcome(
    const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Simulates the different parameter permutations.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Simulate(
    const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Collates the data collected for the specified parameters.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Collate(
    const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Graphs the results for the specified parameters.
///
/// @param cfg Configuration object containing all parameters for the simulation.
////////////////////////////////////////////////////////////
void Visualize(
    const Configurator& cfg);

////////////////////////////////////////////////////////////
/// @brief Displays a concluding remark.
////////////////////////////////////////////////////////////
void Conclude();

#endif // MAIN_HPP
