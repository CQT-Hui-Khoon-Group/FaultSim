////////////////////////////////////////////////////////////
/// @file Operations.hpp
/// @brief Operation-name constants and stabilizer primitive maps.
///
/// Defines the shared instruction vocabulary and the mappings used to expand
/// stabilizer-channel primitives. Inline definitions live in the header so circuit,
/// noise and simulator components use the same operation names.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef OPERATIONS_HPP
#define OPERATIONS_HPP

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief One label for each of the 24 single-qubit Clifford operations, up to global phase.
////////////////////////////////////////////////////////////
inline const std::unordered_set<std::string> SQ_CLIFFORD_OPERATIONS = {
    "I", "X",  "Y",  "Z",  "H",  "HX",  "HY",  "HZ",  "V",  "VX",  "VY",  "VZ",
    "W", "WX", "WY", "WZ", "HW", "HWX", "HWY", "HWZ", "HV", "HVX", "HVY", "HVZ"};

////////////////////////////////////////////////////////////
/// @brief Map of Clifford operations to their inverses.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, std::string> INVERSE_CLIFFORD_OPERATIONS = {
    {"I", "I"},          {"X", "X"},          {"Y", "Y"},       {"Z", "Z"},    {"S", "St"},      {"St", "S"},
    {"SqrtX", "SqrtXt"}, {"SqrtXt", "SqrtX"}, {"H", "H"},       {"HX", "HZ"},  {"HY", "HY"},     {"HZ", "HX"},
    {"V", "W"},          {"VX", "WZ"},        {"VY", "WX"},     {"VZ", "WY"},  {"W", "V"},       {"WX", "VY"},
    {"WY", "VZ"},        {"WZ", "VX"},        {"HV", "HVX"},    {"HVX", "HV"}, {"HVY", "HVY"},   {"HVZ", "HVZ"},
    {"HW", "HWZ"},       {"HWX", "HWX"},      {"HWY", "HWY"},   {"HWZ", "HW"}, {"CNOT", "CNOT"}, {"CX", "CX"},
    {"CY", "CY"},        {"CZ", "CZ"},        {"SWAP", "SWAP"}, {"XCY", "XCY"}};

////////////////////////////////////////////////////////////
/// @brief Primitive execution-order expansions for all-qubit Clifford labels.
///
/// Clifford labels are product names, but circuit cycles execute in time order. For example,
/// @c HX represents @f$H X@f$ and is therefore emitted as @c X then @c H.
/// These expansions mirror @c SimulatorBase call order and are intended for frame/syndrome
/// bookkeeping, not for changing the physical operation labels used by encoded circuits.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, std::vector<std::string>>
    CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS = {
        {"I", {}},
        {"X", {"X"}},
        {"Y", {"Y"}},
        {"Z", {"Z"}},
        {"H", {"H"}},
        {"S", {"S"}},
        {"St", {"St"}},
        {"SqrtX", {"H", "S", "H"}},
        {"SqrtXt", {"H", "St", "H"}},
        {"V", {"H", "St"}},
        {"W", {"H", "St", "H", "St"}},
        {"HX", {"X", "H"}},
        {"HY", {"Y", "H"}},
        {"HZ", {"Z", "H"}},
        {"VX", {"X", "H", "St"}},
        {"VY", {"Y", "H", "St"}},
        {"VZ", {"Z", "H", "St"}},
        {"WX", {"X", "H", "St", "H", "St"}},
        {"WY", {"Y", "H", "St", "H", "St"}},
        {"WZ", {"Z", "H", "St", "H", "St"}},
        {"HV", {"H", "St", "H"}},
        {"HVX", {"X", "H", "St", "H"}},
        {"HVY", {"Y", "H", "St", "H"}},
        {"HVZ", {"Z", "H", "St", "H"}},
        {"HW", {"H", "St", "H", "St", "H"}},
        {"HWX", {"X", "H", "St", "H", "St", "H"}},
        {"HWY", {"Y", "H", "St", "H", "St", "H"}},
        {"HWZ", {"Z", "H", "St", "H", "St", "H"}}};

////////////////////////////////////////////////////////////
/// @brief Nonidentity stabilizer-channel labels: 23 Clifford representatives and six Pauli resets.
////////////////////////////////////////////////////////////
inline const std::vector<std::string> SQ_NI_STABILIZER_OPERATIONS = {
    "X",  "Y",   "Z",   "H",   "HX", "HY",  "HZ",  "V",   "VX", "VY", "VZ", "W",   "WX",  "WY", "WZ",
    "HW", "HWX", "HWY", "HWZ", "HV", "HVX", "HVY", "HVZ", "RX", "RY", "RZ", "R_X", "R_Y", "R_Z"};

////////////////////////////////////////////////////////////
/// @brief Set of all supported single-qubit operations recognized by the simulator.
////////////////////////////////////////////////////////////
inline const std::unordered_set<std::string> SINGLE_QUBIT_OPERATIONS = {
    "I",   "X",   "Y",  "Z",  "S",  "St",  "SqrtX", "SqrtXt", "H",   "HX",  "HY",  "HZ", "V",
    "VX",  "VY",  "VZ", "W",  "WX", "WY",  "WZ",    "HW",     "HWX", "HWY", "HWZ", "HV", "HVX",
    "HVY", "HVZ", "RX", "RY", "RZ", "R_X", "R_Y",   "R_Z",    "MX",  "MY",  "MZ"};

////////////////////////////////////////////////////////////
/// @brief Set of supported two-qubit operations recognized by the simulator.
////////////////////////////////////////////////////////////
inline const std::unordered_set<std::string> TWO_QUBIT_OPERATIONS = {"CNOT", "XCY", "CZ", "CY", "CX", "SWAP"};

////////////////////////////////////////////////////////////
/// @brief Pauli eigenstate label to logical reset primitive for preparation.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, std::string> INITIALIZATION_OPERATIONS =
    {{"+X", "RX"}, {"-X", "R_X"}, {"+Z", "RZ"}, {"-Z", "R_Z"}, {"+Y", "RY"}, {"-Y", "R_Y"}};

////////////////////////////////////////////////////////////
/// @brief Pauli eigenstate label to register-wide Pauli measurement primitive.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, std::string> OBSERVABLE_OPERATIONS =
    {{"+X", "MX"}, {"-X", "MX"}, {"+Z", "MZ"}, {"-Z", "MZ"}, {"+Y", "MY"}, {"-Y", "MY"}};

////////////////////////////////////////////////////////////
/// @brief Logical reset primitive to Pauli axis and plus-eigenvalue.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, std::pair<char, bool>> SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE = {
    {"RZ", {'Z', true}},
    {"R_Z", {'Z', false}},
    {"RX", {'X', true}},
    {"R_X", {'X', false}},
    {"RY", {'Y', true}},
    {"R_Y", {'Y', false}}};

////////////////////////////////////////////////////////////
/// @brief Stabilizer measurement primitive to Pauli basis letter.
////////////////////////////////////////////////////////////
inline const std::unordered_map<std::string, char> SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS = {
    {"MZ", 'Z'},
    {"MX", 'X'},
    {"MY", 'Y'}};

////////////////////////////////////////////////////////////
/// @brief Pauli basis letter to single-qubit measurement primitive name.
////////////////////////////////////////////////////////////
inline const std::unordered_map<char, std::string> SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE = {
    {'Z', "MZ"},
    {'X', "MX"},
    {'Y', "MY"}};

#endif  // OPERATIONS_HPP
