////////////////////////////////////////////////////////////
/// @file Types.hpp
/// @brief Shared circuit, fault, Pauli, and trial data types.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef TYPES_HPP
#define TYPES_HPP

#include <Simulation/Utility/Numeric.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

////////////////////////////////////////////
/// @brief Alias for representing qubit coordinates.
////////////////////////////////////////////
using QubitCoordinates = std::vector<std::uint16_t>;

////////////////////////////////////////////
/// @brief Encodes a non-negative flat qubit index as base-65536 limbs.
///
/// @param flatIndex Flat physical qubit index.
/// @return Encoded coordinate vector.
////////////////////////////////////////////
QubitCoordinates EncodeFlatQubitIndex(std::uint64_t flatIndex);

////////////////////////////////////////////
/// @brief Recovers a flat index from coordinates produced by EncodeFlatQubitIndex.
///
/// @param coords Limb vector from EncodeFlatQubitIndex.
/// @return The encoded non-negative index.
////////////////////////////////////////////
std::uint64_t DecodeFlatQubitIndex(const QubitCoordinates& coords);

////////////////////////////////////////////
/// @brief A single instruction cycle keyed by operation token.
////////////////////////////////////////////
using InstructionCycle = std::unordered_map<std::string, std::vector<QubitCoordinates>>;

////////////////////////////////////////////
/// @brief Full circuit layout as a sequence of instruction cycles.
////////////////////////////////////////////
using CircuitLayout = std::vector<InstructionCycle>;

////////////////////////////////////////////
/// @brief Represents an n-qubit Pauli eigenstate for stabilizer simulation.
////////////////////////////////////////////
using PauliEigenstate = std::map<QubitCoordinates, std::pair<char, bool>>;

////////////////////////////////////////////
/// @brief Represents an n-qubit Pauli operator for stabilizer simulation.
////////////////////////////////////////////
using PauliOperator = std::pair<bool, std::map<QubitCoordinates, char>>;

////////////////////////////////////////////////////////////
/// @brief Hash specialization for PauliEigenstate.
////////////////////////////////////////////////////////////
template <>
struct std::hash<PauliEigenstate> {
  std::size_t operator()(const PauliEigenstate& m) const noexcept;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for PauliOperator.
////////////////////////////////////////////////////////////
template <>
struct std::hash<PauliOperator> {
  std::size_t operator()(const PauliOperator& p) const noexcept;
};

////////////////////////////////////////////
/// @brief Schedule for executing a stabilizer measurement.
////////////////////////////////////////////
using StabilizerSchedule =
    std::vector<std::tuple<std::uint64_t, char, std::vector<QubitCoordinates>, std::vector<QubitCoordinates>>>;

////////////////////////////////////////////
/// @brief Represents a stabilizer generator definition.
////////////////////////////////////////////
using Stabilizer = std::tuple<
    std::vector<QubitCoordinates>,
    std::vector<QubitCoordinates>,
    std::vector<StabilizerSchedule>>;

////////////////////////////////////////////////////////////
/// @struct CircuitLocation
/// @brief Identifies a physical circuit location of an operation.
////////////////////////////////////////////////////////////
struct CircuitLocation {
    std::uint64_t cycleIndex = 0;
    std::string operationType;
    std::vector<QubitCoordinates> qubits;

    bool operator==(const CircuitLocation& rhs) const;
    bool operator<(const CircuitLocation& rhs) const;
    bool operator>(const CircuitLocation& rhs) const;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for CircuitLocation.
////////////////////////////////////////////////////////////
template <>
struct std::hash<CircuitLocation> {
  std::size_t operator()(const CircuitLocation& loc) const;
};

////////////////////////////////////////////////////////////
/// @struct FaultOperation
/// @brief Represents a sampled fault operation together with its channel metadata.
////////////////////////////////////////////////////////////
struct FaultOperation {
    std::string operationLabel;
    std::uint8_t channelIndex = 0;
    double configuredInfidelity = 1.0;
};

////////////////////////////////////////////////////////////
/// @brief Detector identity used by decoders.
////////////////////////////////////////////////////////////
using Detector = std::unordered_map<QubitCoordinates, std::vector<std::uint64_t>>;

////////////////////////////////////////////////////////////
/// @struct FaultOutcome
/// @brief Represents one possible effect branch of a physical fault event.
////////////////////////////////////////////////////////////
struct FaultOutcome {
    double probability = 0.0;
    std::vector<Detector> detectors;
    std::unordered_map<QubitCoordinates, std::vector<char>> observables;
};

////////////////////////////////////////////////////////////
/// @struct FaultEvent
/// @brief Describes detector and logical effects of one physical fault.
////////////////////////////////////////////////////////////
struct FaultEvent {
    std::string faultOperationType;
    CircuitLocation circuitLocation;
    std::vector<FaultOutcome> outcomes;
};

////////////////////////////////////////////////////////////
/// @brief Sampled fault configuration grouped by noisy cycle index.
////////////////////////////////////////////////////////////
using SampledFaultConfiguration = std::unordered_map<
    std::uint64_t,
    std::pair<
        std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>,
        std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>>>;

////////////////////////////////////////////////////////////
/// @struct TrialData
/// @brief Stores the output of a single Monte Carlo trial in the simulation.
////////////////////////////////////////////////////////////
struct TrialData {
    double trialWeight;
    double trialExpectation;
    std::uint64_t numRejections = 0;
    std::vector<SampledFaultConfiguration> trialFaultConfiguration;

    void SetFaultConfiguration(const SampledFaultConfiguration& faultConfiguration);
    double GetNumConfigs() const;
    std::ostream& Write(std::ostream& out) const;
    std::istream& Read(std::istream& in);
};

////////////////////////////////////////////////////////////
/// @struct FaultEntry
/// @brief Represents a single fault event in a quantum circuit.
////////////////////////////////////////////////////////////
struct FaultEntry {
    std::uint64_t cycleIndex = 0;
    std::string operationType;
    std::vector<QubitCoordinates> qubits;
    std::vector<std::string> faultType;
    double faultWeight;
};

////////////////////////////////////////////////////////////
/// @struct FaultEdgeData
/// @brief Represents fault data associated with an edge in a decoding graph.
////////////////////////////////////////////////////////////
struct FaultEdgeData {
    std::vector<FaultEntry> faultEntries;

    operator double() const;
    bool operator<(const FaultEdgeData& other) const;
    bool operator==(const FaultEdgeData& other) const;
    bool operator>(const FaultEdgeData& other) const;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for stabilizer gate tuples.
////////////////////////////////////////////////////////////
template <>
struct std::hash<std::tuple<std::uint64_t, std::string, std::vector<std::uint16_t>, std::vector<std::uint16_t>>> {
  std::size_t operator()(const std::tuple<std::uint64_t, std::string, std::vector<std::uint16_t>, std::vector<std::uint16_t>>& t) const;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for Stabilizer.
////////////////////////////////////////////////////////////
template <>
struct std::hash<Stabilizer> {
  std::size_t operator()(const Stabilizer& stab) const;
};

#endif  // TYPES_HPP
