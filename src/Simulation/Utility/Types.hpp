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

////////////////////////////////////////////////////////////
/// @enum NoisePlacement
/// @brief Configured placement of noise relative to ordinary ideal operations.
///
/// Reset and measurement operations override this configured default: resets
/// are always followed by noise and measurements are always preceded by noise.
////////////////////////////////////////////////////////////
enum class NoisePlacement {
  /// Apply noise immediately before an ordinary ideal operation.
  before,
  /// Apply noise immediately after an ordinary ideal operation.
  after
};

////////////////////////////////////////////////////////////
/// @brief Parses a configured noise-placement value.
///
/// Parsing is case-insensitive and trims surrounding whitespace, but accepts
/// only @c Before and @c After.
///
/// @param value Configuration value to parse.
/// @return Parsed noise placement.
/// @throws std::invalid_argument If @p value is unsupported.
////////////////////////////////////////////////////////////
NoisePlacement ParseNoisePlacement(const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Returns the canonical configuration/display value for a placement.
///
/// @param noisePlacement Placement to format.
/// @return @c Before or @c After.
/// @throws std::invalid_argument If @p noisePlacement is not a supported enumerator.
////////////////////////////////////////////////////////////
std::string NoisePlacementToString(NoisePlacement noisePlacement);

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
///
/// Combines the ordered coordinate, Pauli axis, and sign entries so Pauli
/// eigenstate maps can be used in unordered containers.
////////////////////////////////////////////////////////////
template <>
struct std::hash<PauliEigenstate> {
  ////////////////////////////////////////////////////////////
  /// @brief Hashes a Pauli eigenstate map.
  ///
  /// @param m Eigenstate map to hash.
  /// @return Combined hash value.
  ////////////////////////////////////////////////////////////
  std::size_t operator()(const PauliEigenstate& m) const noexcept;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for PauliOperator.
///
/// Includes the operator sign and each non-identity coordinate/axis pair in a
/// deterministic order.
////////////////////////////////////////////////////////////
template <>
struct std::hash<PauliOperator> {
  ////////////////////////////////////////////////////////////
  /// @brief Hashes a Pauli operator.
  ///
  /// @param p Pauli operator to hash.
  /// @return Combined hash value.
  ////////////////////////////////////////////////////////////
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
///
/// The tuple is used as a stable key for localized noise, sampled faults, and
/// decoding metadata.
////////////////////////////////////////////////////////////
struct CircuitLocation {
    ////////////////////////////////////////////////////////////
    /// @brief Instruction-cycle index containing the operation.
    ////////////////////////////////////////////////////////////
    std::uint64_t cycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Operation label at this location.
    ////////////////////////////////////////////////////////////
    std::string operationType;

    ////////////////////////////////////////////////////////////
    /// @brief Physical or logical qubit coordinates targeted by the operation.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> qubits;

    ////////////////////////////////////////////////////////////
    /// @brief Compares circuit locations for equality.
    ///
    /// @param rhs Location to compare against.
    /// @return True if cycle, operation type, and qubits match.
    ////////////////////////////////////////////////////////////
    bool operator==(const CircuitLocation& rhs) const;
    ////////////////////////////////////////////////////////////
    /// @brief Lexicographic ordering for maps and sets.
    ///
    /// @param rhs Location to compare against.
    /// @return True if this location sorts before @p rhs.
    ////////////////////////////////////////////////////////////
    bool operator<(const CircuitLocation& rhs) const;
    ////////////////////////////////////////////////////////////
    /// @brief Reverse lexicographic ordering for maps and sets.
    ///
    /// @param rhs Location to compare against.
    /// @return True if this location sorts after @p rhs.
    ////////////////////////////////////////////////////////////
    bool operator>(const CircuitLocation& rhs) const;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for CircuitLocation.
///
/// Combines the cycle index, operation label, and coordinate list so locations
/// can key unordered decoder/localization maps.
////////////////////////////////////////////////////////////
template <>
struct std::hash<CircuitLocation> {
  ////////////////////////////////////////////////////////////
  /// @brief Hashes a circuit location.
  ///
  /// @param loc Circuit location to hash.
  /// @return Combined hash value.
  ////////////////////////////////////////////////////////////
  std::size_t operator()(const CircuitLocation& loc) const;
};

////////////////////////////////////////////////////////////
/// @struct FaultOperation
/// @brief Represents a sampled fault operation together with its channel metadata.
///
/// Carries the concrete operation token inserted into a circuit plus the channel
/// information needed to recover its sampling probability.
////////////////////////////////////////////////////////////
struct FaultOperation {
    ////////////////////////////////////////////////////////////
    /// @brief Operation label for the sampled fault branch.
    ////////////////////////////////////////////////////////////
    std::string operationLabel;

    ////////////////////////////////////////////////////////////
    /// @brief Index of the channel component that produced this operation.
    ////////////////////////////////////////////////////////////
    std::uint8_t channelIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Configured physical-metric value used when sampling this branch.
    ////////////////////////////////////////////////////////////
    double configuredPhysicalMetricValue = 1.0;
};

////////////////////////////////////////////////////////////
/// @brief Detector identity used by decoders.
////////////////////////////////////////////////////////////
using Detector = std::unordered_map<QubitCoordinates, std::vector<std::uint64_t>>;

////////////////////////////////////////////////////////////
/// @struct FaultOutcome
/// @brief Represents one possible effect branch of a physical fault event.
///
/// Each outcome stores its probability together with the detector flips and
/// logical-observable flips caused by that branch.
////////////////////////////////////////////////////////////
struct FaultOutcome {
    ////////////////////////////////////////////////////////////
    /// @brief Probability of this branch conditioned on the parent fault.
    ////////////////////////////////////////////////////////////
    double probability = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Detector sets toggled by this outcome.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> detectors;

    ////////////////////////////////////////////////////////////
    /// @brief Logical observable flips keyed by qubit coordinate.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>> observables;
};

////////////////////////////////////////////////////////////
/// @struct FaultEvent
/// @brief Describes detector and logical effects of one physical fault.
///
/// Used by decoder graph construction to attach all outcome branches to a
/// concrete circuit location.
////////////////////////////////////////////////////////////
struct FaultEvent {
    ////////////////////////////////////////////////////////////
    /// @brief Fault operation label for this event.
    ////////////////////////////////////////////////////////////
    std::string faultOperationType;

    ////////////////////////////////////////////////////////////
    /// @brief Circuit location where the fault occurs.
    ////////////////////////////////////////////////////////////
    CircuitLocation circuitLocation;

    ////////////////////////////////////////////////////////////
    /// @brief Possible detector/logical outcomes for the event.
    ////////////////////////////////////////////////////////////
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
///
/// Holds the trial estimator values and any sampled fault configurations needed
/// for replay or later importance reweighting.
////////////////////////////////////////////////////////////
struct TrialData {
    ////////////////////////////////////////////////////////////
    /// @brief Importance weight assigned to the trial.
    ////////////////////////////////////////////////////////////
    double trialWeight;

    ////////////////////////////////////////////////////////////
    /// @brief Logical expectation contribution measured for the trial.
    ////////////////////////////////////////////////////////////
    double trialExpectation;

    ////////////////////////////////////////////////////////////
    /// @brief Number of rejection-sampling attempts before accepting the trial.
    ////////////////////////////////////////////////////////////
    std::uint64_t numRejections = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Sampled fault configurations recorded for this trial.
    ////////////////////////////////////////////////////////////
    std::vector<SampledFaultConfiguration> trialFaultConfiguration;

    ////////////////////////////////////////////////////////////
    /// @brief Appends a sampled fault configuration to this trial.
    ///
    /// @param faultConfiguration Sampled fault configuration to record.
    ////////////////////////////////////////////////////////////
    void SetFaultConfiguration(const SampledFaultConfiguration& faultConfiguration);
    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of sampled configurations stored for the trial.
    ///
    /// @return Number of recorded sampled fault configurations.
    ////////////////////////////////////////////////////////////
    double GetNumConfigs() const;
    ////////////////////////////////////////////////////////////
    /// @brief Serializes this trial record to a stream.
    ///
    /// @param out Output stream.
    /// @return Reference to @p out after writing.
    ////////////////////////////////////////////////////////////
    std::ostream& Write(std::ostream& out) const;
    ////////////////////////////////////////////////////////////
    /// @brief Deserializes this trial record from a stream.
    ///
    /// @param in Input stream.
    /// @return Reference to @p in after reading.
    ////////////////////////////////////////////////////////////
    std::istream& Read(std::istream& in);
};

////////////////////////////////////////////////////////////
/// @struct FaultEntry
/// @brief Represents a single fault event in a quantum circuit.
///
/// Flattened form written to logs or edge metadata for human-readable fault
/// provenance.
////////////////////////////////////////////////////////////
struct FaultEntry {
    ////////////////////////////////////////////////////////////
    /// @brief Instruction-cycle index where the fault was inserted.
    ////////////////////////////////////////////////////////////
    std::uint64_t cycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Operation label at the faulted circuit location.
    ////////////////////////////////////////////////////////////
    std::string operationType;

    ////////////////////////////////////////////////////////////
    /// @brief Qubit coordinates targeted by the faulted operation.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> qubits;

    ////////////////////////////////////////////////////////////
    /// @brief Fault operation labels applied at the location.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> faultType;

    ////////////////////////////////////////////////////////////
    /// @brief Edge or event weight associated with the fault.
    ////////////////////////////////////////////////////////////
    double faultWeight;
};

////////////////////////////////////////////////////////////
/// @struct FaultEdgeData
/// @brief Represents fault data associated with an edge in a decoding graph.
///
/// The scalar conversion exposes the edge weight used by ordering and graph
/// algorithms while retaining the contributing fault entries.
////////////////////////////////////////////////////////////
struct FaultEdgeData {
    ////////////////////////////////////////////////////////////
    /// @brief Fault entries contributing to this decoding-graph edge.
    ////////////////////////////////////////////////////////////
    std::vector<FaultEntry> faultEntries;

    ////////////////////////////////////////////////////////////
    /// @brief Converts edge metadata to its scalar weight proxy.
    ///
    /// @return Weight used for edge ordering and graph algorithms.
    ////////////////////////////////////////////////////////////
    operator double() const;
    ////////////////////////////////////////////////////////////
    /// @brief Orders edge data by its scalar weight proxy.
    ///
    /// @param other Edge data to compare against.
    /// @return True if this edge data sorts before @p other.
    ////////////////////////////////////////////////////////////
    bool operator<(const FaultEdgeData& other) const;
    ////////////////////////////////////////////////////////////
    /// @brief Compares edge data by its scalar weight proxy.
    ///
    /// @param other Edge data to compare against.
    /// @return True if this edge data equals @p other.
    ////////////////////////////////////////////////////////////
    bool operator==(const FaultEdgeData& other) const;
    ////////////////////////////////////////////////////////////
    /// @brief Reverse-orders edge data by its scalar weight proxy.
    ///
    /// @param other Edge data to compare against.
    /// @return True if this edge data sorts after @p other.
    ////////////////////////////////////////////////////////////
    bool operator>(const FaultEdgeData& other) const;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for stabilizer gate tuples.
///
/// Combines the cycle, operation label, and two coordinate vectors used to key
/// stabilizer schedule entries.
////////////////////////////////////////////////////////////
template <>
struct std::hash<std::tuple<std::uint64_t, std::string, std::vector<std::uint16_t>, std::vector<std::uint16_t>>> {
  ////////////////////////////////////////////////////////////
  /// @brief Hashes a stabilizer gate tuple.
  ///
  /// @param t Stabilizer gate tuple to hash.
  /// @return Combined hash value.
  ////////////////////////////////////////////////////////////
  std::size_t operator()(const std::tuple<std::uint64_t, std::string, std::vector<std::uint16_t>, std::vector<std::uint16_t>>& t) const;
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for Stabilizer.
///
/// Hashes the data-qubit list, ancillary-qubit list, and scheduled measurement
/// rounds that define a stabilizer.
////////////////////////////////////////////////////////////
template <>
struct std::hash<Stabilizer> {
  ////////////////////////////////////////////////////////////
  /// @brief Hashes a stabilizer definition.
  ///
  /// @param stab Stabilizer tuple to hash.
  /// @return Combined hash value.
  ////////////////////////////////////////////////////////////
  std::size_t operator()(const Stabilizer& stab) const;
};

#endif  // TYPES_HPP
