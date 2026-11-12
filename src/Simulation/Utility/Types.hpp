////////////////////////////////////////////////////////////
/// @file Types.hpp
/// @brief Shared circuit, fault, Pauli, and trial data types.
///
/// Defines the common coordinate, circuit, Pauli, fault-event and trial records
/// shared by simulation, persistence and replay. Associated conversions and
/// serialization helpers preserve their sign, ordering and measurement conventions.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef TYPES_HPP
#define TYPES_HPP

#include <Simulation/Utility/Numeric.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Covariance of component estimators, keyed by physical parameter and context pair.
////////////////////////////////////////////////////////////
using ComponentCovariances = std::map<double, std::map<std::pair<std::string, std::string>, double>>;

////////////////////////////////////////////////////////////
/// @brief Resampled draws of component estimates, keyed by physical parameter and component.
///
/// Each component's draws come from its own resampling. Memory::AggregateData() combines separately simulated
/// components draw by draw in their stored order and pairs jointly simulated components' draws by rank.
////////////////////////////////////////////////////////////
using ComponentDraws = std::map<double, std::map<std::string, std::vector<double>>>;

////////////////////////////////////////////////////////////
/// @brief Sweep-factor attribute name with group key -> concrete identifier -> attribute value.
////////////////////////////////////////////////////////////
using SweepFactorInfo =
    std::pair<std::string, std::unordered_map<std::string, std::unordered_map<std::string, double>>>;

////////////////////////////////////////////////////////////
/// @enum NoisePlacement
/// @brief Configured placement of noise relative to ordinary ideal operations.
///
/// For locations selected as noisy, reset and measurement operations override this
/// default: reset noise follows the reset and measurement noise precedes measurement.
////////////////////////////////////////////////////////////
enum class NoisePlacement {
  ////////////////////////////////////////////////////////////
  /// @brief Noise is applied immediately before an ordinary ideal operation.
  ////////////////////////////////////////////////////////////
  BEFORE,

  ////////////////////////////////////////////////////////////
  /// @brief Noise is applied immediately after an ordinary ideal operation.
  ////////////////////////////////////////////////////////////
  AFTER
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

////////////////////////////////////////////////////////////
/// @brief Alias for representing qubit coordinates.
////////////////////////////////////////////////////////////
using QubitCoordinates = std::vector<std::uint16_t>;

////////////////////////////////////////////////////////////
/// @brief Encodes a non-negative flat qubit index as least-significant-first base-65536 limbs.
///
/// @param flatIndex Flat physical qubit index.
/// @return Encoded coordinate vector.
////////////////////////////////////////////////////////////
QubitCoordinates EncodeFlatQubitIndex(std::uint64_t flatIndex);

////////////////////////////////////////////////////////////
/// @brief Recovers a flat index from coordinates produced by EncodeFlatQubitIndex.
///
/// @param coords Limb vector from EncodeFlatQubitIndex.
/// @pre At most four limbs; this bound is not checked.
/// @return The encoded non-negative index.
////////////////////////////////////////////////////////////
std::uint64_t DecodeFlatQubitIndex(const QubitCoordinates& coords);

////////////////////////////////////////////////////////////
/// @brief A single instruction cycle ordered by operation token.
///
/// Each vector concatenates operation operands; multi-qubit gates use consecutive
/// arity-sized groups in their defined operand order.
/// Stable traversal preserves localized fault indices and seeded measurement order
/// when a circuit is reconstructed from its saved representation.
////////////////////////////////////////////////////////////
using InstructionCycle = std::map<std::string, std::vector<QubitCoordinates>>;

////////////////////////////////////////////////////////////
/// @brief Full circuit layout as a sequence of instruction cycles.
////////////////////////////////////////////////////////////
using CircuitLayout = std::vector<InstructionCycle>;

////////////////////////////////////////////////////////////
/// @brief Product Pauli eigenstate keyed by qubit coordinate.
///
/// Each value stores the Pauli axis and whether its eigenvalue is positive (true: +1, false: -1).
////////////////////////////////////////////////////////////
using PauliEigenstate = std::map<QubitCoordinates, std::pair<char, bool>>;

////////////////////////////////////////////////////////////
/// @brief Signed Pauli product with a global sign bit and coordinate-to-axis map.
///
/// The sign bit is false for +1 and true for -1; omitted coordinates act as identity.
/// Imaginary global phases are not represented.
////////////////////////////////////////////////////////////
using PauliOperator = std::pair<bool, std::map<QubitCoordinates, char>>;

////////////////////////////////////////////////////////////
/// @struct ProjectHash< PauliEigenstate >
/// @brief Hash specialization for PauliEigenstate.
///
/// Combines the ordered coordinate, Pauli axis, and sign entries so Pauli
/// eigenstate maps can be used in unordered containers.
////////////////////////////////////////////////////////////
template <>
struct ProjectHash<PauliEigenstate> {
    ////////////////////////////////////////////////////////////
    /// @brief Hashes a Pauli eigenstate map.
    ///
    /// @param m Eigenstate map to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const PauliEigenstate& m) const noexcept;
};

////////////////////////////////////////////////////////////
/// @struct ProjectHash< PauliOperator >
/// @brief Hash specialization for PauliOperator.
///
/// Includes the operator sign and every stored coordinate/axis pair in a
/// deterministic order.
////////////////////////////////////////////////////////////
template <>
struct ProjectHash<PauliOperator> {
    ////////////////////////////////////////////////////////////
    /// @brief Hashes a Pauli operator.
    ///
    /// @param p Pauli operator to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const PauliOperator& p) const noexcept;
};

////////////////////////////////////////////////////////////
/// @brief Set of qubit coordinates.
////////////////////////////////////////////////////////////
using QubitSet = std::unordered_set<QubitCoordinates, ProjectHash<QubitCoordinates>>;

////////////////////////////////////////////////////////////
/// @brief Pauli correction letters keyed by qubit coordinate.
////////////////////////////////////////////////////////////
using QubitPauliCorrections = std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>;

////////////////////////////////////////////////////////////
/// @brief Measurement outcome values keyed by qubit coordinate.
////////////////////////////////////////////////////////////
using QubitOutcomes = std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>;

////////////////////////////////////////////////////////////
/// @brief Logical initializations mapped to their (observable, component circuit id) rows.
////////////////////////////////////////////////////////////
using CircuitConfigurationMap = std::unordered_map<
    PauliEigenstate,
    std::vector<std::pair<PauliOperator, std::string>>,
    ProjectHash<PauliEigenstate>>;

////////////////////////////////////////////////////////////
/// @brief Schedule for executing a stabilizer measurement.
///
/// Each entry contains a cycle index, operation character, control coordinates,
/// and target coordinates, in that order.
////////////////////////////////////////////////////////////
using StabilizerSchedule =
    std::vector<std::tuple<std::uint64_t, char, std::vector<QubitCoordinates>, std::vector<QubitCoordinates>>>;

////////////////////////////////////////////////////////////
/// @brief Represents a stabilizer generator definition.
///
/// Contains ancillary coordinates, data coordinates, and candidate measurement schedules,
/// in that order.
////////////////////////////////////////////////////////////
using Stabilizer =
    std::tuple<std::vector<QubitCoordinates>, std::vector<QubitCoordinates>, std::vector<StabilizerSchedule>>;

////////////////////////////////////////////////////////////
/// @brief Stabilizer gate key: cycle index, operation label and two coordinate vectors.
////////////////////////////////////////////////////////////
using StabilizerGate = std::tuple<std::uint64_t, std::string, std::vector<std::uint16_t>, std::vector<std::uint16_t>>;

////////////////////////////////////////////////////////////
/// @struct CircuitLocation
/// @brief Identifies a physical circuit location of an operation.
///
/// The record is used as a stable key for localized noise, sampled faults, and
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
    /// @brief Orders locations by cycle index only.
    ///
    /// Locations in the same cycle compare equivalent regardless of operation or qubits.
    ///
    /// @param rhs Location to compare against.
    /// @return True if this location sorts before @p rhs.
    ////////////////////////////////////////////////////////////
    bool operator<(const CircuitLocation& rhs) const;

    ////////////////////////////////////////////////////////////
    /// @brief Compares cycle indices in the opposite direction to operator<.
    ///
    /// @param rhs Location to compare against.
    /// @return True if this location sorts after @p rhs.
    ////////////////////////////////////////////////////////////
    bool operator>(const CircuitLocation& rhs) const;
};

////////////////////////////////////////////////////////////
/// @struct std::hash< CircuitLocation >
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
/// @enum DetectorFamily
/// @brief Stabilizer-check family associated with a detector.
///
/// Matching decoders use the family to keep Calderbank-Shor-Steane (CSS) detector subgraphs disjoint while
/// retaining their common parent @c FaultOutcome for correlated inference. Non-CSS encodings may use
/// @c GENERIC.
////////////////////////////////////////////////////////////
enum class DetectorFamily : std::uint8_t {
  ////////////////////////////////////////////////////////////
  /// @brief Detector without a code-specific CSS family.
  ////////////////////////////////////////////////////////////
  GENERIC,

  ////////////////////////////////////////////////////////////
  /// @brief Detector formed from an X-type stabilizer check; it detects Z-type data errors.
  ////////////////////////////////////////////////////////////
  X_CHECK,

  ////////////////////////////////////////////////////////////
  /// @brief Detector formed from a Z-type stabilizer check; it detects X-type data errors.
  ////////////////////////////////////////////////////////////
  Z_CHECK
};

////////////////////////////////////////////////////////////
/// @brief Converts a detector family to its canonical serialized name.
///
/// @param family Detector family to format.
/// @return One of @c Generic, @c XCheck, or @c ZCheck.
/// @throws std::invalid_argument If @p family is not a supported enumerator.
////////////////////////////////////////////////////////////
std::string DetectorFamilyToString(DetectorFamily family);

////////////////////////////////////////////////////////////
/// @brief Parses a canonical serialized detector-family name.
///
/// @param value Exact family name produced by @c DetectorFamilyToString.
/// @return Parsed detector family.
/// @throws std::invalid_argument If @p value is not a supported family name.
////////////////////////////////////////////////////////////
DetectorFamily ParseDetectorFamily(const std::string& value);

////////////////////////////////////////////////////////////
/// @struct Detector
/// @brief Detector identity together with its check family.
///
/// Families let graph decoders project correlated outcomes into compatible
/// matching graphs without discarding the original joint FaultOutcome.
////////////////////////////////////////////////////////////
struct Detector {
    ////////////////////////////////////////////////////////////
    /// @brief Qubit/cycle components that uniquely identify the detector event.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<std::uint64_t>, ProjectHash<QubitCoordinates>> components;

    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer-check family that owns this detector.
    ////////////////////////////////////////////////////////////
    DetectorFamily family = DetectorFamily::GENERIC;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs an empty generic detector.
    ////////////////////////////////////////////////////////////
    Detector() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a generic detector from map-compatible component entries.
    ///
    /// Accepts the same initializer-list syntax as a coordinate-to-cycle map.
    /// Set @c family explicitly when constructing a CSS detector.
    ///
    /// @param entries Qubit coordinates and associated measurement-cycle indices.
    ////////////////////////////////////////////////////////////
    Detector(std::initializer_list<std::pair<QubitCoordinates, std::vector<std::uint64_t>>> entries);

    ////////////////////////////////////////////////////////////
    /// @brief Returns a mutable iterator to the first detector component.
    ///
    /// @return Mutable component iterator.
    ////////////////////////////////////////////////////////////
    decltype(components)::iterator begin();

    ////////////////////////////////////////////////////////////
    /// @brief Returns a constant iterator to the first detector component.
    ///
    /// @return Constant component iterator.
    ////////////////////////////////////////////////////////////
    decltype(components)::const_iterator begin() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns a mutable past-the-end component iterator.
    ///
    /// @return Mutable past-the-end iterator.
    ////////////////////////////////////////////////////////////
    decltype(components)::iterator end();

    ////////////////////////////////////////////////////////////
    /// @brief Returns a constant past-the-end component iterator.
    ///
    /// @return Constant past-the-end iterator.
    ////////////////////////////////////////////////////////////
    decltype(components)::const_iterator end() const;

    ////////////////////////////////////////////////////////////
    /// @brief Finds a mutable component by qubit coordinate.
    ///
    /// @param qubit Qubit coordinate to find.
    /// @return Mutable iterator to the component, or @c end() when absent.
    ////////////////////////////////////////////////////////////
    decltype(components)::iterator find(const QubitCoordinates& qubit);

    ////////////////////////////////////////////////////////////
    /// @brief Finds a constant component by qubit coordinate.
    ///
    /// @param qubit Qubit coordinate to find.
    /// @return Constant iterator to the component, or @c end() when absent.
    ////////////////////////////////////////////////////////////
    decltype(components)::const_iterator find(const QubitCoordinates& qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether this detector has no identity components.
    ///
    /// @return True when @c components is empty.
    ////////////////////////////////////////////////////////////
    bool empty() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of qubit-coordinate components.
    ///
    /// @return Component count.
    ////////////////////////////////////////////////////////////
    std::size_t size() const;

    ////////////////////////////////////////////////////////////
    /// @brief Removes every identity component without changing the detector family.
    ////////////////////////////////////////////////////////////
    void clear();

    ////////////////////////////////////////////////////////////
    /// @brief Forwards insertion arguments to the component map.
    ///
    /// @tparam Args Argument types accepted by the underlying map's @c emplace operation.
    /// @param args Arguments forwarded to the component map.
    /// @return The insertion result returned by the underlying map.
    ////////////////////////////////////////////////////////////
    template <typename... Args>
    auto emplace(Args&&... args) {
      return components.emplace(std::forward<Args>(args)...);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Returns the mutable cycle list for one qubit, inserting it when absent.
    ///
    /// @param qubit Qubit coordinate to access.
    /// @return Mutable measurement-cycle list.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t>& operator[](const QubitCoordinates& qubit);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the cycle list for an existing qubit component.
    ///
    /// @param qubit Qubit coordinate to access.
    /// @return Constant measurement-cycle list.
    /// @throws std::out_of_range If @p qubit is not present.
    ////////////////////////////////////////////////////////////
    const std::vector<std::uint64_t>& at(const QubitCoordinates& qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Compares both the detector components and detector family.
    ///
    /// @param other Detector to compare.
    /// @return True when both identity and family are equal.
    ////////////////////////////////////////////////////////////
    bool operator==(const Detector& other) const = default;
};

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
    QubitPauliCorrections observables;

    ////////////////////////////////////////////////////////////
    /// @brief Stable index of a distinct conditioned detector/logical outcome class.
    ///
    /// Raw stabilizer-measurement strings with the same parity effects are
    /// combined into one class and contribute to its conditional probability. Generated fault
    /// outcomes are stored in deterministic parity-key order, so the outcome-vector index is the
    /// persistent branch identity used by the fault-outcome cache. This identity is
    /// local to its preparation/readout context and must not join different probes.
    ////////////////////////////////////////////////////////////
    std::uint64_t branchId = 0;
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

    ////////////////////////////////////////////////////////////
    /// @brief Whether this event exists only to complete decoder topology.
    ///
    /// Synthetic events participate in decoding, but do not establish physical
    /// noise support. The flag is saved in the fault-outcome cache.
    ////////////////////////////////////////////////////////////
    bool synthetic = false;
};

////////////////////////////////////////////////////////////
/// @brief Sampled fault configuration grouped by noisy cycle index.
///
/// Each value contains before-cycle and after-cycle faults. Each of those pairs stores
/// parallel vectors of schedule indices and operation-label indices, respectively;
/// indices refer to the associated localization schedule and label dictionary.
////////////////////////////////////////////////////////////
using SampledFaultConfiguration = std::unordered_map<
    std::uint64_t,
    std::pair<
        std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>,
        std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>>>;

////////////////////////////////////////////////////////////
/// @brief Serializes one sampled fault configuration.
///
/// This uncompressed stream representation writes unsigned variable-length integers in this
/// layout:
/// @code
/// varuint cycleCount
/// repeat cycleCount times:
///   varuint cycleIndex
///   varuint beforeCycleFaultCount
///   varuint beforeCycleScheduleIndex[beforeCycleFaultCount]
///   varuint beforeCycleLabelIndex[beforeCycleFaultCount]
///   varuint afterCycleFaultCount
///   varuint afterCycleScheduleIndex[afterCycleFaultCount]
///   varuint afterCycleLabelIndex[afterCycleFaultCount]
/// @endcode
/// Cycle iteration follows the input map order; unlike the compressed experiment format, this
/// helper does not canonicalize or delta-encode the configuration.
/// Schedule-index and label-index vectors must have equal lengths; this is not checked.
///
/// @param out Output stream.
/// @param faultConfiguration Fault locations and labels to write.
/// @return Reference to @p out after writing.
////////////////////////////////////////////////////////////
std::ostream& WriteSampledFaultConfiguration(std::ostream& out, const SampledFaultConfiguration& faultConfiguration);

////////////////////////////////////////////////////////////
/// @brief Deserializes one sampled fault configuration.
///
/// Reads exactly one configuration in the layout documented by
/// WriteSampledFaultConfiguration(). The function leaves @p in failed when a field is truncated,
/// malformed, or outside its destination integer range.
///
/// @param in Input stream.
/// @param faultConfiguration Destination cleared before reading; may contain a partial result on failure.
/// @return True when a complete configuration was read; false on end-of-file or malformed input.
////////////////////////////////////////////////////////////
bool ReadSampledFaultConfiguration(std::istream& in, SampledFaultConfiguration& faultConfiguration);

////////////////////////////////////////////////////////////
/// @struct RejectedTrialData
/// @brief One rejected attempt with its own faults and measurement seed.
///
/// Replaying this record reproduces the original rejected attempt without retrying it.
/// The saved circuit/backend context is still required; the seed alone is not a model.
////////////////////////////////////////////////////////////
struct RejectedTrialData {
    ////////////////////////////////////////////////////////////
    /// @brief Sampled faults; empty for direct-channel execution.
    ////////////////////////////////////////////////////////////
    SampledFaultConfiguration faultConfiguration;

    ////////////////////////////////////////////////////////////
    /// @brief Seed applied before the rejected attempt's stochastic execution.
    ////////////////////////////////////////////////////////////
    std::uint64_t randomSeed = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Compares the saved faults and seed of two rejected attempts.
    ///
    /// @param other Rejected attempt to compare with this record.
    /// @return True when all rejected-trial fields compare equal.
    ////////////////////////////////////////////////////////////
    bool operator==(const RejectedTrialData& other) const = default;
};

////////////////////////////////////////////////////////////
/// @struct TrialData
/// @brief Stores the output of a single Monte Carlo trial in the simulation.
///
/// Holds estimator values, a measurement seed for replay, and sampled faults for reweighting.
////////////////////////////////////////////////////////////
struct TrialData {
    ////////////////////////////////////////////////////////////
    /// @brief Importance weight assigned to the trial.
    ///
    /// May be signed for a quasiprobability decomposition. It is separate from the
    /// logical contribution and must not be interpreted as an acceptance probability.
    ////////////////////////////////////////////////////////////
    double trialWeight;

    ////////////////////////////////////////////////////////////
    /// @brief Logical contribution, sampled or conditionally averaged by the encoding.
    ///
    /// Fractional values can represent exact conditional expectations in place of sampled
    /// binary outcomes. The configured observable determines whether signs are meaningful.
    ////////////////////////////////////////////////////////////
    double trialExpectation;

    ////////////////////////////////////////////////////////////
    /// @brief Product of required-check probabilities along the sampled internal history.
    ///
    /// Earlier internal branches are already realized; this is not generally the marginalized
    /// acceptance probability. It is diagnostic metadata and is excluded from importance-sampling weights.
    ////////////////////////////////////////////////////////////
    double configurationAcceptanceProbability = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sampled fault configurations; encodings record one, which is empty for direct backends.
    ////////////////////////////////////////////////////////////
    std::vector<SampledFaultConfiguration> trialFaultConfiguration;

    ////////////////////////////////////////////////////////////
    /// @brief Seed applied before the accepted attempt's first stochastic simulator operation; zero is valid.
    ///
    /// Replay also requires the saved fault configuration and matching prepared context.
    /// This seed controls execution randomness; visualization selection uses separate randomness.
    ////////////////////////////////////////////////////////////
    std::uint64_t randomSeed = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Replaces the stored configurations with one sampled fault configuration.
    ///
    /// @param faultConfiguration Sampled fault configuration to record.
    ////////////////////////////////////////////////////////////
    void SetFaultConfiguration(const SampledFaultConfiguration& faultConfiguration);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the stored configuration count, with a minimum of one.
    ///
    /// @return Maximum of one and the recorded configuration count, represented as a double.
    ////////////////////////////////////////////////////////////
    double GetNumConfigs() const;

    ////////////////////////////////////////////////////////////
    /// @brief Serializes this trial record to a stream.
    ///
    /// Writes the seed, three estimator doubles, a variable-length configuration count,
    /// and the WriteSampledFaultConfiguration() records, in that order. Fixed-width fields
    /// use host representation. Production files use WriteCompressedTrialDataBatch() instead.
    ///
    /// @param out Output stream.
    /// @return Reference to @p out after writing.
    ////////////////////////////////////////////////////////////
    std::ostream& Write(std::ostream& out) const;

    ////////////////////////////////////////////////////////////
    /// @brief Deserializes this trial record from a stream.
    ///
    /// Reads one record in the layout documented by Write(). Clean end-of-file before a record and
    /// malformed or truncated records leave the stream in a failed state.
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
    /// @return Negative logarithm of 1 - product(1 - faultWeight), or 1e9 when
    /// that combined value is nonpositive. Individual weights are not validated.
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
/// @struct ProjectHash< StabilizerGate >
/// @brief Hash specialization for stabilizer gate tuples.
///
/// Combines the cycle, operation label, and two coordinate vectors used to key
/// stabilizer schedule entries.
////////////////////////////////////////////////////////////
template <>
struct ProjectHash<StabilizerGate> {
    ////////////////////////////////////////////////////////////
    /// @brief Hashes a stabilizer gate tuple.
    ///
    /// @param t Stabilizer gate tuple to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const StabilizerGate& t) const;
};

////////////////////////////////////////////////////////////
/// @struct ProjectHash< Stabilizer >
/// @brief Hash specialization for Stabilizer.
///
/// Hashes the ancillary-qubit list, data-qubit list, and candidate measurement
/// schedules that define a stabilizer.
////////////////////////////////////////////////////////////
template <>
struct ProjectHash<Stabilizer> {
    ////////////////////////////////////////////////////////////
    /// @brief Hashes a stabilizer definition.
    ///
    /// @param stab Stabilizer tuple to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const Stabilizer& stab) const;
};

#endif  // TYPES_HPP
