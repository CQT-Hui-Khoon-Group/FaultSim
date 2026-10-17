////////////////////////////////////////////////////////////
/// @file DecoderBase.hpp
/// @brief Abstract interface for quantum error correction decoders.
///
/// Defines decoder initialization, weight refresh and correction interfaces,
/// together with the detector and recovery records used by replay and diagnostics.
/// Concrete decoders supply the algorithm while callers use the common contract.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef DECODER_BASE_HPP
#define DECODER_BASE_HPP

#include <Simulation/Utility/Utility.hpp>

#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

class Noise;

////////////////////////////////////////////////////////////
/// @struct DecoderDiagnosticEdge
/// @brief One detector-edge class with its causes and selection status; private routing nodes are collapsed.
///
/// This display metadata describes the decoder result without introducing another independently sampled
/// physical fault. A missing second endpoint denotes a boundary connection.
////////////////////////////////////////////////////////////
struct DecoderDiagnosticEdge {
    ////////////////////////////////////////////////////////////
    /// @brief First detector index.
    ////////////////////////////////////////////////////////////
    std::size_t first = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Second detector index; absent for a boundary edge.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> second;

    ////////////////////////////////////////////////////////////
    /// @brief Unconditioned graph weight.
    ////////////////////////////////////////////////////////////
    double weight = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether this edge belongs to the selected correction.
    ////////////////////////////////////////////////////////////
    bool selected = false;

    ////////////////////////////////////////////////////////////
    /// @brief Active physical operation labels contributing to this edge; excludes artificial boundary support.
    ////////////////////////////////////////////////////////////
    std::set<std::string> operationLabels;

    ////////////////////////////////////////////////////////////
    /// @brief True only when every contributing outcome is artificial boundary support.
    ///
    /// This display metadata distinguishes inactive references from physical edges
    /// whose current probability is zero; it does not change decoding.
    ////////////////////////////////////////////////////////////
    bool syntheticBoundary = false;
};

////////////////////////////////////////////////////////////
/// @struct DecoderRecoveryBranch
/// @brief One marginal native-recovery branch for a block and check family.
///
/// Terminal recovery probabilities are computed analytically without extra sampled measurements.
////////////////////////////////////////////////////////////
struct DecoderRecoveryBranch {
    ////////////////////////////////////////////////////////////
    /// @brief Logical block index.
    ////////////////////////////////////////////////////////////
    std::size_t block = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer-check family being marginalized.
    ////////////////////////////////////////////////////////////
    DetectorFamily family = DetectorFamily::Generic;

    ////////////////////////////////////////////////////////////
    /// @brief Bit i is one when check i has negative terminal parity.
    ////////////////////////////////////////////////////////////
    unsigned syndromeMask = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Exact marginal probability of this syndrome.
    ////////////////////////////////////////////////////////////
    double probability = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Native physical recovery associated with this syndrome.
    ////////////////////////////////////////////////////////////
    PauliOperator correction{false, {}};
};

////////////////////////////////////////////////////////////
/// @struct DecoderDiagnostic
/// @brief Observed detector dependencies and the correction returned by one decoding call.
///
/// Detector indices tie defects, geometry and graph edges to the same model. Native
/// recovery marginals and matching paths describe different algorithms; consumers
/// must use supplied decoder fields and leave missing edges unspecified.
////////////////////////////////////////////////////////////
struct DecoderDiagnostic {
    ////////////////////////////////////////////////////////////
    /// @brief Detector definitions in the encoding's coordinate and round-index convention.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> detectors;

    ////////////////////////////////////////////////////////////
    /// @brief Encoding-resolved execution cycle for each detector; null entries denote unresolved identities.
    ///
    /// A terminal analytical boundary is placed at the exclusive end of execution without sampling a measurement.
    ////////////////////////////////////////////////////////////
    std::vector<std::optional<std::uint64_t>> executionCycles;

    ////////////////////////////////////////////////////////////
    /// @brief Optional zero-based body syndrome rounds; negative rounds denote preparation checks.
    ////////////////////////////////////////////////////////////
    std::vector<std::optional<int>> syndromeRounds;

    ////////////////////////////////////////////////////////////
    /// @brief Optional physical data support per detector, independent of reused ancilla positions.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<QubitCoordinates>> spatialSupports;

    ////////////////////////////////////////////////////////////
    /// @brief Optional exact terminal recovery marginals, separated by block and check family.
    ///
    /// Cross-family and cross-block joint distributions remain unspecified.
    ////////////////////////////////////////////////////////////
    std::vector<DecoderRecoveryBranch> recoveryBranches;

    ////////////////////////////////////////////////////////////
    /// @brief Indices of detectors whose parity flipped.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> flips;

    ////////////////////////////////////////////////////////////
    /// @brief Decoder graph/decomposition edges, including the selected path.
    ////////////////////////////////////////////////////////////
    std::vector<DecoderDiagnosticEdge> edges;

    ////////////////////////////////////////////////////////////
    /// @brief Selected edges come from an unambiguous calibrated single-fault lift that bypasses matching.
    ////////////////////////////////////////////////////////////
    bool singleFaultLift = false;

    ////////////////////////////////////////////////////////////
    /// @brief Decoder-returned Pauli labels in that decoder's correction-coordinate convention.
    ///
    /// These describe a classical recovery prediction and introduce no quantum gates.
    ////////////////////////////////////////////////////////////
    std::map<QubitCoordinates, std::vector<char>> predictedFlips;
};

////////////////////////////////////////////////////////////
/// @class DecoderBase
/// @brief Minimal polymorphic interface for decoder implementations.
///
/// Concrete decoders translate detector defects into logical Pauli corrections
/// and may refresh noise-dependent weights when the active channel changes.
////////////////////////////////////////////////////////////
class DecoderBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Decodes with diagnostics; the default exposes defects and logical corrections without graph edges.
    ///
    /// @param defects Observed detector identities.
    /// @param diagnostic Replaced by the diagnostic information for this decoding call.
    /// @return The same logical correction labels as ordinary decoding.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> DecodeWithDiagnostics(
        const std::vector<Detector>& defects,
        DecoderDiagnostic& diagnostic);

    ////////////////////////////////////////////////////////////
    /// @brief Default virtual destructor for polymorphic decoder cleanup.
    ////////////////////////////////////////////////////////////
    virtual ~DecoderBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes observed defects into predicted logical Pauli corrections.
    ///
    /// Readout-specific decoders may choose any correction representative with
    /// the same requested observable parities. Labels do not imply physical gates.
    ///
    /// @param defects Detector identities observed for one trial.
    /// @return Logical qubit coordinates mapped to Pauli correction labels.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> Decode(const std::vector<Detector>& defects) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the decoder.
    ///
    /// @return Heap-allocated decoder clone with equivalent decoding state.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<DecoderBase> Clone() const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Refreshes noise-dependent decoder weights.
    ///
    /// Stateless decoders may ignore this hook.  Graph decoders use it to update
    /// edge weights when the noise parameter changes without rebuilding topology.
    ///
    /// @param noise Active noise model/parameter lane.
    ////////////////////////////////////////////////////////////
    virtual void RefreshDecoderWeights(const Noise& noise);
};

////////////////////////////////////////////////////////////
/// @brief Builds a deterministic key for a circuit location.
///
/// @param circuitLocation Circuit location to serialize.
/// @return Canonical key suitable for cache maps.
////////////////////////////////////////////////////////////
std::string DecoderCircuitLocationKey(const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Builds a deterministic key for a fault operation at a location.
///
/// @param circuitLocation Circuit location where the operation is inserted.
/// @param operationLabel Non-identity operation label.
/// @return Canonical key suitable for cache maps.
////////////////////////////////////////////////////////////
std::string DecoderFaultEventKey(const CircuitLocation& circuitLocation, const std::string& operationLabel);

////////////////////////////////////////////////////////////
/// @brief Returns the fault-channel arity represented by a localized site.
///
/// @param noise Noise model whose two-qubit-channel setting is active.
/// @param circuitLocation Localized circuit operation.
/// @return Channel arity used for sampling-distribution lookup.
////////////////////////////////////////////////////////////
int DecoderFaultChannelArity(const Noise& noise, const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Identifies artificial one-detector boundary support outcomes.
///
/// @param outcome Fault outcome to inspect.
/// @return True for positive probability at most 1e-12, one detector, and no observables.
///         This classifies structure without verifying outcome provenance.
////////////////////////////////////////////////////////////
bool DecoderIsSyntheticBoundaryOutcome(const FaultOutcome& outcome);

#endif  // DECODER_BASE_HPP
