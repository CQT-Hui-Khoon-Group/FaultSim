////////////////////////////////////////////////////////////
/// @file MWPM.hpp
/// @brief Minimum Weight Perfect Matching decoder implementation.
///
/// Builds detector graphs from calibrated fault outcomes, assigns probabilistic
/// edge weights, and solves matching problems for observed syndromes. Validated
/// topology caches and diagnostic snapshots support reuse and saved-trial replay.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef MWPM_HPP
#define MWPM_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <execution>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <pymatching/sparse_blossom/driver/user_graph.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <syncstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DecoderBase.hpp"
#include "DecoderFaultModel.hpp"

class Encoding;
class EncodingBase;

////////////////////////////////////////////////////////////
/// @struct MWPMColumnDescriptor
/// @brief Compact decoder-column metadata needed to refresh MWPM weights.
///
/// A column represents one decoder-relevant fault outcome.  It intentionally
/// keeps only the fault identity and outcome multiplier needed to resolve a
/// current noise-dependent probability. Detector and observable incidences are
/// retained separately as sparse topology; the decoder does not own the input outcomes.
////////////////////////////////////////////////////////////
struct MWPMColumnDescriptor {
    ////////////////////////////////////////////////////////////
    /// @brief Circuit location where the parent fault event is inserted.
    ////////////////////////////////////////////////////////////
    CircuitLocation circuitLocation;

    ////////////////////////////////////////////////////////////
    /// @brief Non-identity channel operation label for the parent fault event.
    ////////////////////////////////////////////////////////////
    std::string operationLabel;

    ////////////////////////////////////////////////////////////
    /// @brief Conditioned outcome identifier local to the parent event's preparation/readout context.
    ////////////////////////////////////////////////////////////
    std::uint64_t branchId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Conditional probability of this outcome within its parent event.
    ////////////////////////////////////////////////////////////
    double outcomeProbability = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether this column is an artificial boundary-support helper, copied from the event's @c synthetic flag.
    ////////////////////////////////////////////////////////////
    bool syntheticBoundary = false;
};

////////////////////////////////////////////////////////////
/// @struct MWPMEdgeSpec
/// @brief Cacheable MWPM graph edge topology independent of noise weights.
///
/// Each edge connects two detector-node rows, or one detector-node row to the
/// boundary sentinel.  Logical observable rows are attached directly to the
/// PyMatching (sparse-blossom matching library) edge; physical @c columns are
/// retained for probability merging and diagnostics.
////////////////////////////////////////////////////////////
struct MWPMEdgeSpec {
    ////////////////////////////////////////////////////////////
    /// @brief Detector family whose matching graph owns this edge.
    ////////////////////////////////////////////////////////////
    DetectorFamily detectorFamily = DetectorFamily::GENERIC;

    ////////////////////////////////////////////////////////////
    /// @brief First detector-node row in the MWPM graph.
    ////////////////////////////////////////////////////////////
    std::uint64_t firstDetectorNodeID = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Second detector-node row, or @c MWPM::BOUNDARY_NODE sentinel.
    ////////////////////////////////////////////////////////////
    std::uint64_t secondDetectorNodeID = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Logical-observable rows toggled by this graph edge class.
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> logicalRows;

    ////////////////////////////////////////////////////////////
    /// @brief Decoder-column ids represented by this merged graph edge.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> columns;
};

////////////////////////////////////////////////////////////
/// @struct MWPMFaultProbabilityContext
/// @brief Per-noise lookup table used while refreshing column probabilities.
///
/// The context is built from the active @c Noise localization schedule.  It
/// records the current probability of each localized fault operation, keyed by
/// circuit location plus operation label.
////////////////////////////////////////////////////////////
struct MWPMFaultProbabilityContext {
    ////////////////////////////////////////////////////////////
    /// @brief Current parent-event probability keyed by location and operation.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> operationProbabilities;

    ////////////////////////////////////////////////////////////
    /// @brief Whether cached topology contains every active localized event.
    ////////////////////////////////////////////////////////////
    bool topologyCoversActiveLocalization = false;
};

////////////////////////////////////////////////////////////
/// @class MWPM
/// @brief Implements the Minimum-Weight Perfect Matching decoder.
///
/// Owns compact detector/observable topology and noise-dependent edge weights
/// used to decode detector defects into logical correction predictions.
///
/// Three modes set the edge weights; the simulation always keeps the configured channel:
/// - `MWPM`, also written `MWPM(Adaptive)`, weights each fault by its share of the total sampling probability of
///   the configured channel at the decoder's reference strength.
/// - `MWPM(UniformGeneral)` assumes a uniform mixture of the nonidentity Clifford and reset operations at each site.
/// - `MWPM(UniformPauli)` assumes a uniform mixture of the nonidentity Pauli operators at each site.
///
/// The uniform modes use each localized site's one- or two-qubit arity and its average (`ChannelInfidelity(AVG)`)
/// or worst-case (`ChannelInfidelity(WRST)`) infidelity. Every encoding that supports MWPM accepts all three modes.
/// The uniform modes have their own result and cache identifiers and no distance-preservation guarantee.
/// For explicit Pauli readouts, corrections that the requested parities cannot distinguish share one label.
///
/// Non-graphlike models first lift unambiguous single-fault syndromes to their
/// calibrated parity; other syndromes use correlated projected matching.
/// Graphlike models first match with every real edge at weight one. Let L be the fewest real edges in a
/// loop that flips a logical observable, and t = (L - 1) / 2. If each detector family has at most 2t
/// defects and that matching uses at most t weight-one edges per family, its correction is returned.
/// Otherwise, and whenever an edge weight is negative, the correlated two-pass matching decides.
////////////////////////////////////////////////////////////
class MWPM : public DecoderBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Records the selected matching edges or calibrated single-fault lift.
    ///
    /// Logical parity comes from backend edge labels or the lifted original fault column.
    ///
    /// @param defects Observed detector events.
    /// @param diagnostic Destination for the matching graph and chosen recovery diagnostics.
    /// @return Logical correction representatives preserving the requested readout parities.
    /// @throws std::runtime_error If the matching graph is not initialized.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections DecodeWithDiagnostics(const std::vector<Detector>& defects, DecoderDiagnostic& diagnostic)
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM from encoding context and decoder-derived caches.
    ///
    /// Reuses the cached topology directly when its validation record matches the encoding's
    /// fault-calibration identity and the topology file checksum. Otherwise obtains cached or
    /// generated fault outcomes from @p encoding, checks the topology against their detector and
    /// logical columns, and rebuilds it when absent, stale, or corrupt. Weights are always recomputed.
    /// Workers sharing one cache path wait for one rebuild and reuse its result. The topology and then its
    /// validation record are each replaced atomically, and the record names the checksum of the topology bytes this
    /// process wrote or parsed, so a reader in another process never validates a half-published pair.
    /// No reference to the encoding's outcome vector is retained.
    ///
    /// @param encoding Initialized encoding supplying cached or generated fault outcomes.
    /// @param noise Active noise model used to validate topology and weight edges.
    /// @param circuitIdentifier Circuit identifier used in decoder cache paths.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    ////////////////////////////////////////////////////////////
    MWPM(
        const Encoding& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM directly from a concrete encoding implementation.
    ///
    /// This overload lets encodings request decoder-derived caches for a
    /// component circuit context without going back through the owning wrapper.
    /// Each mode keeps its own topology cache folder. `ClearData = MWPM(UniformGeneral)` or
    /// `ClearData = MWPM(UniformPauli)` clears that mode's folder; `MWPM` or `Decoding` clears every mode's folder.
    ///
    /// @param encoding Concrete encoding that owns fault-outcome generation.
    /// @param noise Active noise model used to validate topology and weight edges.
    /// @param circuitIdentifier Component circuit identifier used for decoder cache paths.
    /// @param mode Calibration policy; Adaptive retains the configured channel model.
    ////////////////////////////////////////////////////////////
    MWPM(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM from transient fault events for tests/benchmarks.
    ///
    /// Builds compact topology and weights from @p faultEvents without using
    /// decoder-derived disk caches and without retaining the input vector.
    /// This overload uses the Adaptive probability model.
    ///
    /// @param faultEvents Synthetic or precomputed fault outcomes.
    /// @param noise Active noise model used to resolve initial edge weights.
    /// @param observables Requested Pauli parities; empty retains the full correction frame.
    ////////////////////////////////////////////////////////////
    MWPM(
        const std::vector<FaultEvent>& faultEvents,
        const Noise& noise,
        const std::vector<PauliOperator>& observables = {});

    ////////////////////////////////////////////////////////////
    /// @brief Constructs uniform MWPM from complete, explicitly tagged literal outcomes.
    ///
    /// @param calibration Catalogue policy and complete conditional outcomes.
    /// @param noise Localized schedule and scalar metric values.
    /// @param observables Requested Pauli parities, or full frame when empty.
    ////////////////////////////////////////////////////////////
    MWPM(
        const DecoderFaultCalibration& calibration,
        const Noise& noise,
        const std::vector<PauliOperator>& observables = {});

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor rebuilding non-copyable PyMatching state.
    ///
    /// @param other Decoder whose cached topology, lookup tables, and weights
    /// are copied before rebuilding the live @c pm::UserGraph.
    ////////////////////////////////////////////////////////////
    MWPM(const MWPM& other);

    ////////////////////////////////////////////////////////////
    /// @brief Decodes parity with single-fault lifting, the edge-count check, or correlated two-pass matching.
    ///
    /// Repeated defects cancel in pairs. An empty parity is matched like any other: its correction is
    /// empty unless negative edge weights give a nonempty edge set with that parity a lower total weight.
    /// `Decoding::Decode` does not call this decoder for a defect-free shot without diagnostic output; it
    /// returns an empty correction for it instead.
    ///
    /// @param defects Detector identities observed in one shot.
    /// @return Logical correction representatives by qubit coordinate; full-frame labels
    ///         for fidelity contexts, otherwise equivalent for every requested Pauli readout.
    /// @throws std::runtime_error If the matching graph is not initialized.
    /// @throws std::invalid_argument If a defect is not registered in the topology.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections Decode(const std::vector<Detector>& defects) override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of this decoder.
    ///
    /// @return Deep copy with an independently rebuilt PyMatching graph.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<DecoderBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Recomputes column probabilities for the active noise and rebuilds what they change.
    ///
    /// Unchanged probabilities leave everything as it is. Otherwise the merged edge weights and the
    /// live PyMatching graph are rebuilt; when the set of columns with nonzero probability changes,
    /// the single-fault lifts and the edge-count graph are rebuilt too. The compact topology is preserved.
    ///
    /// @param noise Active noise model/parameter lane.
    ////////////////////////////////////////////////////////////
    void RefreshDecoderWeights(const Noise& noise) override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Probability and calibration policy retained through cloning and refresh.
    ////////////////////////////////////////////////////////////
    DecoderFaultModelMode faultModelMode = DecoderFaultModelMode::ADAPTIVE;

    ////////////////////////////////////////////////////////////
    /// @brief Requested joint Pauli parities; empty preserves full-frame decoding.
    ////////////////////////////////////////////////////////////
    std::vector<PauliOperator> requestedObservables;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical correction-row representative for each raw row's measured parity vector.
    ////////////////////////////////////////////////////////////
    std::vector<std::set<std::size_t>> logicalRowProjection;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a binary-linear projection preserving every requested Pauli parity.
    ///
    /// Uses Pauli anticommutation without assuming an output state. The representative
    /// uses only the decoder's correction rows.
    ///
    /// @throws std::invalid_argument If a requested observable contains a letter other than I, X, Y or Z.
    ////////////////////////////////////////////////////////////
    void BuildLogicalRowProjection();

    ////////////////////////////////////////////////////////////
    /// @brief Removes correction distinctions invisible to the requested observables.
    ///
    /// @param rows Raw correction rows with odd parity.
    /// @return Canonical rows with the same requested parity vector, or unchanged full-frame rows.
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> ProjectLogicalRows(const std::set<std::size_t>& rows) const;

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds unambiguous original-fault parity lifts for non-graphlike models.
    ///
    /// Conflicting single-fault explanations retain ordinary correlated matching.
    ////////////////////////////////////////////////////////////
    void BuildSingleFaultLifts();

    ////////////////////////////////////////////////////////////
    /// @brief Original column matching a nonempty observed syndrome, if parity is unambiguous.
    ///
    /// @param rows Detector rows with odd observed parity, in ascending order as DefectsToRows() returns them.
    /// @return Representative calibrated fault column, or no lift.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> SingleFaultLift(const std::vector<std::uint64_t>& rows) const;

    ////////////////////////////////////////////////////////////
    /// @brief Syndrome-to-column lifts; null entries mark conflicting logical predictions.
    ////////////////////////////////////////////////////////////
    std::map<std::vector<std::uint64_t>, std::optional<std::size_t>> singleFaultLifts;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the equal-weight graph and fault limit used by the edge-count check.
    ///
    /// The limit is @f$\lfloor(d-1)/2\rfloor@f$ for the shortest logical loop of @f$d@f$ occurring
    /// edges. Occurring edges have weight one; synthetic and zero-probability edges keep their
    /// connectivity at a weight no selected path of occurring edges reaches. Models with
    /// single-fault lifts, or with @f$d<3@f$, have no check.
    ////////////////////////////////////////////////////////////
    void BuildEdgeCountGraph();

    ////////////////////////////////////////////////////////////
    /// @brief Selects matching edges for a syndrome, keeping low-fault corrections.
    ///
    /// Without negative edge weights, an equal-weight matching using at most @c correctableEdges
    /// occurring edges in every detector family is returned directly. A fault fires at most one
    /// edge per family in the graph-like models this applies to, so @f$k\le\lfloor(d-1)/2\rfloor@f$
    /// faults always satisfy that limit, and any two such matchings differ by a loop shorter than
    /// @f$d@f$ with no logical effect. Every other syndrome uses correlated two-pass matching.
    ///
    /// @param rows Detector rows with odd observed parity.
    /// @return Selected graph edges as ordered endpoint pairs.
    ////////////////////////////////////////////////////////////
    std::set<std::pair<std::size_t, std::size_t>> SelectMatchingEdges(const std::vector<std::uint64_t>& rows);

    ////////////////////////////////////////////////////////////
    /// @brief Equal-weight graph for the edge-count check; null when the check does not apply.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<pm::UserGraph> edgeCountGraph;

    ////////////////////////////////////////////////////////////
    /// @brief Largest per-family edge count accepted by the edge-count check.
    ////////////////////////////////////////////////////////////
    std::size_t correctableEdges = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Clears topology, lookup, probability, and graph state, preserving cache configuration.
    ////////////////////////////////////////////////////////////
    void ClearTopology();

    ////////////////////////////////////////////////////////////
    /// @brief Converts full fault outcomes into compact MWPM topology.
    ///
    /// Registers detector rows, observable rows, column descriptors, logical
    /// observable columns, and graph edge specs.  The resulting state is
    /// sufficient for later graph rebuilds and weight refreshes.
    /// Independent column construction runs with std::execution::par; worker exceptions are rethrown
    /// after each parallel stage; callbacks retain exceptions until then.
    ///
    /// @param faultEvents Fault outcomes produced or loaded by the encoding.
    /// @throws std::invalid_argument If an event has an empty operation type, an outcome probability is not finite
    ///         and in [0, 1], or a logical observable is not X or Z.
    ////////////////////////////////////////////////////////////
    void BuildTopologyFromFaultEvents(const std::vector<FaultEvent>& faultEvents);

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds the live joint PyMatching graph from edge specs/weights.
    ///
    /// @param rebuildLifts True also rebuilds the single-fault lifts and the edge-count graph; false keeps
    ///        them, for refreshes that leave the nonzero-probability columns unchanged.
    ////////////////////////////////////////////////////////////
    void BuildUserGraph(bool rebuildLifts = true);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a joint graph for the supplied edge-class weights.
    ///
    /// Logically distinct parallel edge classes are routed through private
    /// auxiliary nodes so PyMatching cannot collapse their observable labels.
    ///
    /// @param weights Edge-class weights aligned with @c edgeSpecs.
    /// @param columnProbabilities Probabilities aligned with decoder columns.
    /// @param mergedEdgeProbabilities ComputeEdgeProbabilities of @p columnProbabilities, aligned with
    ///        @c edgeSpecs; read only when @p populateCorrelations is true.
    /// @param representatives Optional output mapping edge classes to their parity-carrying backend edges.
    /// @param populateCorrelations False omits the two-pass metadata for single-pass matching.
    /// @return Newly constructed joint graph.
    /// @throws std::invalid_argument If @p weights does not match the edge count.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<pm::UserGraph> CreateUserGraph(
        const std::vector<double>& weights,
        const std::vector<double>& columnProbabilities,
        const std::vector<double>& mergedEdgeProbabilities,
        std::vector<std::pair<std::uint64_t, std::uint64_t>>* representatives = nullptr,
        bool populateCorrelations = true) const;

    ////////////////////////////////////////////////////////////
    /// @brief Merges column probabilities into the probability that each graph edge fires.
    ///
    /// Each edge is merged by MergeEquivalentColumnProbabilities. Edges are independent and run with
    /// std::execution::par; worker exceptions are rethrown after the loop.
    ///
    /// @param columnProbabilities Probabilities aligned with decoder columns.
    /// @return Probabilities aligned with @c edgeSpecs; an edge without columns receives zero.
    /// @throws std::invalid_argument If @p columnProbabilities does not match the column count, or a probability
    ///         is not finite and in [0, 1].
    /// @throws std::out_of_range If an edge names a column outside @p columnProbabilities.
    /// @throws std::runtime_error If one outcome identity carries conflicting probabilities.
    ////////////////////////////////////////////////////////////
    std::vector<double> ComputeEdgeProbabilities(const std::vector<double>& columnProbabilities) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts merged edge probabilities into edge-class weights.
    ///
    /// @param mergedEdgeProbabilities ComputeEdgeProbabilities output aligned with @c edgeSpecs.
    /// @return Weights aligned with @c edgeSpecs; an edge without columns receives weight zero.
    /// @throws std::invalid_argument If @p mergedEdgeProbabilities does not match the edge count.
    ////////////////////////////////////////////////////////////
    std::vector<double> ComputeEdgeWeights(const std::vector<double>& mergedEdgeProbabilities) const;

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds the inverse column-to-edge-component index.
    ///
    /// @throws std::out_of_range If an edge names a column outside the column descriptors.
    ////////////////////////////////////////////////////////////
    void RebuildColumnEdgeIndex();

    ////////////////////////////////////////////////////////////
    /// @brief Attaches two-pass common-origin probabilities to a joint graph.
    ///
    /// Outcome states sharing a @c CircuitLocation are treated as mutually exclusive. Distinct
    /// locations are combined by parity, and joint edge probabilities are derived from the exact
    /// set of graph components produced by each @c (operationLabel, branchId) state. The resulting
    /// metadata is consumed by PyMatching's correlated two-pass search graph.
    ///
    /// A is an edge the first pass selected and B another edge that can fire in the same fault as A;
    /// @f$P(B)@f$ is B's own edge probability and @f$Q=P(B\mid A)@f$ the probability that B fires given A fired.
    /// A rewrite preserves the sign of the edge it changes. With @f$Q=P(B\mid A)@f$, an edge with
    /// nonnegative weight receives @f$\ln((1-\min(Q,1/2))/\min(Q,1/2))@f$; an edge with
    /// @f$P(B)>1/2@f$ is unchanged for @f$Q\ge P(B)@f$, receives @f$\ln((1-Q)/Q)@f$ for
    /// @f$1/2\le Q<P(B)@f$, and receives zero for @f$Q<1/2@f$.
    ///
    /// @param graph Graph whose representative weighted edges are populated.
    /// @param representativeEdges Graph endpoints aligned with @c edgeSpecs.
    /// @param columnProbabilities Probabilities aligned with decoder columns.
    /// @param mergedEdgeProbabilities ComputeEdgeProbabilities of @p columnProbabilities, used as each
    ///        edge's own probability @f$P(B)@f$.
    /// @throws std::invalid_argument If any input does not match the topology size.
    /// @throws std::runtime_error If one outcome identity carries conflicting probabilities.
    ////////////////////////////////////////////////////////////
    void PopulateCorrelationMetadata(
        pm::UserGraph& graph,
        const std::vector<std::pair<std::uint64_t, std::uint64_t>>& representativeEdges,
        const std::vector<double>& columnProbabilities,
        const std::vector<double>& mergedEdgeProbabilities) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes column probabilities and merged edge weights for @p noise.
    ///
    /// Cached-topology instances resolve independent columns with std::execution::par after
    /// building the probability context serially. Worker exceptions propagate afterward.
    /// Resolved probabilities are then divided by their sum over non-boundary columns, so
    /// weights follow each fault's share of the total rather than the overall noise strength.
    /// Synthetic boundary columns are not divided and keep their fixed outcome probability.
    /// The merged edge probabilities are computed once into @c edgeProbabilities, and both
    /// @c edgeWeights and the graph's correlation metadata are derived from them.
    ///
    /// @param noise Active noise model used to resolve current operation probabilities.
    /// @throws std::runtime_error If the topology does not cover the active localized fault events.
    ////////////////////////////////////////////////////////////
    void ComputeWeights(const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves the current effective probability for one decoder column.
    ///
    /// The parent fault-event probability is read from @p probabilityContext
    /// using the descriptor's location and operation label, then multiplied by
    /// the descriptor's conditional outcome probability. An absent event receives
    /// zero. A synthetic boundary column always receives its own outcome probability,
    /// whatever operation label it carries.
    ///
    /// @param descriptor Compact column metadata.
    /// @param probabilityContext Current localized fault probability lookup.
    /// @return Current probability assigned to the decoder column.
    ////////////////////////////////////////////////////////////
    double ResolveColumnProbability(
        const MWPMColumnDescriptor& descriptor,
        const MWPMFaultProbabilityContext& probabilityContext) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds current fault-operation probability lookup from @p noise.
    ///
    /// Adaptive mode keys each site's configured sampling distribution by operation label; for signed
    /// decompositions these are proposal probabilities, not a completely positive trace-preserving fault model.
    /// Uniform modes give each site its uniform mixture parameter under the UniformEffects label.
    ///
    /// @param noise Active noise model whose localization schedule is initialized.
    /// @return Lookup used by @c ResolveColumnProbability.
    /// @throws std::invalid_argument If a sampling probability is nonfinite or outside [0, 1].
    /// @throws std::runtime_error If the localized schedule and its multipliers differ in size.
    ////////////////////////////////////////////////////////////
    MWPMFaultProbabilityContext BuildFaultProbabilityContext(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether cached topology includes all active localized faults.
    ///
    /// @param noise Active noise model whose localization schedule is initialized.
    /// @return True when all labels from FaultOutcomeOperationLabels have descriptors;
    /// this requires the full one-qubit label library when two-qubit channels are disabled.
    ////////////////////////////////////////////////////////////
    bool TopologyCoversLocalization(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether cached topology has a row for every registered detector.
    ///
    /// Training can register further detectors, so only this direction is required.
    ///
    /// @param registeredDetectors Detectors registered on the encoding so far.
    /// @return True when no non-empty registered detector is missing from the topology.
    ////////////////////////////////////////////////////////////
    bool TopologyCoversDetectors(const std::vector<Detector>& registeredDetectors) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads and validates compact MWPM topology from disk.
    ///
    /// Reads the native binary layout documented by SaveTopology. Checks context,
    /// outcome probabilities, flags, column/edge references, truncation, and trailing
    /// bytes. This checks structure; circuit equivalence requires separate verification.
    /// The checksum is taken from the same open file that is parsed, so it describes the parsed bytes even when
    /// another process replaces @p topologyPath meanwhile.
    ///
    /// @param topologyPath Path to @c Topology.bin.
    /// @param expectedContextKey Cache context key expected for this decoder.
    /// @return 64-bit FNV-1a (Fowler-Noll-Vo) checksum of the parsed file, as TopologyChecksum() computes it.
    /// @throws std::runtime_error If the file cannot be read or fails a structural check.
    ////////////////////////////////////////////////////////////
    std::uint64_t LoadTopology(const std::filesystem::path& topologyPath, const std::string& expectedContextKey);

    ////////////////////////////////////////////////////////////
    /// @brief Checks cached columns against the current assembled fault outcomes.
    ///
    /// Validates physical events, conditional probabilities, local branch identifiers,
    /// detector parity, and logical correction parity before reusing derived topology.
    /// The constructor rebuilds on a mismatch or an unregistered row.
    ///
    /// @param faultEvents Current decoder-training outcomes, including logical probe assembly.
    /// @return True when every cached column matches its current source outcome; false on any mismatch,
    ///         including a source detector or logical row absent from the topology.
    ////////////////////////////////////////////////////////////
    bool TopologyMatchesFaultEvents(const std::vector<FaultEvent>& faultEvents) const;

    ////////////////////////////////////////////////////////////
    /// @brief Serializes compact MWPM topology to disk.
    ///
    /// Replaces the file with a context string followed by counted detector,
    /// observable, column, and edge arrays. Columns store location, label, branch id,
    /// outcome probability, boundary flag, and logical/detector row sets. Edges store
    /// family, endpoints, logical rows, and column references. Counts/row ids use
    /// uint64_t, probabilities double, flags uint8_t, and observable labels char;
    /// nested strings, coordinates, and detectors use the shared native binary helpers.
    /// Serializes in memory, then replaces the file atomically (WriteFileAtomically()), creating parent
    /// directories, so concurrent readers in other processes see either the previous or the complete new topology.
    ///
    /// @param topologyPath Path to write @c Topology.bin.
    /// @return 64-bit FNV-1a (Fowler-Noll-Vo) checksum of the written bytes, as TopologyChecksum() computes it.
    /// @throws std::runtime_error If serializing or writing fails.
    /// @throws std::filesystem::filesystem_error If the folder cannot be created or the rename fails.
    ////////////////////////////////////////////////////////////
    std::uint64_t SaveTopology(const std::filesystem::path& topologyPath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts structured defect detectors into PyMatching node rows.
    ///
    /// @param defects Detector identities observed in one shot.
    /// @return Sorted node row ids with duplicate occurrences cancelled modulo two.
    /// @throws std::invalid_argument If a defect is not registered in the topology.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> DefectsToRows(const std::vector<Detector>& defects) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts PyMatching observable parity rows into logical flips.
    ///
    /// @param observableParity Logical-observable parity rows returned by PyMatching.
    /// @return Logical qubit coordinates mapped to flipped Pauli observables.
    /// @throws std::invalid_argument If @p observableParity does not match the logical-observable row count.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections ObservableRowsToLogicalFlips(const std::vector<std::uint8_t>& observableParity) const;

    ////////////////////////////////////////////////////////////
    /// @brief Looks up the registered row for a detector.
    ///
    /// @param detector Structured detector identity.
    /// @return Registered detector row id.
    ////////////////////////////////////////////////////////////
    std::size_t DetectorRow(const Detector& detector) const;

    ////////////////////////////////////////////////////////////
    /// @brief Looks up the registered row for a logical observable.
    ///
    /// @param logicalQubit Logical qubit coordinate.
    /// @param observable Pauli observable label.
    /// @return Registered logical-observable row id.
    ////////////////////////////////////////////////////////////
    std::size_t ObservableRow(const QubitCoordinates& logicalQubit, char observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Registers a detector identity and assigns its decoder row if new.
    ///
    /// @param detector Structured detector identity to register.
    ////////////////////////////////////////////////////////////
    void RegisterDetector(const Detector& detector);

    ////////////////////////////////////////////////////////////
    /// @brief Registers a logical observable row if new.
    ///
    /// @param logicalQubit Logical qubit coordinate.
    /// @param observable Pauli observable label.
    ////////////////////////////////////////////////////////////
    void RegisterObservable(const QubitCoordinates& logicalQubit, char observable);

    ////////////////////////////////////////////////////////////
    /// @brief Splits a multi-detector fault outcome into graph-edge pairs.
    ///
    /// This deterministic graph projection provides no guarantee that the produced edges are
    /// independent. Rows are paired greedily by spacetime distance within one detector family;
    /// an odd remaining row is paired to the boundary. The column-to-edge index preserves their
    /// common parent for correlated decoding.
    ///
    /// @param detectorRows Detector rows toggled by one decoder column.
    /// @return Pair or boundary edges used to represent that column in MWPM.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::uint64_t, std::uint64_t>> PairMultiDetectorOutcome(
        std::vector<std::uint64_t> detectorRows) const;

    ////////////////////////////////////////////////////////////
    /// @brief Estimates graph distance between two detector rows for pairing.
    ///
    /// @param lhsRow First detector row id.
    /// @param rhsRow Second detector row id.
    /// @return Distance-like ordering metric used for deterministic pairing.
    ////////////////////////////////////////////////////////////
    std::uint64_t DetectorDistance(std::uint64_t lhsRow, std::uint64_t rhsRow) const;

    ////////////////////////////////////////////////////////////
    /// @brief Canonicalizes detector-detector or detector-boundary edge ids.
    ///
    /// @param firstDetectorNodeID First detector node id.
    /// @param secondDetectorNodeID Second detector node id or boundary sentinel.
    /// @return Edge key with endpoint order normalized.
    ////////////////////////////////////////////////////////////
    static std::pair<std::uint64_t, std::uint64_t> EdgeKey(
        std::uint64_t firstDetectorNodeID,
        std::uint64_t secondDetectorNodeID);

    ////////////////////////////////////////////////////////////
    /// @brief Converts a probability into MWPM log-likelihood edge weight.
    ///
    /// @param probability Fault probability for an edge or merged edge class.
    /// @return log((1-p)/p), after clipping valid probabilities to [epsilon, 1-epsilon].
    /// @throws std::invalid_argument If the probability is non-finite or outside [0, 1].
    ////////////////////////////////////////////////////////////
    static double ProbabilityToWeight(double probability);

    ////////////////////////////////////////////////////////////
    /// @brief Combines probabilities for decoder columns sharing one edge class.
    ///
    /// Probabilities of alternative labels and branches at one physical location are summed.
    /// Independent locations are then combined as odd-parity mechanisms using
    /// @f$p_{\mathrm{odd}}=(1-\prod_i(1-2p_i))/2@f$.
    /// Duplicate label/branch states are counted once and must agree within 1e-15.
    /// Each summed location probability and the final result are clipped to [0, 1].
    ///
    /// @param columns Column indices represented by the merged edge.
    /// @param columnProbabilities Current probability for each decoder column.
    /// @param descriptors Compact metadata aligned with @p columnProbabilities.
    /// @return Effective probability for the merged edge class.
    /// @throws std::out_of_range If a column lies outside @p columnProbabilities or @p descriptors.
    /// @throws std::invalid_argument If a column probability is not finite and in [0, 1].
    /// @throws std::runtime_error If one label/branch state carries conflicting probabilities.
    ////////////////////////////////////////////////////////////
    static double MergeEquivalentColumnProbabilities(
        const std::vector<std::size_t>& columns,
        const std::vector<double>& columnProbabilities,
        const std::vector<MWPMColumnDescriptor>& descriptors);

    ////////////////////////////////////////////////////////////
    /// @brief Returns a representative detector coordinate/cycle component.
    ///
    /// @param detector Structured detector identity.
    /// @return Lexicographically smallest coordinate and its earliest measurement cycle.
    /// @throws std::invalid_argument If the detector or the selected cycle list is empty.
    ////////////////////////////////////////////////////////////
    static std::pair<QubitCoordinates, std::uint64_t> FirstDetectorComponent(const Detector& detector);

    ////////////////////////////////////////////////////////////
    /// @brief Toggles a sparse binary matrix entry in a set-backed column.
    ///
    /// @param columnRows Sparse set representing one binary column.
    /// @param row Row id to toggle.
    ////////////////////////////////////////////////////////////
    static void ToggleSparseMatrixEntry(std::set<std::uint64_t>& columnRows, std::uint64_t row);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a deterministic key for a structured detector identity.
    ///
    /// @param detector Structured detector identity.
    /// @return Stable string key for maps and cache serialization.
    ////////////////////////////////////////////////////////////
    static std::string CanonicalDetectorKey(const Detector& detector);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a deterministic key for a logical observable row.
    ///
    /// @param logicalQubit Logical qubit coordinate.
    /// @param observable Pauli observable label.
    /// @return Stable string key for logical-observable maps.
    ////////////////////////////////////////////////////////////
    static std::string ObservableKey(const QubitCoordinates& logicalQubit, char observable);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the MWPM topology cache root for this instance.
    ///
    /// @param encoding Encoding context that owns the underlying logical/encoded layout.
    /// @param noise Noise model used to select the decoder cache directory.
    /// @param circuitIdentifier Circuit identifier for component-specific caches.
    /// @return Topology cache directory for the first resolved initialization/observable
    /// context, or an empty-state/observable context if none resolves.
    ////////////////////////////////////////////////////////////
    std::filesystem::path BuildCacheRoot(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the topology-cache context key used to reject stale files.
    ///
    /// @param encoding Encoding context that owns the underlying logical/encoded layout.
    /// @param noise Noise model used to identify the localized topology context.
    /// @param circuitIdentifier Circuit identifier for component-specific caches.
    /// @return Stable topology context key.
    ////////////////////////////////////////////////////////////
    std::string BuildTopologyContextKey(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the active scalar noise parameter used for decoder probabilities.
    ///
    /// @param noise Noise model whose active parameter is read.
    /// @return Current positive parameter, or the configured upper range endpoint otherwise.
    ////////////////////////////////////////////////////////////
    static double ActiveNoiseParameter(const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Sentinel node id used to represent PyMatching boundary edges.
    ////////////////////////////////////////////////////////////
    static constexpr std::uint64_t BOUNDARY_NODE = std::numeric_limits<std::uint64_t>::max();

    ////////////////////////////////////////////////////////////
    /// @brief Live joint PyMatching graph containing disconnected detector families.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<pm::UserGraph> userGraph;

    ////////////////////////////////////////////////////////////
    /// @brief Backend representative per edge class, used to hide private routing nodes in diagnostics.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::uint64_t, std::uint64_t>> representativeGraphEdges;

    ////////////////////////////////////////////////////////////
    /// @brief Detector identity key to PyMatching node row.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::size_t> detectorToRow;

    ////////////////////////////////////////////////////////////
    /// @brief Detector rows stored for topology serialization and distance pairing.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> rowToDetector;

    ////////////////////////////////////////////////////////////
    /// @brief Logical observable key to logical-observable matrix row.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::size_t> observableToRow;

    ////////////////////////////////////////////////////////////
    /// @brief Logical-observable rows converted back to correction labels.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<QubitCoordinates, char>> rowToObservable;

    ////////////////////////////////////////////////////////////
    /// @brief Sparse binary logical-observable rows toggled by each column.
    ////////////////////////////////////////////////////////////
    std::vector<std::set<std::size_t>> logicalObservableMatrix;

    ////////////////////////////////////////////////////////////
    /// @brief Sparse detector rows toggled by each exact outcome column.
    ////////////////////////////////////////////////////////////
    std::vector<std::set<std::uint64_t>> detectorRowsByColumn;

    ////////////////////////////////////////////////////////////
    /// @brief Compact per-column metadata used for later noise reweighting.
    ////////////////////////////////////////////////////////////
    std::vector<MWPMColumnDescriptor> columnDescriptors;

    ////////////////////////////////////////////////////////////
    /// @brief Cacheable graph topology, aligned with @c edgeWeights.
    ////////////////////////////////////////////////////////////
    std::vector<MWPMEdgeSpec> edgeSpecs;

    ////////////////////////////////////////////////////////////
    /// @brief Graph edge components produced by each exact outcome column.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<std::size_t>> edgeIndicesByColumn;

    ////////////////////////////////////////////////////////////
    /// @brief Current probability for each decoder column.
    ///
    /// A non-boundary column holds its share of the non-boundary sum; a synthetic boundary
    /// column holds its fixed outcome probability.
    ////////////////////////////////////////////////////////////
    std::vector<double> effectiveColumnProbabilities;

    ////////////////////////////////////////////////////////////
    /// @brief Current probability that each graph edge fires, merged from @c effectiveColumnProbabilities
    ///        by ComputeEdgeProbabilities and aligned with @c edgeSpecs.
    ////////////////////////////////////////////////////////////
    std::vector<double> edgeProbabilities;

    ////////////////////////////////////////////////////////////
    /// @brief Current merged graph-edge weights, aligned with @c edgeSpecs.
    ////////////////////////////////////////////////////////////
    std::vector<double> edgeWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Whether final merged weights require bypassing the single-fault shortcut and edge-count check.
    ////////////////////////////////////////////////////////////
    bool hasNegativeWeights = false;

    ////////////////////////////////////////////////////////////
    /// @brief Root directory for the cached MWPM topology.
    ////////////////////////////////////////////////////////////
    std::filesystem::path cacheRoot;

    ////////////////////////////////////////////////////////////
    /// @brief Context key identifying the loaded/built topology cache.
    ////////////////////////////////////////////////////////////
    std::string topologyContextKey;

    ////////////////////////////////////////////////////////////
    /// @brief Whether ComputeWeights resolves column probabilities in parallel; true only for instances built
    ///        with a topology cache root.
    ////////////////////////////////////////////////////////////
    bool cacheEnabled = false;
};

////////////////////////////////////////////////////////////
/// @brief Detects changes to a previously validated topology, including readable corruption.
///
/// Hashes the complete file with the 64-bit FNV-1a (Fowler-Noll-Vo) hash (HashFnv1a64()); this is the checksum that
/// @c Topology.validation records. This noncryptographic checksum detects accidental corruption and offers no
/// protection against deliberate tampering.
///
/// @param path Serialized decoder topology file.
/// @return Checksum of the complete file contents.
/// @throws std::runtime_error If the file cannot be opened or read to its end.
////////////////////////////////////////////////////////////
std::uint64_t TopologyChecksum(const std::filesystem::path& path);

#endif  // MWPM_HPP
