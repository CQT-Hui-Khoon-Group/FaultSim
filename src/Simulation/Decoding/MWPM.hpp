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
    /// @brief Whether this column is an artificial boundary-support helper.
    ////////////////////////////////////////////////////////////
    bool syntheticBoundary = false;
};

////////////////////////////////////////////////////////////
/// @struct MWPMEdgeSpec
/// @brief Cacheable MWPM graph edge topology independent of noise weights.
///
/// Each edge connects two detector-node rows, or one detector-node row to the
/// boundary sentinel.  Logical observable rows are attached directly to the
/// PyMatching edge; physical @c columns are retained for probability merging
/// and diagnostics.
////////////////////////////////////////////////////////////
struct MWPMEdgeSpec {
    ////////////////////////////////////////////////////////////
    /// @brief Detector family whose matching graph owns this edge.
    ////////////////////////////////////////////////////////////
    DetectorFamily detectorFamily = DetectorFamily::Generic;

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
/// Non-graphlike models first lift unambiguous single-fault syndromes to their
/// calibrated parity; other syndromes use correlated projected matching.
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
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections DecodeWithDiagnostics(const std::vector<Detector>& defects, DecoderDiagnostic& diagnostic)
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM from encoding context and decoder-derived caches.
    ///
    /// Obtains cached or generated fault outcomes from @p encoding and validates
    /// available topology against their assembled detector and logical columns.
    /// Absent, stale, or corrupt topology is rebuilt; weights are always recomputed.
    /// Workers sharing one cache path wait for one rebuild and reuse its result.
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
        DecoderFaultModelMode mode = DecoderFaultModelMode::adaptive);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM directly from a concrete encoding implementation.
    ///
    /// This overload lets encodings request decoder-derived caches for a
    /// component circuit context without going back through the owning wrapper.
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
        DecoderFaultModelMode mode = DecoderFaultModelMode::adaptive);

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
    /// Repeated defects cancel in pairs. Matching includes negative-weight cycles at empty parity;
    /// an unregistered detector throws std::invalid_argument.
    ///
    /// @param defects Detector identities observed in one shot.
    /// @return Logical correction representatives by qubit coordinate; full-frame labels
    ///         for fidelity contexts, otherwise equivalent for every requested Pauli readout.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections Decode(const std::vector<Detector>& defects) override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of this decoder.
    ///
    /// @return Deep copy with an independently rebuilt PyMatching graph.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<DecoderBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Recomputes noise-dependent graph weights and rebuilds the live graph.
    ///
    /// The compact topology is preserved.  Only effective column probabilities,
    /// merged edge weights, and the live PyMatching graph are refreshed.
    ///
    /// @param noise Active noise model/parameter lane.
    ////////////////////////////////////////////////////////////
    void RefreshDecoderWeights(const Noise& noise) override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Probability and calibration policy retained through cloning and refresh.
    ////////////////////////////////////////////////////////////
    DecoderFaultModelMode faultModelMode = DecoderFaultModelMode::adaptive;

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
    /// is expressed in existing correction rows so the decoder's return type is unchanged.
    ////////////////////////////////////////////////////////////
    void BuildLogicalRowProjection();

    ////////////////////////////////////////////////////////////
    /// @brief Removes correction distinctions invisible to the requested observables.
    /// @param rows Raw correction rows with odd parity.
    /// @return Canonical rows with the same requested parity vector, or unchanged full-frame rows.
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> ProjectLogicalRows(const std::set<std::size_t>& rows) const;

    ////////////////////////////////////////////////////////////
    /// @brief Rebuild unambiguous original-fault parity lifts for non-graphlike models.
    ///
    /// Conflicting single-fault explanations retain ordinary correlated matching.
    ////////////////////////////////////////////////////////////
    void BuildSingleFaultLifts();

    ////////////////////////////////////////////////////////////
    /// @brief Original column matching a nonempty observed syndrome, if parity is unambiguous.
    ///
    /// @param rows Detector rows with odd observed parity.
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
    /// Independent column construction uses par_unseq; worker exceptions are rethrown
    /// after each parallel stage; callbacks retain exceptions until then.
    ///
    /// @param faultEvents Fault outcomes produced or loaded by the encoding.
    /// @param noise Unused; topology is derived entirely from the supplied outcomes.
    ////////////////////////////////////////////////////////////
    void BuildTopologyFromFaultEvents(const std::vector<FaultEvent>& faultEvents, const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds the live joint PyMatching graph from edge specs/weights.
    ///
    /// @param rebuildLifts False retains lifts when the active column support is unchanged.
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
    /// @param representatives Optional output mapping edge classes to their parity-carrying backend edges.
    /// @param populateCorrelations False omits the two-pass metadata for single-pass matching.
    /// @return Newly constructed joint graph.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<pm::UserGraph> CreateUserGraph(
        const std::vector<double>& weights,
        const std::vector<double>& columnProbabilities,
        std::vector<std::pair<std::uint64_t, std::uint64_t>>* representatives = nullptr,
        bool populateCorrelations = true) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes one merged MWPM weight for each cached edge spec.
    ///
    /// Uses @c effectiveColumnProbabilities and stores weights aligned with
    /// @c edgeSpecs.
    ////////////////////////////////////////////////////////////
    void ComputeMergedEdgeWeights();

    ////////////////////////////////////////////////////////////
    /// @brief Computes edge-class weights from arbitrary column probabilities.
    ///
    /// @param columnProbabilities Probabilities aligned with decoder columns.
    /// @return Weights aligned with @c edgeSpecs.
    ////////////////////////////////////////////////////////////
    std::vector<double> ComputeEdgeWeights(const std::vector<double>& columnProbabilities) const;

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds the inverse column-to-edge-component index.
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
    /// A rewrite preserves the sign of the edge it changes. With @f$Q=P(B\mid A)@f$, an edge with
    /// nonnegative weight receives @f$\ln((1-\min(Q,1/2))/\min(Q,1/2))@f$; an edge with
    /// @f$P(B)>1/2@f$ is unchanged for @f$Q\ge P(B)@f$, receives @f$\ln((1-Q)/Q)@f$ for
    /// @f$1/2\le Q<P(B)@f$, and receives zero for @f$Q<1/2@f$.
    ///
    /// @param graph Graph whose representative weighted edges are populated.
    /// @param representativeEdges Graph endpoints aligned with @c edgeSpecs.
    /// @param columnProbabilities Probabilities aligned with decoder columns.
    ////////////////////////////////////////////////////////////
    void PopulateCorrelationMetadata(
        pm::UserGraph& graph,
        const std::vector<std::pair<std::uint64_t, std::uint64_t>>& representativeEdges,
        const std::vector<double>& columnProbabilities) const;

    ////////////////////////////////////////////////////////////
    /// @brief Recomputes weights from @p noise without reading persisted weights.
    ///
    /// Resolving channel probabilities may read or populate channel caches.
    ///
    /// @param noise Active noise model/parameter lane.
    ////////////////////////////////////////////////////////////
    void LoadOrComputeWeights(const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Computes column probabilities and merged edge weights for @p noise.
    ///
    /// Cached-topology instances resolve independent columns with par_unseq after
    /// building the probability context serially. Worker exceptions propagate afterward.
    /// Resolved probabilities are then divided by their sum over non-boundary columns, so
    /// weights follow each fault's share of the total rather than the overall noise strength.
    /// Synthetic boundary columns are not divided and keep their fixed outcome probability.
    ///
    /// @param noise Active noise model used to resolve current operation probabilities.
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
    /// Uses the configured sampling labels without Pauli substitution. Each column
    /// retains its original operation and conditional measurement-branch probability.
    /// For signed decompositions these probabilities describe the proposal distribution; they do not define a CPTP
    /// fault model.
    ///
    /// @param noise Active noise model whose localization schedule is initialized.
    /// @return Lookup used by @c ResolveColumnProbability.
    /// @throws std::invalid_argument If a sampling probability is nonfinite or outside [0, 1].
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
    ///
    /// @param topologyPath Path to @c Topology.bin.
    /// @param expectedContextKey Cache context key expected for this decoder.
    ////////////////////////////////////////////////////////////
    void LoadTopology(const std::filesystem::path& topologyPath, const std::string& expectedContextKey);

    ////////////////////////////////////////////////////////////
    /// @brief Checks cached columns against the current assembled fault outcomes.
    ///
    /// Validates physical events, conditional probabilities, local branch identifiers,
    /// detector parity, and logical correction parity before reusing derived topology.
    /// The constructor rebuilds on a mismatch or an unregistered row.
    ///
    /// @param faultEvents Current decoder-training outcomes, including logical probe assembly.
    /// @return True when every cached column matches its current source outcome.
    /// @throws std::out_of_range If a source detector or logical row is absent.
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
    /// Creates parent directories and checks the final stream state.
    ///
    /// @param topologyPath Path to write @c Topology.bin.
    ////////////////////////////////////////////////////////////
    void SaveTopology(const std::filesystem::path& topologyPath) const;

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
    /// @param noise Noise model whose active parameter is being cached.
    /// @return Current positive parameter, or the configured upper range endpoint otherwise.
    ////////////////////////////////////////////////////////////
    static double ActiveNoiseParameter(const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Sentinel node id used to represent PyMatching boundary edges.
    ///
    /// @return Boundary sentinel node id.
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
    /// @brief Whether this instance is allowed to use decoder-derived caches.
    ////////////////////////////////////////////////////////////
    bool cacheEnabled = false;
};

////////////////////////////////////////////////////////////
/// @brief Detects changes to a previously validated topology, including readable corruption.
///
/// This noncryptographic checksum detects accidental corruption and offers no protection against deliberate tampering.
///
/// @param path Serialized decoder topology file.
/// @return Checksum of the complete file contents.
////////////////////////////////////////////////////////////
std::uint64_t TopologyChecksum(const std::filesystem::path& path);

#endif
