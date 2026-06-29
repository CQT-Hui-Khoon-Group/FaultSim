////////////////////////////////////////////////////////////
/// @file MWPM.hpp
/// @brief Minimum Weight Perfect Matching decoder implementation.
////////////////////////////////////////////////////////////

#ifndef MWPM_HPP
#define MWPM_HPP

#include <pymatching/sparse_blossom/driver/user_graph.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DecoderBase.hpp"

class Encoding;
class EncodingBase;

////////////////////////////////////////////////////////////
/// @struct MWPMColumnDescriptor
/// @brief Compact decoder-column metadata needed to refresh MWPM weights.
///
/// A column represents one decoder-relevant fault outcome.  It intentionally
/// keeps only the fault identity and outcome multiplier needed to resolve a
/// current noise-dependent probability; full @c FaultOutcome detector and
/// observable payloads are converted into MWPM topology and then discarded.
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
  /// @brief First detector-node row in the MWPM graph.
  ////////////////////////////////////////////////////////////
  std::uint64_t firstDetectorNodeID = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Second detector-node row, or @c MWPM::BoundaryNode() sentinel.
  ////////////////////////////////////////////////////////////
  std::uint64_t secondDetectorNodeID = 0;

  ////////////////////////////////////////////////////////////
  /// @brief Logical-observable rows toggled by this graph edge class.
  ////////////////////////////////////////////////////////////
  std::set<std::uint64_t> logicalRows;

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
/// records which fault locations are active and the current probability of each
/// localized fault operation, keyed by circuit location plus operation label.
////////////////////////////////////////////////////////////
struct MWPMFaultProbabilityContext {
  ////////////////////////////////////////////////////////////
  /// @brief Current parent-event probability keyed by location and operation.
  ////////////////////////////////////////////////////////////
  std::unordered_map<std::string, double> operationProbabilities;

  ////////////////////////////////////////////////////////////
  /// @brief Location keys present in the active localized schedule.
  ////////////////////////////////////////////////////////////
  std::unordered_set<std::string> activeLocationKeys;

  ////////////////////////////////////////////////////////////
  /// @brief Whether cached topology contains every active localized event.
  ////////////////////////////////////////////////////////////
  bool topologyCoversActiveLocalization = false;
};

////////////////////////////////////////////////////////////
/// @class MWPM
/// @brief Implements the Minimum-Weight Perfect Matching decoder.
////////////////////////////////////////////////////////////
class MWPM : public DecoderBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM from encoding context and decoder-derived caches.
    ///
    /// Loads compact MWPM topology and weights when available.  If topology is
    /// absent, stale, or corrupt, this constructor asks @p encoding for cached
    /// or generated fault outcomes, converts them into MWPM topology, and then
    /// discards the fault outcomes.
    ///
    /// @param encoding Encoding wrapper owning the fault-outcome cache.
    /// @param noise Active noise model used to validate topology and weight edges.
    /// @param circuitIdentifier Circuit identifier used in decoder cache paths.
    ////////////////////////////////////////////////////////////
    MWPM(
        const Encoding& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM directly from a concrete encoding implementation.
    ///
    /// This overload lets encodings request decoder-derived caches for a
    /// component circuit context without going back through the owning wrapper.
    ///
    /// @param encoding Concrete encoding that owns fault-outcome generation.
    /// @param noise Active noise model used to validate topology and weight edges.
    /// @param circuitIdentifier Component circuit identifier used for decoder cache paths.
    ////////////////////////////////////////////////////////////
    MWPM(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs MWPM from transient fault events for tests/benchmarks.
    ///
    /// Builds compact topology and weights from @p faultEvents without using
    /// decoder-derived disk caches and without retaining the input vector.
    ///
    /// @param faultEvents Synthetic or precomputed fault outcomes.
    /// @param noise Active noise model used to resolve initial edge weights.
    ////////////////////////////////////////////////////////////
    MWPM(
        const std::vector<FaultEvent>& faultEvents,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor rebuilding non-copyable PyMatching state.
    ///
    /// @param other Decoder whose cached topology, lookup tables, and weights
    /// are copied before rebuilding the live @c pm::UserGraph.
    ////////////////////////////////////////////////////////////
    MWPM(
        const MWPM& other);

    ////////////////////////////////////////////////////////////
    /// @brief Decodes the given defects using PyMatching.
    ///
    /// @param defects Detector identities observed in one shot.
    /// @return Predicted logical observable flips by logical qubit coordinate.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>> Decode(
        const std::vector<Detector>& defects) override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of this decoder.
    ///
    /// @return Deep copy with an independently rebuilt PyMatching graph.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<DecoderBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Recomputes or reloads noise-dependent graph weights.
    ///
    /// The compact topology is preserved.  Only effective column probabilities,
    /// merged edge weights, and the live PyMatching graph are refreshed.
    ///
    /// @param noise Active noise model/parameter lane.
    ////////////////////////////////////////////////////////////
    void RefreshDecoderWeights(
        const Noise& noise) override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Clears all topology, lookup, probability, and graph state.
    ////////////////////////////////////////////////////////////
    void ClearTopology();

    ////////////////////////////////////////////////////////////
    /// @brief Converts full fault outcomes into compact MWPM topology.
    ///
    /// Registers detector rows, observable rows, column descriptors, logical
    /// observable columns, and graph edge specs.  The resulting state is
    /// sufficient for later graph rebuilds and weight refreshes.
    ///
    /// @param faultEvents Fault outcomes produced or loaded by the encoding.
    /// @param noise Noise model associated with the topology build.
    ////////////////////////////////////////////////////////////
    void BuildTopologyFromFaultEvents(
        const std::vector<FaultEvent>& faultEvents,
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds the live PyMatching user graph from edge specs/weights.
    ////////////////////////////////////////////////////////////
    void BuildUserGraph();

    ////////////////////////////////////////////////////////////
    /// @brief Computes one merged MWPM weight for each cached edge spec.
    ///
    /// Uses @c effectiveColumnProbabilities and stores weights aligned with
    /// @c edgeSpecs.
    ////////////////////////////////////////////////////////////
    void ComputeMergedEdgeWeights();

    ////////////////////////////////////////////////////////////
    /// @brief Rebuilds exact single-fault lookup from active column weights.
    ////////////////////////////////////////////////////////////
    void ComputeExactSyndromeCorrections();

    ////////////////////////////////////////////////////////////
    /// @brief Loads cached weights for @p noise or recomputes and saves them.
    ///
    /// @param noise Active noise model/parameter lane.
    ////////////////////////////////////////////////////////////
    void LoadOrComputeWeights(
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Computes column probabilities and merged edge weights for @p noise.
    ///
    /// @param noise Active noise model used to resolve current operation probabilities.
    ////////////////////////////////////////////////////////////
    void ComputeWeights(
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves the current effective probability for one decoder column.
    ///
    /// The parent fault-event probability is read from @p probabilityContext
    /// using the descriptor's location and operation label, then multiplied by
    /// the descriptor's conditional outcome probability.
    ///
    /// @param descriptor Compact column metadata.
    /// @param noise Active noise model used for fallback probability resolution.
    /// @param probabilityContext Current localized fault probability lookup.
    /// @return Current probability assigned to the decoder column.
    ////////////////////////////////////////////////////////////
    double ResolveColumnProbability(
        const MWPMColumnDescriptor& descriptor,
        const Noise& noise,
        const MWPMFaultProbabilityContext& probabilityContext) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds current fault-operation probability lookup from @p noise.
    ///
    /// @param noise Active noise model whose localization schedule is initialized.
    /// @return Lookup used by @c ResolveColumnProbability.
    ////////////////////////////////////////////////////////////
    MWPMFaultProbabilityContext BuildFaultProbabilityContext(
        const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether cached topology includes all active localized faults.
    ///
    /// @param noise Active noise model whose localization schedule is initialized.
    /// @return True when every non-identity active fault operation has a column descriptor.
    ////////////////////////////////////////////////////////////
    bool TopologyCoversLocalization(
        const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads and validates compact MWPM topology from disk.
    ///
    /// @param topologyPath Path to @c Topology.bin.
    /// @param expectedContextKey Cache context key expected for this decoder.
    ////////////////////////////////////////////////////////////
    void LoadTopology(
        const std::filesystem::path& topologyPath,
        const std::string& expectedContextKey);

    ////////////////////////////////////////////////////////////
    /// @brief Serializes compact MWPM topology to disk.
    ///
    /// @param topologyPath Path to write @c Topology.bin.
    ////////////////////////////////////////////////////////////
    void SaveTopology(
        const std::filesystem::path& topologyPath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts structured defect detectors into PyMatching node rows.
    ///
    /// @param defects Detector identities observed in one shot.
    /// @return Node row ids used by PyMatching.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> DefectsToRows(
        const std::vector<Detector>& defects) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts PyMatching observable parity rows into logical flips.
    ///
    /// @param observableParity Logical-observable parity rows returned by PyMatching.
    /// @return Logical qubit coordinates mapped to flipped Pauli observables.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>> ObservableRowsToLogicalFlips(
        const std::vector<std::uint8_t>& observableParity) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts logical-observable row ids to logical flip labels.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>> LogicalRowsToLogicalFlips(
        const std::set<std::uint64_t>& logicalRows) const;

    ////////////////////////////////////////////////////////////
    /// @brief Looks up the registered row for a detector.
    ////////////////////////////////////////////////////////////
    std::size_t DetectorRow(
        const Detector& detector) const;

    ////////////////////////////////////////////////////////////
    /// @brief Looks up the registered row for a logical observable.
    ////////////////////////////////////////////////////////////
    std::size_t ObservableRow(
        const QubitCoordinates& logicalQubit,
        char observable) const;

    ////////////////////////////////////////////////////////////
    /// @brief Registers a detector identity and assigns its decoder row if new.
    ////////////////////////////////////////////////////////////
    void RegisterDetector(
        const Detector& detector);

    ////////////////////////////////////////////////////////////
    /// @brief Registers a logical observable row if new.
    ////////////////////////////////////////////////////////////
    void RegisterObservable(
        const QubitCoordinates& logicalQubit,
        char observable);

    ////////////////////////////////////////////////////////////
    /// @brief Splits a multi-detector fault outcome into graph-edge pairs.
    ///
    /// @param detectorRows Detector rows toggled by one decoder column.
    /// @return Pair or boundary edges used to represent that column in MWPM.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::uint64_t, std::uint64_t>> PairMultiDetectorOutcome(
        std::vector<std::uint64_t> detectorRows) const;

    ////////////////////////////////////////////////////////////
    /// @brief Estimates graph distance between two detector rows for pairing.
    ////////////////////////////////////////////////////////////
    std::uint64_t DetectorDistance(
        std::uint64_t lhsRow,
        std::uint64_t rhsRow) const;

    ////////////////////////////////////////////////////////////
    /// @brief Canonicalizes detector-detector or detector-boundary edge ids.
    ////////////////////////////////////////////////////////////
    static std::pair<std::uint64_t, std::uint64_t> EdgeKey(
        std::uint64_t firstDetectorNodeID,
        std::uint64_t secondDetectorNodeID);

    ////////////////////////////////////////////////////////////
    /// @brief Converts a probability into MWPM log-likelihood edge weight.
    ////////////////////////////////////////////////////////////
    static double ProbabilityToWeight(
        double probability);

    ////////////////////////////////////////////////////////////
    /// @brief Combines probabilities for decoder columns sharing one edge class.
    ////////////////////////////////////////////////////////////
    static double MergeEquivalentColumnProbabilities(
        const std::vector<std::size_t>& columns,
        const std::vector<double>& columnProbabilities,
        const std::vector<MWPMColumnDescriptor>& descriptors);

    ////////////////////////////////////////////////////////////
    /// @brief Returns a representative detector coordinate/cycle component.
    ////////////////////////////////////////////////////////////
    static std::pair<QubitCoordinates, std::uint64_t> FirstDetectorComponent(
        const Detector& detector);

    ////////////////////////////////////////////////////////////
    /// @brief Toggles a sparse binary matrix entry in a set-backed column.
    ////////////////////////////////////////////////////////////
    static void ToggleSparseMatrixEntry(
        std::set<std::uint64_t>& columnRows,
        std::uint64_t row);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a deterministic key for a structured detector identity.
    ////////////////////////////////////////////////////////////
    static std::string CanonicalDetectorKey(
        const Detector& detector);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a deterministic key for a logical observable row.
    ////////////////////////////////////////////////////////////
    static std::string ObservableKey(
        const QubitCoordinates& logicalQubit,
        char observable);

    ////////////////////////////////////////////////////////////
    /// @brief Builds a deterministic key for a sorted detector-row syndrome.
    ////////////////////////////////////////////////////////////
    static std::string CanonicalDetectorRowSetKey(
        const std::vector<std::uint64_t>& detectorRows);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the MWPM topology cache root for this instance.
    ////////////////////////////////////////////////////////////
    static std::filesystem::path BuildCacheRoot(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the topology-cache context key used to reject stale files.
    ////////////////////////////////////////////////////////////
    static std::string BuildTopologyContextKey(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Lists non-identity operation labels represented at one fault site.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> FaultOutcomeOperationLabels(
        const Noise& noise,
        const CircuitLocation& circuitLocation,
        std::uint8_t channelIndex,
        double configuredWeight,
        double noiseParameter);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the active scalar noise parameter for cache lane selection.
    ////////////////////////////////////////////////////////////
    static double ActiveNoiseParameter(
        const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Sentinel node id used to represent PyMatching boundary edges.
    ////////////////////////////////////////////////////////////
    static constexpr std::uint64_t BoundaryNode() {
      return std::numeric_limits<std::uint64_t>::max();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Live PyMatching graph rebuilt from cached topology and weights.
    ////////////////////////////////////////////////////////////
    pm::UserGraph userGraph;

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
    std::vector<std::set<std::uint64_t>> logicalObservableMatrix;

    ////////////////////////////////////////////////////////////
    /// @brief Compact per-column metadata used for later noise reweighting.
    ////////////////////////////////////////////////////////////
    std::vector<MWPMColumnDescriptor> columnDescriptors;

    ////////////////////////////////////////////////////////////
    /// @brief Cacheable graph topology, aligned with @c edgeWeights.
    ////////////////////////////////////////////////////////////
    std::vector<MWPMEdgeSpec> edgeSpecs;

    ////////////////////////////////////////////////////////////
    /// @brief Decoder columns grouped by exact detector-row syndrome.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::vector<std::size_t>> exactSyndromeColumns;

    ////////////////////////////////////////////////////////////
    /// @brief Active exact single-fault corrections with unambiguous logical parity.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::set<std::uint64_t>> exactSyndromeLogicalRows;

    ////////////////////////////////////////////////////////////
    /// @brief Current noise-resolved probability for each decoder column.
    ////////////////////////////////////////////////////////////
    std::vector<double> effectiveColumnProbabilities;

    ////////////////////////////////////////////////////////////
    /// @brief Current merged graph-edge weights, aligned with @c edgeSpecs.
    ////////////////////////////////////////////////////////////
    std::vector<double> edgeWeights;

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

#endif  // MWPM_HPP
