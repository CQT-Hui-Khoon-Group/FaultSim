////////////////////////////////////////////////////////////
/// @file MWPM.cpp
/// @brief Implements the Minimum Weight Perfect Matching decoder.
///
/// Builds detector graphs from calibrated fault outcomes, assigns probabilistic
/// edge weights, and solves matching problems for observed syndromes. Validated
/// topology caches and diagnostic snapshots support reuse and saved-trial replay.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "MWPM.hpp"

#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Operations.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Utility.hpp>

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
#include <memory>
#include <mutex>
#include <numeric>
#include <pymatching/sparse_blossom/driver/mwpm_decoding.h>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <syncstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Largest difference between the probabilities recorded for one label/branch state at one location.
////////////////////////////////////////////////////////////
static constexpr double MWPM_DUPLICATE_STATE_PROBABILITY_TOLERANCE = 1e-15;

std::uint64_t TopologyChecksum(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot read topology checksum: " + path.string());
  }
  return HashFnv1a64(input);
}

////////////////////////////////////////////////////////////
/// @brief Returns the mutex that serializes topology builds for one cache folder within this process.
///
/// @param cacheRoot Decoder cache folder whose topology is built.
/// @return Mutex shared by every decoder in this process that builds into @p cacheRoot.
////////////////////////////////////////////////////////////
static std::mutex& TopologyBuildMutex(const std::filesystem::path& cacheRoot) {
  static std::mutex registryMutex;
  static std::map<std::filesystem::path, std::mutex> buildMutexes;
  const std::lock_guard lock(registryMutex);
  return buildMutexes[cacheRoot];
}

MWPM::MWPM(
    const Encoding& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    DecoderFaultModelMode mode)
    : MWPM(encoding(), noise, circuitIdentifier, mode) {
}

MWPM::MWPM(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    DecoderFaultModelMode mode)
    : faultModelMode(mode) {
  cacheRoot = BuildCacheRoot(encoding, noise, circuitIdentifier);
  topologyContextKey = BuildTopologyContextKey(encoding, noise, circuitIdentifier);
  bool fullFrame = false;
  std::vector<PauliEigenstate> calibratedInitializations;
  // Select readouts before cache coalescing: shared calibration does not imply
  // interchangeable observables. A fidelity context retains the full frame.
  for (const auto& [initialization, observable, circuit] :
       ResolveFaultOutcomeCacheContexts(encoding, circuitIdentifier, false)) {
    fullFrame |= observable.second.empty();
    requestedObservables.push_back({false, observable.second});
    calibratedInitializations.push_back(initialization);
  }
  if (fullFrame) {
    requestedObservables.clear();
  }
  std::sort(requestedObservables.begin(), requestedObservables.end());
  requestedObservables.erase(
      std::unique(requestedObservables.begin(), requestedObservables.end()), requestedObservables.end());
  if (!requestedObservables.empty()) {
    topologyContextKey += "|JointPauliParity:" + nlohmann::json(requestedObservables).dump();
  }
  cacheEnabled = true;

  if (ShouldInvalidateCache() || ShouldInvalidateDataCache("Decoding", DecoderFaultModelIdentifier(faultModelMode))) {
    ClearCachePath(cacheRoot);
  }

  const std::filesystem::path topologyPath = cacheRoot / "Topology.bin";
  const auto* correctionCode = dynamic_cast<const ErrorCorrectionCodeBase*>(&encoding);
  const std::string modelIdentity =
      (correctionCode ? correctionCode->GetFaultCalibrationIdentity(noise, calibratedInitializations, faultModelMode)
                      : std::string{});
  const auto validationPath = cacheRoot / "Topology.validation";
  bool loadedTopology = false;
  bool validatedModel = false;
  std::uint64_t topologyChecksum = 0;
  const auto LoadSavedTopology = [&]() {
    loadedTopology = false;
    validatedModel = false;
    if (!std::filesystem::exists(topologyPath)) {
      return;
    }
    try {
      topologyChecksum = LoadTopology(topologyPath, topologyContextKey);
      loadedTopology =
          (TopologyCoversLocalization(noise) &&
           (!correctionCode || TopologyCoversDetectors(correctionCode->GetRegisteredDetectors())));
      if (loadedTopology && !modelIdentity.empty()) {
        std::ifstream validation(validationPath);
        if (validation) {
          const auto saved = nlohmann::json::parse(validation);
          validatedModel =
              (saved.at("model") == modelIdentity && saved.at("checksum").is_number_unsigned() &&
               saved.at("checksum").get<std::uint64_t>() == topologyChecksum);
          if (!validatedModel) {
            loadedTopology = false;
          }
        }
      }
    } catch (const std::exception&) {
      ClearTopology();
      loadedTopology = false;
    }
  };

  LoadSavedTopology();
  std::unique_lock<std::mutex> buildLock;
  if (!loadedTopology || !validatedModel) {
    buildLock = std::unique_lock<std::mutex>(TopologyBuildMutex(cacheRoot));
    LoadSavedTopology();
  }

  if (!loadedTopology || !validatedModel) {
    if (!Quiet()) {
      std::osyncstream(std::cout) << "MWPM: validating fault outcomes ("
                                  << (loadedTopology ? "model not validated" : "topology missing or rejected") << ") | "
                                  << cacheRoot.string() << std::endl;
    }
    const auto& literalEvents = encoding.GetFaultOutcomes(noise, circuitIdentifier, faultModelMode);
    const auto faultEvents =
        ((faultModelMode == DecoderFaultModelMode::ADAPTIVE)
             ? literalEvents
             : CanonicalizeDecoderFaults({faultModelMode, literalEvents}, noise));
    if (!loadedTopology || !TopologyMatchesFaultEvents(faultEvents)) {
      ClearTopology();
      BuildTopologyFromFaultEvents(faultEvents);
      topologyChecksum = SaveTopology(topologyPath);
    }
    if (!modelIdentity.empty()) {
      // The checksum is of the bytes this process wrote or parsed, so a topology another process published since
      // is never validated for this model.
      const nlohmann::json identity = {{"model", modelIdentity}, {"checksum", topologyChecksum}};
      WriteFileAtomically(validationPath, [&](std::ostream& validation) { validation << identity.dump(); });
    }
  } else if (!Quiet()) {
    std::osyncstream(std::cout) << "MWPM: reused validated topology | " << cacheRoot.string() << std::endl;
  }
  if (buildLock.owns_lock()) {
    buildLock.unlock();
  }

  ComputeWeights(noise);
  BuildUserGraph();
}

MWPM::MWPM(
    const std::vector<FaultEvent>& faultEvents,
    const Noise& noise,
    const std::vector<PauliOperator>& observables)
    : requestedObservables(observables) {
  cacheRoot.clear();
  topologyContextKey.clear();
  cacheEnabled = false;
  BuildTopologyFromFaultEvents(faultEvents);
  ComputeWeights(noise);
  BuildUserGraph();
}

MWPM::MWPM(
    const DecoderFaultCalibration& calibration,
    const Noise& noise,
    const std::vector<PauliOperator>& observables)
    : faultModelMode(calibration.mode), requestedObservables(observables) {
  const auto events = CanonicalizeDecoderFaults(calibration, noise);
  BuildTopologyFromFaultEvents(events);
  ComputeWeights(noise);
  BuildUserGraph();
}

MWPM::MWPM(const MWPM& other)
    : faultModelMode(other.faultModelMode),
      requestedObservables(other.requestedObservables),
      logicalRowProjection(other.logicalRowProjection),
      detectorToRow(other.detectorToRow),
      rowToDetector(other.rowToDetector),
      observableToRow(other.observableToRow),
      rowToObservable(other.rowToObservable),
      logicalObservableMatrix(other.logicalObservableMatrix),
      detectorRowsByColumn(other.detectorRowsByColumn),
      columnDescriptors(other.columnDescriptors),
      edgeSpecs(other.edgeSpecs),
      edgeIndicesByColumn(other.edgeIndicesByColumn),
      effectiveColumnProbabilities(other.effectiveColumnProbabilities),
      edgeProbabilities(other.edgeProbabilities),
      edgeWeights(other.edgeWeights),
      cacheRoot(other.cacheRoot),
      topologyContextKey(other.topologyContextKey),
      cacheEnabled(other.cacheEnabled) {
  BuildUserGraph();
}

QubitPauliCorrections MWPM::Decode(const std::vector<Detector>& defects) {
  std::vector<std::uint64_t> detectionEvents = DefectsToRows(defects);
  if (!userGraph) {
    throw std::runtime_error("MWPM::Decode: matching graph is not initialized.");
  }

  if (const auto lift = SingleFaultLift(detectionEvents)) {
    std::vector<std::uint8_t> parity(rowToObservable.size(), 0);
    for (const auto row : logicalObservableMatrix.at(*lift)) {
      parity.at(row) = 1;
    }
    return ObservableRowsToLogicalFlips(parity);
  }

  // Use the same selected-edge path as diagnostics: equal-cost alternatives can
  // carry different logical labels, so independently extracting a packed mask is unsafe.
  const std::set<std::pair<std::size_t, std::size_t>> selectedPairs = SelectMatchingEdges(detectionEvents);
  std::vector<std::uint8_t> observableParity(rowToObservable.size(), 0);
  for (const auto& [first, second] : selectedPairs) {
    const auto& node = userGraph->nodes.at(first);
    const auto& edge = *node.neighbors.at(node.index_of_neighbor(second)).edge_it;
    for (const auto row : edge.observable_indices) {
      observableParity.at(row) ^= 1;
    }
  }
  return ObservableRowsToLogicalFlips(observableParity);
}

std::set<std::pair<std::size_t, std::size_t>> MWPM::SelectMatchingEdges(const std::vector<std::uint64_t>& rows) {
  const auto Collect = [](const std::vector<std::int64_t>& selected) {
    std::set<std::pair<std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < selected.size(); i += 2) {
      const auto first = static_cast<std::size_t>(selected[i]);
      const std::size_t second = ((selected[i + 1] < 0) ? BOUNDARY_NODE : static_cast<std::size_t>(selected[i + 1]));
      pairs.emplace(std::min(first, second), std::max(first, second));
    }
    return pairs;
  };
  std::vector<std::int64_t> selected;
  if (edgeCountGraph && !hasNegativeWeights) {
    std::map<DetectorFamily, std::size_t> defects;
    bool withinLimit = true;
    for (const auto row : rows) {
      withinLimit = (withinLimit && (++defects[rowToDetector.at(row).family] <= 2 * correctableEdges));
    }
    if (withinLimit) {
      pm::decode_detection_events_to_edges(edgeCountGraph->get_mwpm_with_search_graph(), rows, selected);
      auto pairs = Collect(selected);
      std::map<DetectorFamily, std::size_t> used;
      for (const auto& [first, second] : pairs) {
        const auto& node = edgeCountGraph->nodes.at(first);
        const double weight = node.neighbors.at(node.index_of_neighbor(second)).edge_it->weight;
        if (weight == 0.0) {
          continue;
        }
        withinLimit = (withinLimit && (weight == 1.0) && (++used[rowToDetector.at(first).family] <= correctableEdges));
      }
      if (withinLimit) {
        return pairs;
      }
      selected.clear();
    }
  }
  pm::decode_detection_events_to_edges_with_edge_correlations(userGraph->get_mwpm_with_search_graph(), rows, selected);
  return Collect(selected);
}

std::unique_ptr<DecoderBase> MWPM::Clone() const {
  return std::make_unique<MWPM>(*this);
}

QubitPauliCorrections MWPM::DecodeWithDiagnostics(const std::vector<Detector>& defects, DecoderDiagnostic& diagnostic) {
  if (!userGraph) {
    throw std::runtime_error("MWPM diagnostic graph is not initialized.");
  }
  diagnostic = {};
  diagnostic.detectors = rowToDetector;
  diagnostic.flips = DefectsToRows(defects);
  if (const auto lift = SingleFaultLift(diagnostic.flips)) {
    diagnostic.singleFaultLift = true;
    const std::set<std::size_t> selectedEdges(
        edgeIndicesByColumn.at(*lift).begin(), edgeIndicesByColumn.at(*lift).end());
    for (std::size_t index = 0; index < edgeSpecs.size(); ++index) {
      const auto& spec = edgeSpecs[index];
      DecoderDiagnosticEdge edge;
      edge.first = spec.firstDetectorNodeID;
      if (spec.secondDetectorNodeID != BOUNDARY_NODE) {
        edge.second = spec.secondDetectorNodeID;
      }
      edge.weight = edgeWeights.at(index);
      edge.selected = selectedEdges.contains(index);
      edge.syntheticBoundary = std::all_of(spec.columns.begin(), spec.columns.end(), [&](const auto column) {
        return columnDescriptors[column].syntheticBoundary;
      });
      for (const auto column : spec.columns) {
        if (!columnDescriptors[column].syntheticBoundary && effectiveColumnProbabilities[column] > 0) {
          edge.operationLabels.insert(columnDescriptors[column].operationLabel);
        }
      }
      diagnostic.edges.push_back(std::move(edge));
    }
    std::vector<std::uint8_t> parity(rowToObservable.size(), 0);
    for (const auto row : logicalObservableMatrix.at(*lift)) {
      parity.at(row) = 1;
    }
    const auto result = ObservableRowsToLogicalFlips(parity);
    diagnostic.predictedFlips.insert(result.begin(), result.end());
    return result;
  }
  const std::set<std::pair<std::size_t, std::size_t>> selectedPairs = SelectMatchingEdges(diagnostic.flips);
  std::vector<std::uint8_t> parity(rowToObservable.size(), 0);
  for (std::size_t index = 0; index < edgeSpecs.size(); ++index) {
    const auto& spec = edgeSpecs[index];
    DecoderDiagnosticEdge record;
    record.first = spec.firstDetectorNodeID;
    if (spec.secondDetectorNodeID != BOUNDARY_NODE) {
      record.second = spec.secondDetectorNodeID;
    }
    record.weight = edgeWeights.at(index);
    record.selected = selectedPairs.contains(representativeGraphEdges.at(index));
    record.syntheticBoundary = std::all_of(spec.columns.begin(), spec.columns.end(), [&](const auto column) {
      return columnDescriptors[column].syntheticBoundary;
    });
    if (record.selected) {
      for (const auto observable : spec.logicalRows) {
        parity.at(observable) ^= 1;
      }
    }
    for (const auto column : spec.columns) {
      if (effectiveColumnProbabilities.at(column) > 0.0 && !columnDescriptors.at(column).syntheticBoundary) {
        record.operationLabels.insert(columnDescriptors.at(column).operationLabel);
      }
    }
    diagnostic.edges.push_back(std::move(record));
  }
  const auto result = ObservableRowsToLogicalFlips(parity);
  diagnostic.predictedFlips.insert(result.begin(), result.end());
  return result;
}

void MWPM::RefreshDecoderWeights(const Noise& noise) {
  const auto previous = effectiveColumnProbabilities;
  ComputeWeights(noise);
  if (previous == effectiveColumnProbabilities) {
    return;
  }
  const bool supportChanged =
      (previous.size() != effectiveColumnProbabilities.size() ||
       !std::equal(
           previous.begin(), previous.end(), effectiveColumnProbabilities.begin(), [](double before, double after) {
             return (before > 0) == (after > 0);
           }));
  BuildUserGraph(supportChanged);
}

void MWPM::ClearTopology() {
  userGraph.reset();
  representativeGraphEdges.clear();
  detectorToRow.clear();
  rowToDetector.clear();
  observableToRow.clear();
  rowToObservable.clear();
  logicalRowProjection.clear();
  logicalObservableMatrix.clear();
  detectorRowsByColumn.clear();
  columnDescriptors.clear();
  edgeSpecs.clear();
  edgeIndicesByColumn.clear();
  effectiveColumnProbabilities.clear();
  edgeProbabilities.clear();
  edgeWeights.clear();
}

void MWPM::BuildTopologyFromFaultEvents(const std::vector<FaultEvent>& faultEvents) {
  ClearTopology();
  std::vector<const FaultOutcome*> columnSources;

  for (const FaultEvent& faultEvent : faultEvents) {
    if (faultEvent.faultOperationType.empty()) {
      throw std::invalid_argument("MWPM::BuildTopologyFromFaultEvents: fault operation type cannot be empty.");
    }
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      if (!std::isfinite(outcome.probability) || outcome.probability < 0.0 || outcome.probability > 1.0) {
        throw std::invalid_argument(
            "MWPM::BuildTopologyFromFaultEvents: fault outcome probability must be finite and in [0, 1].");
      }
      MWPMColumnDescriptor descriptor;
      descriptor.circuitLocation = faultEvent.circuitLocation;
      descriptor.operationLabel = faultEvent.faultOperationType;
      descriptor.branchId = outcome.branchId;
      descriptor.outcomeProbability = outcome.probability;
      descriptor.syntheticBoundary = faultEvent.synthetic;
      columnDescriptors.push_back(std::move(descriptor));
      columnSources.push_back(&outcome);

      for (const Detector& detector : outcome.detectors) {
        RegisterDetector(detector);
      }
      for (const auto& [logicalQubit, observables] : outcome.observables) {
        for (char observable : observables) {
          if (observable != 'X' && observable != 'Z') {
            throw std::invalid_argument("MWPM::BuildTopologyFromFaultEvents: logical observable must be 'X' or 'Z'.");
          }
          RegisterObservable(logicalQubit, observable);
        }
      }
    }
  }

  BuildLogicalRowProjection();

  ////////////////////////////////////////////////////////////
  /// @brief Detector rows with odd parity, grouped by detector family.
  ////////////////////////////////////////////////////////////
  using FamilyDetectorRows = std::map<DetectorFamily, std::set<std::uint64_t>>;
  std::vector<FamilyDetectorRows> decodingMatrix(columnSources.size());
  detectorRowsByColumn.resize(columnSources.size());
  logicalObservableMatrix.resize(columnSources.size());
  std::vector<std::size_t> columnIndices(columnSources.size());
  std::iota(columnIndices.begin(), columnIndices.end(), std::size_t{0});
  std::vector<std::exception_ptr> columnErrors(columnSources.size());
  // par, not par_unseq: workers catch and store exceptions, which unsequenced execution does not permit.
  std::for_each(std::execution::par, columnIndices.begin(), columnIndices.end(), [&](const std::size_t column) {
    try {
      const FaultOutcome& outcome = *columnSources[column];
      for (const Detector& detector : outcome.detectors) {
        const std::uint64_t detectorRow = DetectorRow(detector);
        ToggleSparseMatrixEntry(decodingMatrix[column][detector.family], detectorRow);
        ToggleSparseMatrixEntry(detectorRowsByColumn[column], detectorRow);
      }
      for (const auto& [logicalQubit, observables] : outcome.observables) {
        for (char observable : observables) {
          const std::size_t logicalRow = ObservableRow(logicalQubit, observable);
          auto& columnRows = logicalObservableMatrix[column];
          const auto [it, inserted] = columnRows.insert(logicalRow);
          if (!inserted) {
            columnRows.erase(it);
          }
        }
      }
    } catch (...) {
      columnErrors[column] = std::current_exception();
    }
  });
  for (const auto& error : columnErrors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }

  edgeSpecs.clear();

  ////////////////////////////////////////////////////////////
  /// @struct ColumnEdgeContribution
  /// @brief One outcome column's contribution to a matching edge.
  ////////////////////////////////////////////////////////////
  struct ColumnEdgeContribution {
      ////////////////////////////////////////////////////////////
      /// @brief Detector family containing the graph edge.
      ////////////////////////////////////////////////////////////
      DetectorFamily detectorFamily = DetectorFamily::GENERIC;

      ////////////////////////////////////////////////////////////
      /// @brief First endpoint in the matching graph.
      ////////////////////////////////////////////////////////////
      std::uint64_t firstDetectorNodeID = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Second endpoint, possibly a boundary node.
      ////////////////////////////////////////////////////////////
      std::uint64_t secondDetectorNodeID = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Logical-observable rows toggled by this edge contribution.
      ////////////////////////////////////////////////////////////
      std::set<std::size_t> logicalRows;
  };

  std::vector<std::vector<ColumnEdgeContribution>> columnEdges(decodingMatrix.size());
  // par, not par_unseq: workers catch and store exceptions, which unsequenced execution does not permit.
  std::for_each(std::execution::par, columnIndices.begin(), columnIndices.end(), [&](const std::size_t column) {
    try {
      std::set<DetectorFamily> activeFamilies;
      for (const auto& [detectorFamily, detectorRows] : decodingMatrix[column]) {
        if (!detectorRows.empty()) {
          activeFamilies.insert(detectorFamily);
        }
      }
      if (activeFamilies.empty()) {
        return;
      }

      const DetectorFamily fallbackFamily =
          (activeFamilies.contains(DetectorFamily::GENERIC) ? DetectorFamily::GENERIC : *activeFamilies.begin());
      std::map<DetectorFamily, std::set<std::size_t>> logicalRowsByFamily;
      for (const std::size_t logicalRow : logicalObservableMatrix[column]) {
        const char correction = rowToObservable.at(logicalRow).second;
        const DetectorFamily preferredFamily =
            ((correction == 'X') ? DetectorFamily::Z_CHECK : DetectorFamily::X_CHECK);
        const DetectorFamily targetFamily =
            (activeFamilies.contains(preferredFamily) ? preferredFamily : fallbackFamily);
        logicalRowsByFamily[targetFamily].insert(logicalRow);
      }

      for (const auto& [detectorFamily, detectorRowSet] : decodingMatrix[column]) {
        if (detectorRowSet.empty()) {
          continue;
        }
        std::vector<std::uint64_t> detectorRows(detectorRowSet.begin(), detectorRowSet.end());
        const auto pairedEdges = PairMultiDetectorOutcome(std::move(detectorRows));
        if (pairedEdges.empty()) {
          continue;
        }
        std::size_t logicalEdgeIndex = 0;
        for (std::size_t pairIndex = 0; pairIndex < pairedEdges.size(); ++pairIndex) {
          if (pairedEdges[pairIndex].second == BOUNDARY_NODE) {
            logicalEdgeIndex = pairIndex;
            break;
          }
        }
        for (std::size_t pairIndex = 0; pairIndex < pairedEdges.size(); ++pairIndex) {
          columnEdges[column].push_back(
              {detectorFamily,
               pairedEdges[pairIndex].first,
               pairedEdges[pairIndex].second,
               (pairIndex == logicalEdgeIndex) ? ProjectLogicalRows(logicalRowsByFamily[detectorFamily])
                                               : std::set<std::size_t>{}});
        }
      }
    } catch (...) {
      columnErrors[column] = std::current_exception();
    }
  });
  for (const auto& error : columnErrors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }

  ////////////////////////////////////////////////////////////
  /// @brief Edge identity comprising detector family, ordered endpoints, and logical parity rows.
  ////////////////////////////////////////////////////////////
  using EdgeClassKey = std::tuple<DetectorFamily, std::uint64_t, std::uint64_t, std::set<std::size_t>>;
  std::map<EdgeClassKey, std::vector<std::size_t>> edgeClassToColumns;
  for (std::size_t column = 0; column < decodingMatrix.size(); ++column) {
    for (const ColumnEdgeContribution& edgeContribution : columnEdges[column]) {
      const auto edgeKey = EdgeKey(edgeContribution.firstDetectorNodeID, edgeContribution.secondDetectorNodeID);
      edgeClassToColumns
          [EdgeClassKey(edgeContribution.detectorFamily, edgeKey.first, edgeKey.second, edgeContribution.logicalRows)]
              .push_back(column);
    }
  }

  edgeSpecs.reserve(edgeClassToColumns.size());
  for (const auto& [edgeClassKey, columns] : edgeClassToColumns) {
    const auto& [detectorFamily, firstDetectorNodeID, secondDetectorNodeID, logicalRows] = edgeClassKey;
    edgeSpecs.push_back({detectorFamily, firstDetectorNodeID, secondDetectorNodeID, logicalRows, columns});
  }
  for (auto& rows : logicalObservableMatrix) {
    rows = ProjectLogicalRows(rows);
  }
  RebuildColumnEdgeIndex();
}

void MWPM::BuildLogicalRowProjection() {
  logicalRowProjection.clear();
  if (requestedObservables.empty()) {
    return;
  }
  for (const auto& observable : requestedObservables) {
    for (const auto& [qubit, axis] : observable.second) {
      if (axis != 'I' && axis != 'X' && axis != 'Y' && axis != 'Z') {
        throw std::invalid_argument("MWPM: requested observable must contain Pauli letters.");
      }
    }
  }

  using Rows = std::set<std::size_t>;
  const auto Xor = [](Rows& target, const Rows& source) {
    for (const auto row : source) {
      if (!target.erase(row)) {
        target.insert(row);
      }
    }
  };
  std::vector<Rows> effects(rowToObservable.size());
  std::map<std::size_t, std::pair<Rows, Rows>> basis;
  for (std::size_t row = 0; row < rowToObservable.size(); ++row) {
    const auto& [qubit, correction] = rowToObservable[row];
    for (std::size_t i = 0; i < requestedObservables.size(); ++i) {
      const auto& pauli = requestedObservables[i].second;
      const auto found = pauli.find(qubit);
      if (found != pauli.end() && found->second != 'I' && found->second != correction) {
        effects[row].insert(i);
      }
    }
    auto effect = effects[row];
    Rows representative{row};
    while (!effect.empty()) {
      const auto pivot = *effect.rbegin();
      const auto found = basis.find(pivot);
      if (found == basis.end()) {
        basis.emplace(pivot, std::pair{std::move(effect), std::move(representative)});
        break;
      }
      Xor(effect, found->second.first);
      Xor(representative, found->second.second);
    }
  }
  logicalRowProjection.resize(rowToObservable.size());
  for (std::size_t row = 0; row < effects.size(); ++row) {
    auto effect = effects[row];
    while (!effect.empty()) {
      const auto& [column, representative] = basis.at(*effect.rbegin());
      Xor(effect, column);
      Xor(logicalRowProjection[row], representative);
    }
  }
}

std::set<std::size_t> MWPM::ProjectLogicalRows(const std::set<std::size_t>& rows) const {
  if (requestedObservables.empty()) {
    return rows;
  }
  std::set<std::size_t> result;
  for (const auto row : rows) {
    for (const auto projected : logicalRowProjection.at(row)) {
      if (!result.erase(projected)) {
        result.insert(projected);
      }
    }
  }
  return result;
}

void MWPM::BuildUserGraph(bool rebuildLifts) {
  userGraph = CreateUserGraph(edgeWeights, effectiveColumnProbabilities, edgeProbabilities, &representativeGraphEdges);
  hasNegativeWeights = std::any_of(edgeWeights.begin(), edgeWeights.end(), [](double weight) { return weight < 0.0; });
  if (rebuildLifts) {
    BuildSingleFaultLifts();
    BuildEdgeCountGraph();
  }
}

void MWPM::BuildEdgeCountGraph() {
  edgeCountGraph.reset();
  correctableEdges = 0;
  if (!singleFaultLifts.empty()) {
    return;
  }
  const auto IsReal = [&](const MWPMEdgeSpec& spec) {
    return std::any_of(spec.columns.begin(), spec.columns.end(), [&](const auto column) {
      return !columnDescriptors[column].syntheticBoundary && effectiveColumnProbabilities[column] > 0;
    });
  };
  const std::size_t boundary = rowToDetector.size();
  std::size_t shortestLoop = std::numeric_limits<std::size_t>::max();
  for (std::size_t logicalRow = 0; logicalRow < rowToObservable.size(); ++logicalRow) {
    std::vector<std::vector<std::pair<std::size_t, bool>>> neighbors(boundary + 1);
    std::set<std::size_t> starts;
    for (const auto& spec : edgeSpecs) {
      if (!IsReal(spec)) {
        continue;
      }
      const std::size_t first = spec.firstDetectorNodeID;
      const std::size_t second = ((spec.secondDetectorNodeID == BOUNDARY_NODE) ? boundary : spec.secondDetectorNodeID);
      const bool flips = spec.logicalRows.contains(logicalRow);
      neighbors[first].emplace_back(second, flips);
      neighbors[second].emplace_back(first, flips);
      if (flips) {
        starts.insert(first);
      }
    }
    for (const auto start : starts) {
      std::vector<std::size_t> distance(2 * neighbors.size(), std::numeric_limits<std::size_t>::max());
      std::vector<std::size_t> queue{2 * start};
      distance[2 * start] = 0;
      for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::size_t state = queue[head];
        if (distance[state] + 1 >= shortestLoop) {
          break;
        }
        for (const auto& [node, flips] : neighbors[state / 2]) {
          const std::size_t next = 2 * node + ((state % 2) ^ (flips ? 1 : 0));
          if (distance[next] == std::numeric_limits<std::size_t>::max()) {
            distance[next] = distance[state] + 1;
            queue.push_back(next);
          }
        }
      }
      shortestLoop = std::min(shortestLoop, distance[(2 * start) + 1]);
    }
  }
  if (shortestLoop == std::numeric_limits<std::size_t>::max() || shortestLoop < 3) {
    return;
  }
  correctableEdges = (shortestLoop - 1) / 2;
  std::vector<double> weights(edgeSpecs.size(), static_cast<double>(2 * edgeSpecs.size()));
  for (std::size_t index = 0; index < edgeSpecs.size(); ++index) {
    if (IsReal(edgeSpecs[index])) {
      weights[index] = 1.0;
    }
  }
  edgeCountGraph = CreateUserGraph(weights, effectiveColumnProbabilities, edgeProbabilities, nullptr, false);
}

void MWPM::BuildSingleFaultLifts() {
  singleFaultLifts.clear();
  bool nonGraphlike = false;
  for (std::size_t column = 0; column < detectorRowsByColumn.size(); ++column) {
    if (columnDescriptors[column].syntheticBoundary || effectiveColumnProbabilities[column] <= 0) {
      continue;
    }
    const auto& rows = detectorRowsByColumn[column];
    std::map<DetectorFamily, std::size_t> counts;
    for (const auto row : rows) {
      if (++counts[rowToDetector.at(row).family] > 2) {
        nonGraphlike = true;
      }
    }
  }
  if (!nonGraphlike) {
    return;
  }
  for (std::size_t column = 0; column < detectorRowsByColumn.size(); ++column) {
    const auto& rows = detectorRowsByColumn[column];
    if (rows.empty() || columnDescriptors[column].syntheticBoundary || effectiveColumnProbabilities[column] <= 0) {
      continue;
    }
    const std::vector<std::uint64_t> key(rows.begin(), rows.end());
    auto [it, inserted] = singleFaultLifts.try_emplace(key, column);
    if (!inserted && it->second && logicalObservableMatrix.at(*it->second) != logicalObservableMatrix[column]) {
      it->second.reset();
    }
  }
}

std::optional<std::size_t> MWPM::SingleFaultLift(const std::vector<std::uint64_t>& rows) const {
  if (hasNegativeWeights || singleFaultLifts.empty()) {
    return std::nullopt;
  }
  const auto it = singleFaultLifts.find(rows);
  return (it == singleFaultLifts.end()) ? std::nullopt : it->second;
}

std::unique_ptr<pm::UserGraph> MWPM::CreateUserGraph(
    const std::vector<double>& weights,
    const std::vector<double>& columnProbabilities,
    const std::vector<double>& mergedEdgeProbabilities,
    std::vector<std::pair<std::uint64_t, std::uint64_t>>* representatives,
    bool populateCorrelations) const {
  if (weights.size() != edgeSpecs.size()) {
    throw std::invalid_argument("MWPM::CreateUserGraph: edge weight count mismatch.");
  }
  auto graph = std::make_unique<pm::UserGraph>(rowToDetector.size(), rowToObservable.size());

  ////////////////////////////////////////////////////////////
  /// @brief Detector family and endpoints grouping parallel edges regardless of logical parity.
  ////////////////////////////////////////////////////////////
  using EndpointClass = std::tuple<DetectorFamily, std::uint64_t, std::uint64_t>;
  std::map<EndpointClass, std::vector<std::size_t>> parallelClasses;
  for (std::size_t edgeIndex = 0; edgeIndex < edgeSpecs.size(); ++edgeIndex) {
    const MWPMEdgeSpec& edgeSpec = edgeSpecs[edgeIndex];
    parallelClasses[{edgeSpec.detectorFamily, edgeSpec.firstDetectorNodeID, edgeSpec.secondDetectorNodeID}].push_back(
        edgeIndex);
  }

  std::vector<std::pair<std::uint64_t, std::uint64_t>> representativeEdges(
      edgeSpecs.size(), {BOUNDARY_NODE, BOUNDARY_NODE});
  std::uint64_t nextAuxiliaryNode = rowToDetector.size();

  const auto AddEdge = [&graph](
                           const std::uint64_t first,
                           const std::uint64_t second,
                           const std::vector<std::size_t>& observables,
                           const double weight,
                           const double probability) {
    if (second == BOUNDARY_NODE) {
      graph->add_or_merge_boundary_edge(
          CheckedIntegerCast<int>(first, "MWPM::CreateUserGraph boundary node"),
          observables,
          weight,
          probability,
          pm::DISALLOW);
      return;
    }
    graph->add_or_merge_edge(
        CheckedIntegerCast<int>(first, "MWPM::CreateUserGraph first node"),
        CheckedIntegerCast<int>(second, "MWPM::CreateUserGraph second node"),
        observables,
        weight,
        probability,
        pm::DISALLOW);
  };

  for (const auto& [endpointClass, edgeIndices] : parallelClasses) {
    (void)endpointClass;
    const bool needsDistinctPaths = (edgeIndices.size() > 1);
    for (const std::size_t edgeIndex : edgeIndices) {
      const MWPMEdgeSpec& edgeSpec = edgeSpecs[edgeIndex];
      std::vector<std::size_t> observables(edgeSpec.logicalRows.begin(), edgeSpec.logicalRows.end());
      const double probability = 1.0 / (1.0 + std::exp(weights[edgeIndex]));

      if (!needsDistinctPaths) {
        AddEdge(
            edgeSpec.firstDetectorNodeID, edgeSpec.secondDetectorNodeID, observables, weights[edgeIndex], probability);
        representativeEdges[edgeIndex] = EdgeKey(edgeSpec.firstDetectorNodeID, edgeSpec.secondDetectorNodeID);
        continue;
      }

      const std::uint64_t auxiliaryNode = nextAuxiliaryNode++;
      AddEdge(edgeSpec.firstDetectorNodeID, auxiliaryNode, observables, weights[edgeIndex], probability);
      AddEdge(auxiliaryNode, edgeSpec.secondDetectorNodeID, {}, 0.0, -1.0);
      representativeEdges[edgeIndex] = EdgeKey(edgeSpec.firstDetectorNodeID, auxiliaryNode);
    }
  }

  if (populateCorrelations) {
    PopulateCorrelationMetadata(*graph, representativeEdges, columnProbabilities, mergedEdgeProbabilities);
  }
  if (representatives) {
    *representatives = std::move(representativeEdges);
  }
  return graph;
}

void MWPM::PopulateCorrelationMetadata(
    pm::UserGraph& graph,
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>& representativeEdges,
    const std::vector<double>& columnProbabilities,
    const std::vector<double>& mergedEdgeProbabilities) const {
  if (representativeEdges.size() != edgeSpecs.size() || columnProbabilities.size() != columnDescriptors.size() ||
      edgeIndicesByColumn.size() != columnDescriptors.size() || mergedEdgeProbabilities.size() != edgeSpecs.size()) {
    throw std::invalid_argument("MWPM::PopulateCorrelationMetadata: topology size mismatch.");
  }

  ////////////////////////////////////////////////////////////
  /// @struct LocationState
  /// @brief Joint edge activation for one categorical physical fault state.
  ////////////////////////////////////////////////////////////
  struct LocationState {
      ////////////////////////////////////////////////////////////
      /// @brief Probability of one mutually exclusive label/branch state at the location.
      ////////////////////////////////////////////////////////////
      double probability = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Graph-edge indices jointly triggered by this state.
      ////////////////////////////////////////////////////////////
      std::set<std::size_t> edges;
  };
  std::map<std::string, std::map<std::string, LocationState>> statesByLocation;
  for (std::size_t column = 0; column < columnDescriptors.size(); ++column) {
    const MWPMColumnDescriptor& descriptor = columnDescriptors[column];
    if (descriptor.syntheticBoundary) {
      continue;
    }
    const std::string locationKey = DecoderCircuitLocationKey(descriptor.circuitLocation);
    const std::string stateKey = descriptor.operationLabel + "|" + std::to_string(descriptor.branchId);
    LocationState& state = statesByLocation[locationKey][stateKey];
    const double probability = columnProbabilities[column];
    if (state.probability == 0.0) {
      state.probability = probability;
    } else if (std::abs(state.probability - probability) > MWPM_DUPLICATE_STATE_PROBABILITY_TOLERANCE) {
      throw std::runtime_error(
          "MWPM::PopulateCorrelationMetadata: duplicate outcome identity has conflicting probabilities.");
    }
    state.edges.insert(edgeIndicesByColumn[column].begin(), edgeIndicesByColumn[column].end());
  }

  ////////////////////////////////////////////////////////////
  /// @brief Matching-graph edge identified by its endpoint node IDs.
  ////////////////////////////////////////////////////////////
  using GraphEdge = std::pair<std::size_t, std::size_t>;
  std::map<GraphEdge, std::map<GraphEdge, double>> jointProbabilities;

  ////////////////////////////////////////////////////////////
  /// @brief Pair of edge-specification indices used to accumulate joint event probabilities.
  ////////////////////////////////////////////////////////////
  using EdgePair = std::pair<std::size_t, std::size_t>;
  std::vector<std::unordered_map<std::size_t, double>> localEdgeProbabilities(edgeSpecs.size());
  std::map<EdgePair, std::unordered_map<std::size_t, double>> localJointProbabilities;
  std::size_t locationIndex = 0;
  for (const auto& [locationKey, states] : statesByLocation) {
    (void)locationKey;
    for (const auto& [stateKey, state] : states) {
      (void)stateKey;
      for (const std::size_t edge : state.edges) {
        localEdgeProbabilities[edge][locationIndex] += state.probability;
      }
      for (auto first = state.edges.begin(); first != state.edges.end(); ++first) {
        auto second = first;
        ++second;
        for (; second != state.edges.end(); ++second) {
          localJointProbabilities[std::minmax(*first, *second)][locationIndex] += state.probability;
        }
      }
    }
    ++locationIndex;
  }

  for (std::size_t edgeIndex = 0; edgeIndex < edgeSpecs.size(); ++edgeIndex) {
    const auto representative = EdgeKey(representativeEdges[edgeIndex].first, representativeEdges[edgeIndex].second);
    jointProbabilities[representative][representative] = mergedEdgeProbabilities[edgeIndex];
  }

  for (const auto& [edgePair, localJointByLocation] : localJointProbabilities) {
    const auto [firstEdge, secondEdge] = edgePair;
    double firstBias = 1.0;
    double secondBias = 1.0;
    double xorBias = 1.0;
    for (const auto& [localIndex, firstLocal] : localEdgeProbabilities[firstEdge]) {
      firstBias *= 1.0 - (2.0 * std::clamp(firstLocal, 0.0, 1.0));
      const double secondLocal =
          (localEdgeProbabilities[secondEdge].contains(localIndex) ? localEdgeProbabilities[secondEdge].at(localIndex)
                                                                   : 0.0);
      const double bothLocal = (localJointByLocation.contains(localIndex) ? localJointByLocation.at(localIndex) : 0.0);
      const double localXor = firstLocal + secondLocal - (2.0 * bothLocal);
      xorBias *= 1.0 - (2.0 * std::clamp(localXor, 0.0, 1.0));
    }
    for (const auto& [localIndex, secondLocal] : localEdgeProbabilities[secondEdge]) {
      secondBias *= 1.0 - (2.0 * std::clamp(secondLocal, 0.0, 1.0));
      if (localEdgeProbabilities[firstEdge].contains(localIndex)) {
        continue;
      }
      const double bothLocal = (localJointByLocation.contains(localIndex) ? localJointByLocation.at(localIndex) : 0.0);
      const double localXor = secondLocal - (2.0 * bothLocal);
      xorBias *= 1.0 - (2.0 * std::clamp(localXor, 0.0, 1.0));
    }
    const double jointProbability = std::clamp(
        (1.0 - firstBias - secondBias + xorBias) / 4.0,
        0.0,
        std::min(mergedEdgeProbabilities[firstEdge], mergedEdgeProbabilities[secondEdge]));
    if (jointProbability <= 0.0) {
      continue;
    }
    const GraphEdge firstRepresentative =
        EdgeKey(representativeEdges[firstEdge].first, representativeEdges[firstEdge].second);
    const GraphEdge secondRepresentative =
        EdgeKey(representativeEdges[secondEdge].first, representativeEdges[secondEdge].second);
    jointProbabilities[firstRepresentative][secondRepresentative] = jointProbability;
    jointProbabilities[secondRepresentative][firstRepresentative] = jointProbability;
  }

  for (auto& edge : graph.edges) {
    const GraphEdge causal = std::minmax(edge.node1, edge.node2);
    const auto found = jointProbabilities.find(causal);
    if (found == jointProbabilities.end() || found->second.at(causal) == 0.0) {
      continue;
    }
    const double marginal = found->second.at(causal);
    for (const auto& [affected, joint] : found->second) {
      if (affected == causal) {
        continue;
      }
      double current = 0.0;
      if (!graph.get_edge_or_boundary_edge_weight(affected.first, affected.second, current)) {
        continue;
      }
      const double conditional = joint / marginal;
      const double implied =
          pm::to_weight_for_correlations((current >= 0.0) ? std::min(conditional, 0.5) : std::max(conditional, 0.5));
      if (current >= 0.0 || implied > current) {
        edge.implied_weights_for_other_edges.push_back({affected.first, affected.second, implied});
      }
    }
  }
}

void MWPM::RebuildColumnEdgeIndex() {
  edgeIndicesByColumn.assign(columnDescriptors.size(), {});
  for (std::size_t edgeIndex = 0; edgeIndex < edgeSpecs.size(); ++edgeIndex) {
    for (const std::size_t column : edgeSpecs[edgeIndex].columns) {
      if (column >= edgeIndicesByColumn.size()) {
        throw std::out_of_range("MWPM::RebuildColumnEdgeIndex: column index out of range.");
      }
      edgeIndicesByColumn[column].push_back(edgeIndex);
    }
  }
}

std::vector<double> MWPM::ComputeEdgeProbabilities(const std::vector<double>& columnProbabilities) const {
  if (columnProbabilities.size() != columnDescriptors.size()) {
    throw std::invalid_argument("MWPM::ComputeEdgeProbabilities: column probability count mismatch.");
  }
  std::vector<double> probabilities(edgeSpecs.size(), 0.0);
  std::vector<std::size_t> edgeIndices(edgeSpecs.size());
  std::iota(edgeIndices.begin(), edgeIndices.end(), std::size_t{0});
  std::vector<std::exception_ptr> edgeErrors(edgeSpecs.size());
  // par, not par_unseq: workers catch and store exceptions, which unsequenced execution does not permit.
  std::for_each(std::execution::par, edgeIndices.begin(), edgeIndices.end(), [&](const std::size_t edgeIndex) {
    try {
      probabilities[edgeIndex] =
          MergeEquivalentColumnProbabilities(edgeSpecs[edgeIndex].columns, columnProbabilities, columnDescriptors);
    } catch (...) {
      edgeErrors[edgeIndex] = std::current_exception();
    }
  });
  for (const auto& error : edgeErrors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
  return probabilities;
}

std::vector<double> MWPM::ComputeEdgeWeights(const std::vector<double>& mergedEdgeProbabilities) const {
  if (mergedEdgeProbabilities.size() != edgeSpecs.size()) {
    throw std::invalid_argument("MWPM::ComputeEdgeWeights: edge probability count mismatch.");
  }
  std::vector<double> weights(edgeSpecs.size(), 0.0);
  for (std::size_t edgeIndex = 0; edgeIndex < edgeSpecs.size(); ++edgeIndex) {
    if (!edgeSpecs[edgeIndex].columns.empty()) {
      weights[edgeIndex] = ProbabilityToWeight(mergedEdgeProbabilities[edgeIndex]);
    }
  }
  return weights;
}

void MWPM::ComputeWeights(const Noise& noise) {
  const MWPMFaultProbabilityContext probabilityContext = BuildFaultProbabilityContext(noise);
  if (!probabilityContext.topologyCoversActiveLocalization) {
    throw std::runtime_error(
        "MWPM::ComputeWeights: decoder topology does not cover the active localized fault events.");
  }

  effectiveColumnProbabilities.assign(columnDescriptors.size(), 0.0);

  auto ResolveColumn = [&](const std::size_t column) {
    effectiveColumnProbabilities[column] = ResolveColumnProbability(columnDescriptors[column], probabilityContext);
  };

  if (cacheEnabled) {
    std::vector<std::size_t> columnIndices(columnDescriptors.size());
    std::iota(columnIndices.begin(), columnIndices.end(), std::size_t{0});
    std::vector<std::exception_ptr> columnErrors(columnDescriptors.size());
    // par, not par_unseq: workers catch and store exceptions, which unsequenced execution does not permit.
    std::for_each(std::execution::par, columnIndices.begin(), columnIndices.end(), [&](const std::size_t column) {
      try {
        ResolveColumn(column);
      } catch (...) {
        columnErrors[column] = std::current_exception();
      }
    });
    for (const auto& error : columnErrors) {
      if (error) {
        std::rethrow_exception(error);
      }
    }
  } else {
    for (std::size_t column = 0; column < columnDescriptors.size(); ++column) {
      ResolveColumn(column);
    }
  }

  double totalProbability = 0.0;
  for (std::size_t column = 0; column < columnDescriptors.size(); ++column) {
    if (!columnDescriptors[column].syntheticBoundary) {
      totalProbability += effectiveColumnProbabilities[column];
    }
  }
  if (totalProbability > 0.0) {
    for (std::size_t column = 0; column < columnDescriptors.size(); ++column) {
      if (!columnDescriptors[column].syntheticBoundary) {
        effectiveColumnProbabilities[column] /= totalProbability;
      }
    }
  }

  edgeProbabilities = ComputeEdgeProbabilities(effectiveColumnProbabilities);
  edgeWeights = ComputeEdgeWeights(edgeProbabilities);
}

double MWPM::ResolveColumnProbability(
    const MWPMColumnDescriptor& descriptor,
    const MWPMFaultProbabilityContext& probabilityContext) const {
  if (descriptor.syntheticBoundary) {
    return descriptor.outcomeProbability;
  }
  const std::string eventKey = DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel);
  const auto probabilityIt = probabilityContext.operationProbabilities.find(eventKey);

  if (probabilityIt == probabilityContext.operationProbabilities.end()) {
    return 0.0;
  }

  return probabilityIt->second * descriptor.outcomeProbability;
}

MWPMFaultProbabilityContext MWPM::BuildFaultProbabilityContext(const Noise& noise) const {
  MWPMFaultProbabilityContext context;
  context.topologyCoversActiveLocalization = true;
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  if (localizedSchedule.size() != localizedMultipliers.size()) {
    throw std::runtime_error("MWPM::BuildFaultProbabilityContext: localized schedule/multiplier size mismatch.");
  }

  std::unordered_set<std::string> topologyEventKeys;
  topologyEventKeys.reserve(columnDescriptors.size());
  for (const MWPMColumnDescriptor& descriptor : columnDescriptors) {
    topologyEventKeys.insert(DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel));
  }

  const double noiseParameter =
      ((faultModelMode == DecoderFaultModelMode::ADAPTIVE) ? ActiveNoiseParameter(noise)
                                                           : std::get<0>(noise.localization().GetNoiseParameter()));
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    const auto& [circuitLocation, channelIndex] = localizedSchedule[siteIndex];
    const double configuredPhysicalMetricValue = localizedMultipliers[siteIndex];
    const double effectivePhysicalMetricValue =
        (noise.RelativePhysicalMetricValues() ? (configuredPhysicalMetricValue * noiseParameter)
                                              : configuredPhysicalMetricValue);
    const int channelQubitArity = DecoderFaultChannelArity(noise, circuitLocation);
    if (faultModelMode != DecoderFaultModelMode::ADAPTIVE) {
      context.operationProbabilities[DecoderFaultEventKey(circuitLocation, "UniformEffects")] +=
          DecoderUniformMixtureParameter(
              faultModelMode, channelQubitArity, effectivePhysicalMetricValue, noise.GetPhysicalMetric());
      continue;
    }
    const auto& channel = noise.GetChannel(channelIndex);
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectivePhysicalMetricValue, channelQubitArity, noise.GetPhysicalMetric());
    const auto& physicalDistribution = channel().GetSamplingDistribution(
        channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());

    for (const auto& [operationLabel, probability] : physicalDistribution) {
      if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
        throw std::invalid_argument(
            "MWPM::BuildFaultProbabilityContext: active fault probability must be finite and in [0, 1].");
      }
      if (operationLabel == "I" || probability == 0.0) {
        continue;
      }
      context.operationProbabilities[DecoderFaultEventKey(circuitLocation, operationLabel)] += probability;
    }
  }

  for (const auto& [faultEventKey, probability] : context.operationProbabilities) {
    (void)probability;
    if (!topologyEventKeys.contains(faultEventKey)) {
      context.topologyCoversActiveLocalization = false;
      break;
    }
  }

  return context;
}

bool MWPM::TopologyCoversLocalization(const Noise& noise) const {
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  if (localizedSchedule.size() != localizedMultipliers.size()) {
    return false;
  }

  std::unordered_set<std::string> topologyEventKeys;
  topologyEventKeys.reserve(columnDescriptors.size());
  for (const MWPMColumnDescriptor& descriptor : columnDescriptors) {
    topologyEventKeys.insert(DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel));
  }

  const double noiseParameter = ActiveNoiseParameter(noise);
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    const auto& [circuitLocation, channelIndex] = localizedSchedule[siteIndex];
    if (faultModelMode != DecoderFaultModelMode::ADAPTIVE) {
      if (!topologyEventKeys.contains(DecoderFaultEventKey(circuitLocation, "UniformEffects"))) {
        return false;
      }
      continue;
    }
    for (const std::string& operationLabel : FaultOutcomeOperationLabels(
             noise, circuitLocation, channelIndex, localizedMultipliers[siteIndex], noiseParameter)) {
      if (!topologyEventKeys.contains(DecoderFaultEventKey(circuitLocation, operationLabel))) {
        return false;
      }
    }
  }
  return true;
}

bool MWPM::TopologyCoversDetectors(const std::vector<Detector>& registeredDetectors) const {
  return std::all_of(registeredDetectors.begin(), registeredDetectors.end(), [this](const Detector& detector) {
    return detector.empty() || detectorToRow.contains(CanonicalDetectorKey(detector));
  });
}

bool MWPM::TopologyMatchesFaultEvents(const std::vector<FaultEvent>& faultEvents) const {
  std::size_t column = 0;
  for (const auto& event : faultEvents) {
    for (const auto& outcome : event.outcomes) {
      if (column >= columnDescriptors.size()) {
        return false;
      }
      const auto& descriptor = columnDescriptors[column];
      if (DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel) !=
              DecoderFaultEventKey(event.circuitLocation, event.faultOperationType) ||
          descriptor.branchId != outcome.branchId || descriptor.outcomeProbability != outcome.probability ||
          descriptor.syntheticBoundary != event.synthetic) {
        return false;
      }
      std::set<std::uint64_t> detectors;
      std::set<std::size_t> observables;
      for (const auto& detector : outcome.detectors) {
        const auto row = detectorToRow.find(CanonicalDetectorKey(detector));
        if (row == detectorToRow.end()) {
          return false;
        }
        ToggleSparseMatrixEntry(detectors, row->second);
      }
      for (const auto& [qubit, letters] : outcome.observables) {
        for (const char letter : letters) {
          const auto row = observableToRow.find(ObservableKey(qubit, letter));
          if (row == observableToRow.end()) {
            return false;
          }
          const auto [it, inserted] = observables.insert(row->second);
          if (!inserted) {
            observables.erase(it);
          }
        }
      }
      if (detectors != detectorRowsByColumn[column] ||
          ProjectLogicalRows(observables) != logicalObservableMatrix[column]) {
        return false;
      }
      ++column;
    }
  }
  return column == columnDescriptors.size();
}

std::uint64_t MWPM::LoadTopology(const std::filesystem::path& topologyPath, const std::string& expectedContextKey) {
  ClearTopology();
  std::ifstream file(topologyPath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("MWPM::LoadTopology: failed to open " + topologyPath.string());
  }
  // Hashing and parsing one open stream keeps both on the same file when another process replaces the path.
  const std::uint64_t checksum = HashFnv1a64(file);
  file.clear();
  const auto cacheByteCount = CheckedIntegerCast<std::uint64_t>(
      static_cast<std::streamoff>(file.tellg()), "MWPM::LoadTopology topology byte count");
  file.seekg(0);

  const std::string storedContextKey = ReadBinaryString(file, topologyPath);
  if (storedContextKey != expectedContextKey) {
    throw std::runtime_error("MWPM::LoadTopology: topology context mismatch.");
  }
  topologyContextKey = storedContextKey;

  const auto detectorCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
  rowToDetector.reserve(detectorCount);
  for (std::uint64_t detectorIndex = 0; detectorIndex < detectorCount; ++detectorIndex) {
    rowToDetector.push_back(ReadBinaryDetector(file, topologyPath));
  }
  for (std::size_t row = 0; row < rowToDetector.size(); ++row) {
    detectorToRow[CanonicalDetectorKey(rowToDetector[row])] = row;
  }

  const auto observableCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
  rowToObservable.reserve(observableCount);
  for (std::uint64_t observableIndex = 0; observableIndex < observableCount; ++observableIndex) {
    QubitCoordinates logicalQubit = ReadBinaryQubitCoordinates(file, topologyPath);
    const char observable = ReadBinaryPod<char>(file, topologyPath);
    rowToObservable.emplace_back(std::move(logicalQubit), observable);
  }
  for (std::size_t row = 0; row < rowToObservable.size(); ++row) {
    const auto& [logicalQubit, observable] = rowToObservable[row];
    observableToRow[ObservableKey(logicalQubit, observable)] = row;
  }
  BuildLogicalRowProjection();

  const auto columnCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
  const auto ValidateCount = [cacheByteCount](
                                 const std::uint64_t count, const std::uint64_t maximum, const std::string& field) {
    if (count > maximum || count > cacheByteCount / sizeof(std::uint64_t)) {
      throw std::runtime_error("MWPM::LoadTopology: invalid " + field + ".");
    }
  };
  ValidateCount(columnCount, cacheByteCount, "column count");
  columnDescriptors.reserve(columnCount);
  logicalObservableMatrix.reserve(columnCount);
  detectorRowsByColumn.reserve(columnCount);
  for (std::uint64_t columnIndex = 0; columnIndex < columnCount; ++columnIndex) {
    MWPMColumnDescriptor descriptor;
    descriptor.circuitLocation = ReadBinaryCircuitLocation(file, topologyPath);
    descriptor.operationLabel = ReadBinaryString(file, topologyPath);
    descriptor.branchId = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    descriptor.outcomeProbability = ReadBinaryPod<double>(file, topologyPath);
    if (!std::isfinite(descriptor.outcomeProbability) || descriptor.outcomeProbability < 0.0 ||
        descriptor.outcomeProbability > 1.0) {
      throw std::runtime_error("MWPM::LoadTopology: invalid outcome probability.");
    }
    const std::uint8_t syntheticBoundary = ReadBinaryPod<std::uint8_t>(file, topologyPath);
    if (syntheticBoundary > 1U) {
      throw std::runtime_error("MWPM::LoadTopology: invalid synthetic-boundary flag.");
    }
    descriptor.syntheticBoundary = (syntheticBoundary != 0);
    columnDescriptors.push_back(std::move(descriptor));

    std::set<std::size_t> logicalRows;
    const auto logicalRowCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    ValidateCount(logicalRowCount, rowToObservable.size(), "column logical-row count");
    for (std::uint64_t logicalRowIndex = 0; logicalRowIndex < logicalRowCount; ++logicalRowIndex) {
      const std::uint64_t logicalRow = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      if (logicalRow >= rowToObservable.size()) {
        throw std::runtime_error("MWPM::LoadTopology: logical row is out of range.");
      }
      logicalRows.insert(CheckedIntegerCast<std::size_t>(logicalRow, "MWPM::LoadTopology logical row"));
    }
    logicalObservableMatrix.push_back(std::move(logicalRows));

    std::set<std::uint64_t> detectorRows;
    const auto detectorRowCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    ValidateCount(detectorRowCount, rowToDetector.size(), "column detector-row count");
    for (std::uint64_t detectorRowIndex = 0; detectorRowIndex < detectorRowCount; ++detectorRowIndex) {
      const std::uint64_t detectorRow = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      if (detectorRow >= rowToDetector.size()) {
        throw std::runtime_error("MWPM::LoadTopology: detector row is out of range.");
      }
      detectorRows.insert(detectorRow);
    }
    detectorRowsByColumn.push_back(std::move(detectorRows));
  }

  const auto edgeCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
  ValidateCount(edgeCount, cacheByteCount, "edge count");
  edgeSpecs.reserve(edgeCount);
  for (std::uint64_t edgeIndex = 0; edgeIndex < edgeCount; ++edgeIndex) {
    MWPMEdgeSpec edgeSpec;
    edgeSpec.detectorFamily = ParseDetectorFamily(ReadBinaryString(file, topologyPath));
    edgeSpec.firstDetectorNodeID = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    edgeSpec.secondDetectorNodeID = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    if (edgeSpec.firstDetectorNodeID >= rowToDetector.size() ||
        (edgeSpec.secondDetectorNodeID != BOUNDARY_NODE && edgeSpec.secondDetectorNodeID >= rowToDetector.size())) {
      throw std::runtime_error("MWPM::LoadTopology: edge endpoint is out of range.");
    }
    const auto logicalRowCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    ValidateCount(logicalRowCount, rowToObservable.size(), "edge logical-row count");
    for (std::uint64_t logicalRowIndex = 0; logicalRowIndex < logicalRowCount; ++logicalRowIndex) {
      const std::uint64_t logicalRow = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      if (logicalRow >= rowToObservable.size()) {
        throw std::runtime_error("MWPM::LoadTopology: edge logical row is out of range.");
      }
      edgeSpec.logicalRows.insert(CheckedIntegerCast<std::size_t>(logicalRow, "MWPM::LoadTopology edge logical row"));
    }
    const auto columnRefCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    ValidateCount(columnRefCount, columnDescriptors.size(), "edge column-reference count");
    edgeSpec.columns.reserve(columnRefCount);
    for (std::uint64_t columnRefIndex = 0; columnRefIndex < columnRefCount; ++columnRefIndex) {
      const std::uint64_t column = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      if (column >= columnDescriptors.size()) {
        throw std::runtime_error("MWPM::LoadTopology: edge column is out of range.");
      }
      edgeSpec.columns.push_back(CheckedIntegerCast<std::size_t>(column, "MWPM::LoadTopology edge column"));
    }
    edgeSpecs.push_back(std::move(edgeSpec));
  }

  if (!file) {
    throw std::runtime_error("MWPM::LoadTopology: corrupt topology cache.");
  }
  if (file.peek() != std::ifstream::traits_type::eof()) {
    throw std::runtime_error("MWPM::LoadTopology: unexpected trailing cache data.");
  }
  RebuildColumnEdgeIndex();
  return checksum;
}

std::uint64_t MWPM::SaveTopology(const std::filesystem::path& topologyPath) const {
  std::ostringstream file(std::ios::binary);
  WriteBinaryString(file, topologyContextKey);

  WriteBinaryPod(file, static_cast<std::uint64_t>(rowToDetector.size()));
  for (const Detector& detector : rowToDetector) {
    WriteBinaryDetector(file, detector);
  }

  WriteBinaryPod(file, static_cast<std::uint64_t>(rowToObservable.size()));
  for (const auto& [logicalQubit, observable] : rowToObservable) {
    WriteBinaryQubitCoordinates(file, logicalQubit);
    WriteBinaryPod(file, observable);
  }

  WriteBinaryPod(file, static_cast<std::uint64_t>(columnDescriptors.size()));
  for (std::size_t column = 0; column < columnDescriptors.size(); ++column) {
    const MWPMColumnDescriptor& descriptor = columnDescriptors[column];
    WriteBinaryCircuitLocation(file, descriptor.circuitLocation);
    WriteBinaryString(file, descriptor.operationLabel);
    WriteBinaryPod(file, descriptor.branchId);
    WriteBinaryPod(file, descriptor.outcomeProbability);
    WriteBinaryPod(file, static_cast<std::uint8_t>(descriptor.syntheticBoundary ? 1 : 0));

    const auto& logicalRows = logicalObservableMatrix[column];
    WriteBinaryPod(file, static_cast<std::uint64_t>(logicalRows.size()));
    for (const auto row : logicalRows) {
      WriteBinaryPod(file, static_cast<std::uint64_t>(row));
    }

    const auto& detectorRows = detectorRowsByColumn.at(column);
    WriteBinaryPod(file, static_cast<std::uint64_t>(detectorRows.size()));
    for (const std::uint64_t row : detectorRows) {
      WriteBinaryPod(file, row);
    }
  }

  WriteBinaryPod(file, static_cast<std::uint64_t>(edgeSpecs.size()));
  for (const MWPMEdgeSpec& edgeSpec : edgeSpecs) {
    WriteBinaryString(file, DetectorFamilyToString(edgeSpec.detectorFamily));
    WriteBinaryPod(file, edgeSpec.firstDetectorNodeID);
    WriteBinaryPod(file, edgeSpec.secondDetectorNodeID);
    WriteBinaryPod(file, static_cast<std::uint64_t>(edgeSpec.logicalRows.size()));
    for (const auto row : edgeSpec.logicalRows) {
      WriteBinaryPod(file, static_cast<std::uint64_t>(row));
    }
    WriteBinaryPod(file, static_cast<std::uint64_t>(edgeSpec.columns.size()));
    for (const std::size_t column : edgeSpec.columns) {
      WriteBinaryPod(file, static_cast<std::uint64_t>(column));
    }
  }

  EnsureGoodBinaryWrite(file, topologyPath);
  const std::string bytes = file.str();
  WriteFileAtomically(topologyPath, [&](std::ostream& output) { output << bytes; });
  return HashFnv1a64(bytes);
}

std::vector<std::uint64_t> MWPM::DefectsToRows(const std::vector<Detector>& defects) const {
  std::set<std::uint64_t> activeRows;
  for (const auto& defect : defects) {
    const auto key = CanonicalDetectorKey(defect);
    const auto rowIt = detectorToRow.find(key);
    if (rowIt == detectorToRow.end()) {
      throw std::invalid_argument("MWPM::DefectsToRows: defect detector is not present in the decoder: " + key);
    }
    if (!activeRows.insert(rowIt->second).second) {
      activeRows.erase(rowIt->second);
    }
  }
  return {activeRows.begin(), activeRows.end()};
}

QubitPauliCorrections MWPM::ObservableRowsToLogicalFlips(const std::vector<std::uint8_t>& observableParity) const {
  if (observableParity.size() != rowToObservable.size()) {
    throw std::invalid_argument("MWPM::ObservableRowsToLogicalFlips: observable parity row count mismatch.");
  }
  QubitPauliCorrections logicalFlips;
  for (std::size_t row = 0; row < observableParity.size(); ++row) {
    if (!observableParity[row]) {
      continue;
    }
    const auto& [logicalQubit, observable] = rowToObservable[row];
    logicalFlips[logicalQubit].push_back(observable);
  }
  for (auto& [logicalQubit, observables] : logicalFlips) {
    (void)logicalQubit;
    std::sort(observables.begin(), observables.end());
  }
  return logicalFlips;
}

std::size_t MWPM::DetectorRow(const Detector& detector) const {
  return detectorToRow.at(CanonicalDetectorKey(detector));
}

std::size_t MWPM::ObservableRow(const QubitCoordinates& logicalQubit, char observable) const {
  return observableToRow.at(ObservableKey(logicalQubit, observable));
}

void MWPM::RegisterDetector(const Detector& detector) {
  const auto key = CanonicalDetectorKey(detector);
  if (detectorToRow.contains(key)) {
    return;
  }
  detectorToRow[key] = rowToDetector.size();
  rowToDetector.push_back(detector);
}

void MWPM::RegisterObservable(const QubitCoordinates& logicalQubit, char observable) {
  const auto key = ObservableKey(logicalQubit, observable);
  if (observableToRow.contains(key)) {
    return;
  }
  observableToRow[key] = rowToObservable.size();
  rowToObservable.emplace_back(logicalQubit, observable);
}

std::pair<std::uint64_t, std::uint64_t> MWPM::EdgeKey(
    std::uint64_t firstDetectorNodeID,
    std::uint64_t secondDetectorNodeID) {
  if (secondDetectorNodeID == BOUNDARY_NODE) {
    return {firstDetectorNodeID, BOUNDARY_NODE};
  }
  return {std::min(firstDetectorNodeID, secondDetectorNodeID), std::max(firstDetectorNodeID, secondDetectorNodeID)};
}

double MWPM::ProbabilityToWeight(double probability) {
  if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
    throw std::invalid_argument("MWPM::ProbabilityToWeight: probability must be finite and in [0, 1].");
  }
  const double clampedProbability =
      std::clamp(probability, std::numeric_limits<double>::epsilon(), 1.0 - std::numeric_limits<double>::epsilon());
  return std::log((1.0 - clampedProbability) / clampedProbability);
}

double MWPM::MergeEquivalentColumnProbabilities(
    const std::vector<std::size_t>& columns,
    const std::vector<double>& columnProbabilities,
    const std::vector<MWPMColumnDescriptor>& descriptors) {
  std::map<std::string, std::map<std::string, double>> stateProbabilitiesByLocation;
  for (const std::size_t column : columns) {
    if (column >= columnProbabilities.size() || column >= descriptors.size()) {
      throw std::out_of_range("MWPM::MergeEquivalentColumnProbabilities: column index out of range.");
    }
    const double probability = columnProbabilities[column];
    if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
      throw std::invalid_argument(
          "MWPM::MergeEquivalentColumnProbabilities: probability must be finite and in [0, 1].");
    }
    const MWPMColumnDescriptor& descriptor = descriptors[column];
    const std::string locationKey = DecoderCircuitLocationKey(descriptor.circuitLocation);
    const std::string stateKey = descriptor.operationLabel + "|" + std::to_string(descriptor.branchId);
    auto [stateIt, inserted] = stateProbabilitiesByLocation[locationKey].emplace(stateKey, probability);
    if (!inserted && std::abs(stateIt->second - probability) > MWPM_DUPLICATE_STATE_PROBABILITY_TOLERANCE) {
      throw std::runtime_error(
          "MWPM::MergeEquivalentColumnProbabilities: duplicate outcome identity has conflicting probabilities.");
    }
  }

  double parityBias = 1.0;
  for (const auto& [locationKey, stateProbabilities] : stateProbabilitiesByLocation) {
    (void)locationKey;
    double localProbability = 0.0;
    for (const auto& [stateKey, stateProbability] : stateProbabilities) {
      (void)stateKey;
      localProbability += stateProbability;
    }
    parityBias *= 1.0 - (2.0 * std::clamp(localProbability, 0.0, 1.0));
  }
  return std::clamp((1.0 - parityBias) / 2.0, 0.0, 1.0);
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> MWPM::PairMultiDetectorOutcome(
    std::vector<std::uint64_t> detectorRows) const {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> pairs;
  while (detectorRows.size() > 1) {
    std::size_t bestI = 0;
    std::size_t bestJ = 1;
    std::uint64_t bestDistance = DetectorDistance(detectorRows[0], detectorRows[1]);
    for (std::size_t i = 0; i < detectorRows.size(); ++i) {
      for (std::size_t j = i + 1; j < detectorRows.size(); ++j) {
        const std::uint64_t distance = DetectorDistance(detectorRows[i], detectorRows[j]);
        if (distance < bestDistance) {
          bestDistance = distance;
          bestI = i;
          bestJ = j;
        }
      }
    }
    pairs.emplace_back(detectorRows[bestI], detectorRows[bestJ]);
    if (bestI > bestJ) {
      std::swap(bestI, bestJ);
    }
    detectorRows.erase(detectorRows.begin() + static_cast<std::ptrdiff_t>(bestJ));
    detectorRows.erase(detectorRows.begin() + static_cast<std::ptrdiff_t>(bestI));
  }
  if (!detectorRows.empty()) {
    pairs.emplace_back(detectorRows.front(), BOUNDARY_NODE);
  }
  return pairs;
}

std::uint64_t MWPM::DetectorDistance(std::uint64_t lhsRow, std::uint64_t rhsRow) const {
  const auto lhs = FirstDetectorComponent(rowToDetector.at(lhsRow));
  const auto rhs = FirstDetectorComponent(rowToDetector.at(rhsRow));
  const auto& lhsQubit = lhs.first;
  const auto& rhsQubit = rhs.first;
  const std::size_t maxSize = std::max(lhsQubit.size(), rhsQubit.size());

  std::uint64_t distance = 0;
  for (std::size_t i = 0; i < maxSize; ++i) {
    const std::uint64_t lhsCoord = ((i < lhsQubit.size()) ? lhsQubit[i] : 0);
    const std::uint64_t rhsCoord = ((i < rhsQubit.size()) ? rhsQubit[i] : 0);
    distance += ((lhsCoord > rhsCoord) ? (lhsCoord - rhsCoord) : (rhsCoord - lhsCoord));
  }
  distance += ((lhs.second > rhs.second) ? (lhs.second - rhs.second) : (rhs.second - lhs.second));
  return distance;
}

std::pair<QubitCoordinates, std::uint64_t> MWPM::FirstDetectorComponent(const Detector& detector) {
  if (detector.empty()) {
    throw std::invalid_argument("MWPM::FirstDetectorComponent: detector cannot be empty.");
  }
  auto bestIt = detector.begin();
  for (auto it = detector.begin(); it != detector.end(); ++it) {
    if (it->first < bestIt->first) {
      bestIt = it;
    }
  }
  if (bestIt->second.empty()) {
    throw std::invalid_argument("MWPM::FirstDetectorComponent: detector measurement cycles cannot be empty.");
  }
  return {bestIt->first, *std::min_element(bestIt->second.begin(), bestIt->second.end())};
}

void MWPM::ToggleSparseMatrixEntry(std::set<std::uint64_t>& columnRows, std::uint64_t row) {
  const auto [it, inserted] = columnRows.insert(row);
  if (!inserted) {
    columnRows.erase(it);
  }
}

std::string MWPM::CanonicalDetectorKey(const Detector& detector) {
  std::vector<std::pair<QubitCoordinates, std::vector<std::uint64_t>>> entries(detector.begin(), detector.end());
  for (auto& [qubit, cycles] : entries) {
    (void)qubit;
    std::sort(cycles.begin(), cycles.end());
  }
  std::sort(entries.begin(), entries.end());

  std::ostringstream key;
  key << DetectorFamilyToString(detector.family) << '|';
  for (const auto& [qubit, cycles] : entries) {
    for (const auto coord : qubit) {
      key << coord << ',';
    }
    key << ':';
    for (const auto cycle : cycles) {
      key << cycle << ',';
    }
    key << ';';
  }
  return key.str();
}

std::string MWPM::ObservableKey(const QubitCoordinates& logicalQubit, char observable) {
  std::ostringstream key;
  for (const auto coord : logicalQubit) {
    key << coord << ',';
  }
  key << ':' << observable;
  return key.str();
}

std::filesystem::path MWPM::BuildCacheRoot(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier) const {
  const auto contexts = ResolveFaultOutcomeCacheContexts(encoding, circuitIdentifier);
  if (!contexts.empty()) {
    const auto& [initialization, observable, configuredCircuitIdentifier] = contexts.front();
    return BuildMWPMTopologyCacheRoot(
        encoding, noise, configuredCircuitIdentifier, initialization, observable, faultModelMode);
  }
  return BuildMWPMTopologyCacheRoot(
      encoding, noise, circuitIdentifier, PauliEigenstate{}, PauliOperator{false, {}}, faultModelMode);
}

std::string MWPM::BuildTopologyContextKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier) const {
  const auto contexts = ResolveFaultOutcomeCacheContexts(encoding, circuitIdentifier);
  if (!contexts.empty()) {
    const auto& [initialization, observable, configuredCircuitIdentifier] = contexts.front();
    return BuildMWPMTopologyCacheContextKey(
        encoding, noise, configuredCircuitIdentifier, initialization, observable, faultModelMode);
  }
  return BuildMWPMTopologyCacheContextKey(
      encoding, noise, circuitIdentifier, PauliEigenstate{}, PauliOperator{false, {}}, faultModelMode);
}

double MWPM::ActiveNoiseParameter(const Noise& noise) {
  auto [noiseParameter, faultCount] = noise.localization().GetNoiseParameter();
  (void)faultCount;
  if (noiseParameter <= 0.0) {
    noiseParameter = std::get<1>(noise.GetChannelInfidelityRange());
  }
  return noiseParameter;
}
