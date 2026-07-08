////////////////////////////////////////////////////////////
/// @file MWPM.cpp
/// @brief Implements the Minimum Weight Perfect Matching decoder.
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/MWPM.hpp>

#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Operations.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <pymatching/sparse_blossom/driver/mwpm_decoding.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <execution>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

MWPM::MWPM(
    const Encoding& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier)
    : MWPM(encoding(), noise, circuitIdentifier) {}

MWPM::MWPM(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier) {
  cacheRoot = BuildCacheRoot(encoding, noise, circuitIdentifier);
  topologyContextKey = BuildTopologyContextKey(encoding, noise, circuitIdentifier);
  cacheEnabled = true;

  if (ShouldInvalidateCache() ||
      ShouldInvalidateDataCache("Decoding", "MWPM")) {
    ClearCachePath(cacheRoot);
  }

  const std::filesystem::path topologyPath = cacheRoot / "Topology.bin";
  bool loadedTopology = false;
  if (std::filesystem::exists(topologyPath)) {
    try {
      LoadTopology(topologyPath, topologyContextKey);
      loadedTopology = TopologyCoversLocalization(noise);
    } catch (const std::exception&) {
      ClearTopology();
      loadedTopology = false;
    }
  }

  if (!loadedTopology) {
    ClearTopology();
    const auto& faultEvents = encoding.GetFaultOutcomes(noise, circuitIdentifier);
    BuildTopologyFromFaultEvents(faultEvents, noise);
    SaveTopology(topologyPath);
  }

  LoadOrComputeWeights(noise);
  BuildUserGraph();
}

MWPM::MWPM(
    const std::vector<FaultEvent>& faultEvents,
    const Noise& noise) {
  cacheRoot.clear();
  topologyContextKey.clear();
  cacheEnabled = false;
  BuildTopologyFromFaultEvents(faultEvents, noise);
  ComputeWeights(noise);
  BuildUserGraph();
}

MWPM::MWPM(
    const MWPM& other)
    : detectorToRow(other.detectorToRow),
      rowToDetector(other.rowToDetector),
      observableToRow(other.observableToRow),
      rowToObservable(other.rowToObservable),
      logicalObservableMatrix(other.logicalObservableMatrix),
      columnDescriptors(other.columnDescriptors),
      edgeSpecs(other.edgeSpecs),
      exactSyndromeColumns(other.exactSyndromeColumns),
      exactSyndromeLogicalRows(other.exactSyndromeLogicalRows),
      effectiveColumnProbabilities(other.effectiveColumnProbabilities),
      edgeWeights(other.edgeWeights),
      cacheRoot(other.cacheRoot),
      topologyContextKey(other.topologyContextKey),
      cacheEnabled(other.cacheEnabled) {
  BuildUserGraph();
}

std::unordered_map<QubitCoordinates, std::vector<char>> MWPM::Decode(
    const std::vector<Detector>& defects) {
  std::vector<std::uint64_t> detectionEvents = DefectsToRows(defects);
  const std::string syndromeKey = CanonicalDetectorRowSetKey(detectionEvents);
  const auto exactCorrectionIt = exactSyndromeLogicalRows.find(syndromeKey);
  if (exactCorrectionIt != exactSyndromeLogicalRows.end()) {
    return LogicalRowsToLogicalFlips(exactCorrectionIt->second);
  }
  const auto exactColumnsIt = exactSyndromeColumns.find(syndromeKey);
  if (exactColumnsIt != exactSyndromeColumns.end()) {
    bool hasLogicalRows = false;
    bool ambiguousLogicalRows = false;
    std::set<std::size_t> logicalRows;
    for (const std::size_t column : exactColumnsIt->second) {
      if (column >= logicalObservableMatrix.size()) {
        throw std::out_of_range("MWPM::Decode: exact syndrome column index out of range.");
      }
      if (!hasLogicalRows) {
        logicalRows = logicalObservableMatrix[column];
        hasLogicalRows = true;
      } else if (logicalRows != logicalObservableMatrix[column]) {
        ambiguousLogicalRows = true;
        break;
      }
    }
    if (hasLogicalRows && !ambiguousLogicalRows) {
      return LogicalRowsToLogicalFlips(logicalRows);
    }
  }

  std::vector<std::uint8_t> observableParity(rowToObservable.size(), 0);
  pm::Mwpm& mwpm = userGraph.get_mwpm();
  pm::total_weight_int weight = 0;
  pm::decode_detection_events(mwpm, detectionEvents, observableParity.data(), weight, false);
  return ObservableRowsToLogicalFlips(observableParity);
}

std::unique_ptr<DecoderBase> MWPM::Clone() const {
  return std::make_unique<MWPM>(*this);
}

void MWPM::RefreshDecoderWeights(
    const Noise& noise) {
  LoadOrComputeWeights(noise);
  BuildUserGraph();
}

void MWPM::ClearTopology() {
  userGraph = pm::UserGraph();
  detectorToRow.clear();
  rowToDetector.clear();
  observableToRow.clear();
  rowToObservable.clear();
  logicalObservableMatrix.clear();
  columnDescriptors.clear();
  edgeSpecs.clear();
  exactSyndromeColumns.clear();
  exactSyndromeLogicalRows.clear();
  effectiveColumnProbabilities.clear();
  edgeWeights.clear();
}

void MWPM::BuildTopologyFromFaultEvents(
    const std::vector<FaultEvent>& faultEvents,
    const Noise& noise) {
  (void)noise;
  ClearTopology();
  std::vector<const FaultOutcome*> columnSources;

  for (const FaultEvent& faultEvent : faultEvents) {
    if (faultEvent.faultOperationType.empty()) {
      throw std::invalid_argument("MWPM::BuildTopologyFromFaultEvents: fault operation type cannot be empty.");
    }
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      if (!std::isfinite(outcome.probability) || outcome.probability < 0.0 || outcome.probability > 1.0) {
        throw std::invalid_argument("MWPM::BuildTopologyFromFaultEvents: fault outcome probability must be finite and in [0, 1].");
      }
      MWPMColumnDescriptor descriptor;
      descriptor.circuitLocation = faultEvent.circuitLocation;
      descriptor.operationLabel = faultEvent.faultOperationType;
      descriptor.outcomeProbability = outcome.probability;
      descriptor.syntheticBoundary = DecoderIsSyntheticBoundaryOutcome(outcome);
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

  std::vector<std::set<std::uint64_t>> decodingMatrix(columnSources.size());
  logicalObservableMatrix.resize(columnSources.size());
  tbb::parallel_for(
      tbb::blocked_range<std::size_t>(0, columnSources.size()),
      [&](const tbb::blocked_range<std::size_t>& range) {
        for (std::size_t column = range.begin(); column != range.end(); ++column) {
          const FaultOutcome& outcome = *columnSources[column];
          for (const Detector& detector : outcome.detectors) {
            ToggleSparseMatrixEntry(decodingMatrix[column], DetectorRow(detector));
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
        }
      });

  exactSyndromeColumns.clear();
  exactSyndromeLogicalRows.clear();
  for (std::size_t column = 0; column < decodingMatrix.size(); ++column) {
    if (decodingMatrix[column].empty()) {
      continue;
    }
    std::vector<std::uint64_t> detectorRows(
        decodingMatrix[column].begin(),
        decodingMatrix[column].end());
    const std::string syndromeKey = CanonicalDetectorRowSetKey(detectorRows);
    exactSyndromeColumns[syndromeKey].push_back(column);
  }

  edgeSpecs.clear();
  struct ColumnEdgeContribution {
    std::uint64_t firstDetectorNodeID = 0;
    std::uint64_t secondDetectorNodeID = 0;
    std::set<std::size_t> logicalRows;
  };

  std::vector<std::vector<ColumnEdgeContribution>> columnEdges(decodingMatrix.size());
  tbb::parallel_for(
      tbb::blocked_range<std::size_t>(0, decodingMatrix.size()),
      [&](const tbb::blocked_range<std::size_t>& range) {
        for (std::size_t column = range.begin(); column != range.end(); ++column) {
          std::vector<std::uint64_t> detectorRows(decodingMatrix[column].begin(), decodingMatrix[column].end());
          if (detectorRows.empty()) {
            continue;
          }
          if (detectorRows.size() == 1) {
            columnEdges[column].push_back({
                detectorRows.front(),
                BoundaryNode(),
                logicalObservableMatrix[column]});
          } else if (detectorRows.size() == 2) {
            columnEdges[column].push_back({
                detectorRows[0],
                detectorRows[1],
                logicalObservableMatrix[column]});
          } else {
            const auto pairedEdges = PairMultiDetectorOutcome(std::move(detectorRows));
            columnEdges[column].reserve(pairedEdges.size());
            for (std::size_t pairIndex = 0; pairIndex < pairedEdges.size(); ++pairIndex) {
              const bool carriesLogicalRows =
                  pairIndex == 0 || pairedEdges[pairIndex].second == BoundaryNode();
              columnEdges[column].push_back({
                  pairedEdges[pairIndex].first,
                  pairedEdges[pairIndex].second,
                  carriesLogicalRows ? logicalObservableMatrix[column] : std::set<std::size_t>{}});
            }
          }
        }
      });

  using EdgeClassKey = std::tuple<std::uint64_t, std::uint64_t, std::set<std::size_t>>;
  std::map<EdgeClassKey, std::vector<std::size_t>> edgeClassToColumns;
  for (std::size_t column = 0; column < decodingMatrix.size(); ++column) {
    for (const ColumnEdgeContribution& edgeContribution : columnEdges[column]) {
      const auto edgeKey = EdgeKey(
          edgeContribution.firstDetectorNodeID,
          edgeContribution.secondDetectorNodeID);
      edgeClassToColumns[
          EdgeClassKey(edgeKey.first, edgeKey.second, edgeContribution.logicalRows)].push_back(column);
    }
  }

  edgeSpecs.reserve(edgeClassToColumns.size());
  for (const auto& [edgeClassKey, columns] : edgeClassToColumns) {
    const auto& [firstDetectorNodeID, secondDetectorNodeID, logicalRows] = edgeClassKey;
    edgeSpecs.push_back({firstDetectorNodeID, secondDetectorNodeID, logicalRows, columns});
  }
}

void MWPM::BuildUserGraph() {
  userGraph = pm::UserGraph(rowToDetector.size(), rowToObservable.size());
  if (edgeWeights.size() != edgeSpecs.size()) {
    ComputeMergedEdgeWeights();
  }

  for (std::size_t edgeIndex = 0; edgeIndex < edgeSpecs.size(); ++edgeIndex) {
    const MWPMEdgeSpec& edgeSpec = edgeSpecs[edgeIndex];
    const double weight = edgeWeights[edgeIndex];
    std::vector<std::size_t> observables;
    observables.reserve(edgeSpec.logicalRows.size());
    for (const std::size_t logicalRow : edgeSpec.logicalRows) {
      observables.push_back(logicalRow);
    }
    if (edgeSpec.secondDetectorNodeID == BoundaryNode()) {
      const int firstDetectorNodeID = CheckedIntegerCast<int>(
          edgeSpec.firstDetectorNodeID,
          "MWPM::BuildUserGraph first detector node id");
      userGraph.add_or_merge_boundary_edge(
          firstDetectorNodeID,
          observables,
          weight,
          -1.0,
          pm::SMALLEST_WEIGHT);
    } else {
      const int firstDetectorNodeID = CheckedIntegerCast<int>(
          edgeSpec.firstDetectorNodeID,
          "MWPM::BuildUserGraph first detector node id");
      const int secondDetectorNodeID = CheckedIntegerCast<int>(
          edgeSpec.secondDetectorNodeID,
          "MWPM::BuildUserGraph second detector node id");
      userGraph.add_or_merge_edge(
          firstDetectorNodeID,
          secondDetectorNodeID,
          observables,
          weight,
          -1.0,
          pm::SMALLEST_WEIGHT);
    }
  }
}

void MWPM::ComputeMergedEdgeWeights() {
  edgeWeights.assign(edgeSpecs.size(), 0.0);
  std::vector<std::size_t> edgeIndices(edgeSpecs.size());
  std::iota(edgeIndices.begin(), edgeIndices.end(), std::size_t{0});
  std::for_each(
      std::execution::par_unseq,
      edgeIndices.begin(),
      edgeIndices.end(),
      [&](const std::size_t edgeIndex) {
        const auto& columns = edgeSpecs[edgeIndex].columns;
        if (columns.empty()) {
          return;
        }
        edgeWeights[edgeIndex] = ProbabilityToWeight(
            MergeEquivalentColumnProbabilities(
                columns,
                effectiveColumnProbabilities,
                columnDescriptors));
      });
}

void MWPM::LoadOrComputeWeights(
    const Noise& noise) {
  ComputeWeights(noise);
  ComputeExactSyndromeCorrections();
}

void MWPM::ComputeWeights(
    const Noise& noise) {
  const MWPMFaultProbabilityContext probabilityContext = BuildFaultProbabilityContext(noise);
  effectiveColumnProbabilities.assign(columnDescriptors.size(), 0.0);

  auto ResolveColumn = [&](const std::size_t column) {
    effectiveColumnProbabilities[column] =
        ResolveColumnProbability(columnDescriptors[column], noise, probabilityContext);
  };

  if (cacheEnabled && probabilityContext.topologyCoversActiveLocalization) {
    tbb::parallel_for(
        tbb::blocked_range<std::size_t>(0, columnDescriptors.size()),
        [&](const tbb::blocked_range<std::size_t>& range) {
          for (std::size_t column = range.begin(); column != range.end(); ++column) {
            ResolveColumn(column);
          }
        });
  } else {
    for (std::size_t column = 0; column < columnDescriptors.size(); ++column) {
      ResolveColumn(column);
    }
  }

  ComputeMergedEdgeWeights();
}

void MWPM::ComputeExactSyndromeCorrections() {
  exactSyndromeLogicalRows.clear();
  constexpr double activeProbabilityTolerance = 0.0;
  for (const auto& [syndromeKey, columns] : exactSyndromeColumns) {
    bool hasActiveColumn = false;
    bool ambiguous = false;
    std::set<std::size_t> logicalRows;
    for (const std::size_t column : columns) {
      if (column >= effectiveColumnProbabilities.size() || column >= logicalObservableMatrix.size()) {
        throw std::out_of_range("MWPM::ComputeExactSyndromeCorrections: column index out of range.");
      }
      if (effectiveColumnProbabilities[column] <= activeProbabilityTolerance) {
        continue;
      }
      if (!hasActiveColumn) {
        logicalRows = logicalObservableMatrix[column];
        hasActiveColumn = true;
      } else if (logicalRows != logicalObservableMatrix[column]) {
        ambiguous = true;
        break;
      }
    }
    if (hasActiveColumn && !ambiguous) {
      exactSyndromeLogicalRows[syndromeKey] = std::move(logicalRows);
    }
  }
}

double MWPM::ResolveColumnProbability(
    const MWPMColumnDescriptor& descriptor,
    const Noise& noise,
    const MWPMFaultProbabilityContext& probabilityContext) const {
  if (!cacheEnabled) {
    const double effectiveInfidelity = noise.RelativeChannelInfidelity() ?
        ActiveNoiseParameter(noise) :
        std::get<0>(noise.GetChannelInfidelityRange());
    const int channelQubitArity = DecoderFaultChannelArity(noise, descriptor.circuitLocation);
    if (channelQubitArity <= 0) {
      throw std::invalid_argument("MWPM::ResolveColumnProbability: fault event must include at least one circuit-location qubit.");
    }

    const auto& channel = noise.GetChannel(noise.GetDefaultChannelIndex());
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectiveInfidelity, channelQubitArity, noise.GetPhysicalMetric());
    const auto& distribution = channel().GetSamplingDistribution(
        channelInfidelity,
        channelQubitArity);
    const auto probabilityIt = distribution.find(descriptor.operationLabel);
    if (probabilityIt == distribution.end()) {
      return descriptor.outcomeProbability;
    }
    if (!std::isfinite(probabilityIt->second) || probabilityIt->second < 0.0 || probabilityIt->second > 1.0) {
      throw std::invalid_argument("MWPM::ResolveColumnProbability: resolved fault operation probability must be finite and in [0, 1].");
    }
    if (probabilityIt->second == 0.0) {
      return descriptor.outcomeProbability;
    }
    return probabilityIt->second * descriptor.outcomeProbability;
  }

  double parentFaultProbability = 0.0;

  if (!probabilityContext.topologyCoversActiveLocalization) {
    const double effectiveInfidelity = noise.RelativeChannelInfidelity() ?
        ActiveNoiseParameter(noise) :
        std::get<0>(noise.GetChannelInfidelityRange());
    const int channelQubitArity = DecoderFaultChannelArity(noise, descriptor.circuitLocation);
    const auto& channel = noise.GetChannel(noise.GetDefaultChannelIndex());
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectiveInfidelity, channelQubitArity, noise.GetPhysicalMetric());
    const auto& distribution = channel().GetSamplingDistribution(
        channelInfidelity,
        channelQubitArity);
    const auto probabilityIt = distribution.find(descriptor.operationLabel);
    if (probabilityIt != distribution.end()) {
      parentFaultProbability = probabilityIt->second;
    }
  } else {
    const std::string locationKey = DecoderCircuitLocationKey(descriptor.circuitLocation);
    if (probabilityContext.activeLocationKeys.contains(locationKey)) {
      const auto probabilityIt = probabilityContext.operationProbabilities.find(
          DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel));
      if (probabilityIt != probabilityContext.operationProbabilities.end()) {
        parentFaultProbability = probabilityIt->second;
      }
    }
  }

  if (!std::isfinite(parentFaultProbability) || parentFaultProbability < 0.0 || parentFaultProbability > 1.0) {
    throw std::invalid_argument("MWPM::ResolveColumnProbability: parent fault probability must be finite and in [0, 1].");
  }

  if (parentFaultProbability <= 0.0) {
    if (!probabilityContext.topologyCoversActiveLocalization) {
      return std::min(descriptor.outcomeProbability, 1e-12);
    }
    if (descriptor.syntheticBoundary) {
      return descriptor.outcomeProbability;
    }
    return 0.0;
  }
  return parentFaultProbability * descriptor.outcomeProbability;
}

MWPMFaultProbabilityContext MWPM::BuildFaultProbabilityContext(
    const Noise& noise) const {
  MWPMFaultProbabilityContext context;
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedWeights = noise.localization().GetEncodedLocalizedWeights();
  if (localizedSchedule.size() != localizedWeights.size()) {
    throw std::runtime_error("MWPM::BuildFaultProbabilityContext: localized schedule/weight size mismatch.");
  }

  const double noiseParameter = ActiveNoiseParameter(noise);
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    const auto& [circuitLocation, channelIndex] = localizedSchedule[siteIndex];
    const std::string locationKey = DecoderCircuitLocationKey(circuitLocation);
    const double configuredInfidelity = localizedWeights[siteIndex];
    const double effectiveInfidelity = noise.RelativeChannelInfidelity() ?
        (configuredInfidelity * noiseParameter) :
        configuredInfidelity;
    const int channelQubitArity = DecoderFaultChannelArity(noise, circuitLocation);
    const auto& channel = noise.GetChannel(channelIndex);
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectiveInfidelity, channelQubitArity, noise.GetPhysicalMetric());
    const auto& distribution = channel().GetSamplingDistribution(
        channelInfidelity,
        channelQubitArity);
    for (const auto& [operationLabel, probability] : distribution) {
      if (operationLabel == "I" || probability <= 0.0) {
        continue;
      }
      if (!std::isfinite(probability) || probability > 1.0) {
        throw std::invalid_argument("MWPM::BuildFaultProbabilityContext: active fault probability must be finite and in [0, 1].");
      }
      context.operationProbabilities[DecoderFaultEventKey(circuitLocation, operationLabel)] += probability;
      context.activeLocationKeys.insert(locationKey);
    }
  }

  if (!context.operationProbabilities.empty()) {
    std::unordered_set<std::string> topologyEventKeys;
    topologyEventKeys.reserve(columnDescriptors.size());
    for (const MWPMColumnDescriptor& descriptor : columnDescriptors) {
      topologyEventKeys.insert(DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel));
    }

    context.topologyCoversActiveLocalization = true;
    for (const auto& [faultEventKey, probability] : context.operationProbabilities) {
      (void)probability;
      if (!topologyEventKeys.contains(faultEventKey)) {
        context.topologyCoversActiveLocalization = false;
        break;
      }
    }
  }

  return context;
}

bool MWPM::TopologyCoversLocalization(
    const Noise& noise) const {
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedWeights = noise.localization().GetEncodedLocalizedWeights();
  if (localizedSchedule.size() != localizedWeights.size()) {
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
    for (const std::string& operationLabel : FaultOutcomeOperationLabels(
             noise,
             circuitLocation,
             channelIndex,
             localizedWeights[siteIndex],
             noiseParameter)) {
      if (!topologyEventKeys.contains(DecoderFaultEventKey(circuitLocation, operationLabel))) {
        return false;
      }
    }
  }
  return true;
}

void MWPM::LoadTopology(
    const std::filesystem::path& topologyPath,
    const std::string& expectedContextKey) {
  ClearTopology();
  std::ifstream file(topologyPath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("MWPM::LoadTopology: failed to open " + topologyPath.string());
  }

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

  const auto columnCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
  columnDescriptors.reserve(columnCount);
  logicalObservableMatrix.reserve(columnCount);
  for (std::uint64_t columnIndex = 0; columnIndex < columnCount; ++columnIndex) {
    MWPMColumnDescriptor descriptor;
    descriptor.circuitLocation = ReadBinaryCircuitLocation(file, topologyPath);
    descriptor.operationLabel = ReadBinaryString(file, topologyPath);
    descriptor.outcomeProbability = ReadBinaryPod<double>(file, topologyPath);
    descriptor.syntheticBoundary = ReadBinaryPod<std::uint8_t>(file, topologyPath) != 0;
    columnDescriptors.push_back(std::move(descriptor));

    std::set<std::size_t> logicalRows;
    const auto logicalRowCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    for (std::uint64_t logicalRowIndex = 0; logicalRowIndex < logicalRowCount; ++logicalRowIndex) {
      const std::uint64_t logicalRow = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      logicalRows.insert(CheckedIntegerCast<std::size_t>(
          logicalRow,
          "MWPM::LoadTopology logical row"));
    }
    logicalObservableMatrix.push_back(std::move(logicalRows));
  }

  const auto edgeCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
  edgeSpecs.reserve(edgeCount);
  for (std::uint64_t edgeIndex = 0; edgeIndex < edgeCount; ++edgeIndex) {
    MWPMEdgeSpec edgeSpec;
    edgeSpec.firstDetectorNodeID = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    edgeSpec.secondDetectorNodeID = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    const auto logicalRowCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    for (std::uint64_t logicalRowIndex = 0; logicalRowIndex < logicalRowCount; ++logicalRowIndex) {
      const std::uint64_t logicalRow = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      edgeSpec.logicalRows.insert(CheckedIntegerCast<std::size_t>(
          logicalRow,
          "MWPM::LoadTopology edge logical row"));
    }
    const auto columnRefCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    edgeSpec.columns.reserve(columnRefCount);
    for (std::uint64_t columnRefIndex = 0; columnRefIndex < columnRefCount; ++columnRefIndex) {
      const std::uint64_t column = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      edgeSpec.columns.push_back(CheckedIntegerCast<std::size_t>(
          column,
          "MWPM::LoadTopology edge column"));
    }
    edgeSpecs.push_back(std::move(edgeSpec));
  }

  const auto exactSyndromeCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
  exactSyndromeColumns.reserve(exactSyndromeCount);
  for (std::uint64_t syndromeIndex = 0; syndromeIndex < exactSyndromeCount; ++syndromeIndex) {
    const auto detectorRowCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    std::vector<std::uint64_t> detectorRows;
    detectorRows.reserve(detectorRowCount);
    for (std::uint64_t detectorRowIndex = 0; detectorRowIndex < detectorRowCount; ++detectorRowIndex) {
      detectorRows.push_back(ReadBinaryPod<std::uint64_t>(file, topologyPath));
    }

    const auto columnCount = ReadBinaryPod<std::uint64_t>(file, topologyPath);
    std::vector<std::size_t> columns;
    columns.reserve(columnCount);
    for (std::uint64_t columnIndex = 0; columnIndex < columnCount; ++columnIndex) {
      const std::uint64_t column = ReadBinaryPod<std::uint64_t>(file, topologyPath);
      columns.push_back(CheckedIntegerCast<std::size_t>(
          column,
          "MWPM::LoadTopology exact syndrome column"));
    }
    exactSyndromeColumns.emplace(
        CanonicalDetectorRowSetKey(detectorRows),
        std::move(columns));
  }

  if (!file) {
    throw std::runtime_error("MWPM::LoadTopology: corrupt topology cache.");
  }
}

void MWPM::SaveTopology(
    const std::filesystem::path& topologyPath) const {
  std::filesystem::create_directories(topologyPath.parent_path());
  std::ofstream file(topologyPath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("MWPM::SaveTopology: failed to create " + topologyPath.string());
  }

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
    WriteBinaryPod(file, descriptor.outcomeProbability);
    WriteBinaryPod(file, static_cast<std::uint8_t>(descriptor.syntheticBoundary ? 1 : 0));

    const auto& logicalRows = logicalObservableMatrix[column];
    WriteBinaryPod(file, static_cast<std::uint64_t>(logicalRows.size()));
    for (const auto row : logicalRows) {
      WriteBinaryPod(file, static_cast<std::uint64_t>(row));
    }
  }

  WriteBinaryPod(file, static_cast<std::uint64_t>(edgeSpecs.size()));
  for (const MWPMEdgeSpec& edgeSpec : edgeSpecs) {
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

  WriteBinaryPod(file, static_cast<std::uint64_t>(exactSyndromeColumns.size()));
  for (const auto& [syndromeKey, columns] : exactSyndromeColumns) {
    std::vector<std::uint64_t> detectorRows;
    std::stringstream keyStream(syndromeKey);
    std::string rowToken;
    while (std::getline(keyStream, rowToken, ',')) {
      if (!rowToken.empty()) {
        detectorRows.push_back(ParseUInt64(rowToken, "MWPM detector row"));
      }
    }
    WriteBinaryPod(file, static_cast<std::uint64_t>(detectorRows.size()));
    for (const std::uint64_t detectorRow : detectorRows) {
      WriteBinaryPod(file, detectorRow);
    }

    WriteBinaryPod(file, static_cast<std::uint64_t>(columns.size()));
    for (const std::size_t column : columns) {
      WriteBinaryPod(file, static_cast<std::uint64_t>(column));
    }
  }

  EnsureGoodBinaryWrite(file, topologyPath);
}

std::vector<std::uint64_t> MWPM::DefectsToRows(
    const std::vector<Detector>& defects) const {
  std::set<std::uint64_t> activeRows;
  for (const auto& defect : defects) {
    const auto key = CanonicalDetectorKey(defect);
    const auto rowIt = detectorToRow.find(key);
    if (rowIt == detectorToRow.end()) {
      throw std::invalid_argument(
          "MWPM::DefectsToRows: defect detector is not present in the decoder: " + key);
    }
    if (!activeRows.insert(rowIt->second).second) {
      activeRows.erase(rowIt->second);
    }
  }
  return {activeRows.begin(), activeRows.end()};
}

std::unordered_map<QubitCoordinates, std::vector<char>> MWPM::ObservableRowsToLogicalFlips(
    const std::vector<std::uint8_t>& observableParity) const {
  if (observableParity.size() != rowToObservable.size()) {
    throw std::invalid_argument("MWPM::ObservableRowsToLogicalFlips: observable parity row count mismatch.");
  }
  std::unordered_map<QubitCoordinates, std::vector<char>> logicalFlips;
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

std::unordered_map<QubitCoordinates, std::vector<char>> MWPM::LogicalRowsToLogicalFlips(
    const std::set<std::size_t>& logicalRows) const {
  std::vector<std::uint8_t> observableParity(rowToObservable.size(), 0);
  for (const std::size_t logicalRow : logicalRows) {
    if (logicalRow >= observableParity.size()) {
      throw std::out_of_range("MWPM::LogicalRowsToLogicalFlips: logical row index out of range.");
    }
    observableParity[logicalRow] = 1;
  }
  return ObservableRowsToLogicalFlips(observableParity);
}

std::size_t MWPM::DetectorRow(
    const Detector& detector) const {
  return detectorToRow.at(CanonicalDetectorKey(detector));
}

std::size_t MWPM::ObservableRow(
    const QubitCoordinates& logicalQubit,
    char observable) const {
  return observableToRow.at(ObservableKey(logicalQubit, observable));
}

void MWPM::RegisterDetector(
    const Detector& detector) {
  const auto key = CanonicalDetectorKey(detector);
  if (detectorToRow.contains(key)) {
    return;
  }
  detectorToRow[key] = rowToDetector.size();
  rowToDetector.push_back(detector);
}

void MWPM::RegisterObservable(
    const QubitCoordinates& logicalQubit,
    char observable) {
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
  if (secondDetectorNodeID == BoundaryNode()) {
    return {firstDetectorNodeID, BoundaryNode()};
  }
  return {
      std::min(firstDetectorNodeID, secondDetectorNodeID),
      std::max(firstDetectorNodeID, secondDetectorNodeID)};
}

double MWPM::ProbabilityToWeight(
    double probability) {
  if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
    throw std::invalid_argument("MWPM::ProbabilityToWeight: probability must be finite and in [0, 1].");
  }
  const double clampedProbability = std::clamp(
      probability,
      std::numeric_limits<double>::epsilon(),
      1.0 - std::numeric_limits<double>::epsilon());
  return std::log((1.0 - clampedProbability) / clampedProbability);
}

double MWPM::MergeEquivalentColumnProbabilities(
    const std::vector<std::size_t>& columns,
    const std::vector<double>& columnProbabilities,
    const std::vector<MWPMColumnDescriptor>& descriptors) {
  std::unordered_map<std::string, double> branchProbabilityByLocation;
  for (const std::size_t column : columns) {
    if (column >= columnProbabilities.size() || column >= descriptors.size()) {
      throw std::out_of_range("MWPM::MergeEquivalentColumnProbabilities: column index out of range.");
    }
    const double probability = columnProbabilities[column];
    if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
      throw std::invalid_argument(
          "MWPM::MergeEquivalentColumnProbabilities: probability must be finite and in [0, 1].");
    }
    branchProbabilityByLocation[DecoderCircuitLocationKey(descriptors[column].circuitLocation)] += probability;
  }

  double noMergedFaultProbability = 1.0;
  for (const auto& [locationKey, branchProbability] : branchProbabilityByLocation) {
    (void)locationKey;
    noMergedFaultProbability *= (1.0 - std::clamp(branchProbability, 0.0, 1.0));
  }
  return std::clamp(1.0 - noMergedFaultProbability, 0.0, 1.0);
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
    pairs.emplace_back(detectorRows.front(), BoundaryNode());
  }
  return pairs;
}

std::uint64_t MWPM::DetectorDistance(
    std::uint64_t lhsRow,
    std::uint64_t rhsRow) const {
  const auto lhs = FirstDetectorComponent(rowToDetector.at(lhsRow));
  const auto rhs = FirstDetectorComponent(rowToDetector.at(rhsRow));
  const auto& lhsQubit = lhs.first;
  const auto& rhsQubit = rhs.first;
  const std::size_t maxSize = std::max(lhsQubit.size(), rhsQubit.size());

  std::uint64_t distance = 0;
  for (std::size_t i = 0; i < maxSize; ++i) {
    const std::uint64_t lhsCoord = (i < lhsQubit.size()) ? lhsQubit[i] : 0;
    const std::uint64_t rhsCoord = (i < rhsQubit.size()) ? rhsQubit[i] : 0;
    distance += (lhsCoord > rhsCoord) ? (lhsCoord - rhsCoord) : (rhsCoord - lhsCoord);
  }
  distance += (lhs.second > rhs.second) ? (lhs.second - rhs.second) : (rhs.second - lhs.second);
  return distance;
}

std::pair<QubitCoordinates, std::uint64_t> MWPM::FirstDetectorComponent(
    const Detector& detector) {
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

void MWPM::ToggleSparseMatrixEntry(
    std::set<std::uint64_t>& columnRows,
    std::uint64_t row) {
  const auto [it, inserted] = columnRows.insert(row);
  if (!inserted) {
    columnRows.erase(it);
  }
}

std::string MWPM::CanonicalDetectorKey(
    const Detector& detector) {
  std::vector<std::pair<QubitCoordinates, std::vector<std::uint64_t>>> entries(detector.begin(), detector.end());
  for (auto& [qubit, cycles] : entries) {
    (void)qubit;
    std::sort(cycles.begin(), cycles.end());
  }
  std::sort(entries.begin(), entries.end());

  std::ostringstream key;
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

std::string MWPM::ObservableKey(
    const QubitCoordinates& logicalQubit,
    char observable) {
  std::ostringstream key;
  for (const auto coord : logicalQubit) {
    key << coord << ',';
  }
  key << ':' << observable;
  return key.str();
}

std::string MWPM::CanonicalDetectorRowSetKey(
    const std::vector<std::uint64_t>& detectorRows) {
  std::vector<std::uint64_t> sortedRows = detectorRows;
  std::sort(sortedRows.begin(), sortedRows.end());
  sortedRows.erase(std::unique(sortedRows.begin(), sortedRows.end()), sortedRows.end());

  std::ostringstream key;
  for (const std::uint64_t row : sortedRows) {
    key << row << ',';
  }
  return key.str();
}

std::filesystem::path MWPM::BuildCacheRoot(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier) {
  const auto contexts = ResolveFaultOutcomeCacheContexts(encoding, circuitIdentifier);
  if (!contexts.empty()) {
    const auto& [initialization, observable, configuredCircuitIdentifier] = contexts.front();
    return BuildMWPMTopologyCacheRoot(encoding, noise, configuredCircuitIdentifier, initialization, observable);
  }
  return BuildMWPMTopologyCacheRoot(
      encoding,
      noise,
      circuitIdentifier,
      PauliEigenstate{},
      PauliOperator{false, {}});
}

std::string MWPM::BuildTopologyContextKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier) {
  const auto contexts = ResolveFaultOutcomeCacheContexts(encoding, circuitIdentifier);
  if (!contexts.empty()) {
    const auto& [initialization, observable, configuredCircuitIdentifier] = contexts.front();
    return BuildMWPMTopologyCacheContextKey(encoding, noise, configuredCircuitIdentifier, initialization, observable);
  }
  return BuildMWPMTopologyCacheContextKey(
      encoding,
      noise,
      circuitIdentifier,
      PauliEigenstate{},
      PauliOperator{false, {}});
}

std::vector<std::string> MWPM::FaultOutcomeOperationLabels(
    const Noise& noise,
    const CircuitLocation& circuitLocation,
    std::uint8_t channelIndex,
    double configuredWeight,
    double noiseParameter) {
  const int channelQubitArity = DecoderFaultChannelArity(noise, circuitLocation);
  std::vector<std::string> operationLabels;

  if (channelQubitArity == 1 && !noise.UseTwoQubitChannels()) {
    const auto& singleQubitFaultLayouts = GetStabilizerChannelCircuitLayouts(1);
    operationLabels.reserve(singleQubitFaultLayouts.size());
    for (const auto& [operationLabel, layout] : singleQubitFaultLayouts) {
      (void)layout;
      if (operationLabel != "I") {
        operationLabels.push_back(operationLabel);
      }
    }
    std::sort(operationLabels.begin(), operationLabels.end());
    return operationLabels;
  }

  const double effectiveInfidelity = noise.RelativeChannelInfidelity() ?
      (configuredWeight * noiseParameter) :
      configuredWeight;
  const auto& channel = noise.GetChannel(channelIndex);
  const double channelInfidelity =
      channel().ResolveChannelInfidelity(effectiveInfidelity, channelQubitArity, noise.GetPhysicalMetric());
  const auto& samplingDistribution = channel().GetSamplingDistribution(
      channelInfidelity,
      channelQubitArity);
  operationLabels.reserve(samplingDistribution.size());
  for (const auto& [operationLabel, probability] : samplingDistribution) {
    if (operationLabel != "I" && probability > 0.0) {
      operationLabels.push_back(operationLabel);
    }
  }
  std::sort(operationLabels.begin(), operationLabels.end());
  return operationLabels;
}

double MWPM::ActiveNoiseParameter(
    const Noise& noise) {
  auto [noiseParameter, faultCount] = noise.localization().GetNoiseParameter();
  (void)faultCount;
  if (noiseParameter <= 0.0) {
    noiseParameter = std::get<1>(noise.GetChannelInfidelityRange());
  }
  return noiseParameter;
}
