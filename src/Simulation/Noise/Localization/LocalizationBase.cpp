////////////////////////////////////////////////////////////
/// @file LocalizationBase.cpp
/// @brief Implementation of the LocalizationBase class for noise localization strategies.
///
/// This file contains the implementation of the LocalizationBase class methods,
/// which serves as the foundational abstract base class for all noise localization
/// strategies used within FaultSim.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "LocalizationBase.hpp"

#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Process.hpp>

#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <execution>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string_view>
#include <syncstream>
#include <thread>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Acceptance headroom for numerically resolved channel ratios near interval boundaries.
////////////////////////////////////////////////////////////
static constexpr double REFERENCE_COVERAGE_ACCEPTANCE_HEADROOM = 5e-3;

////////////////////////////////////////////////////////////
/// @brief Rounding allowance when a coverage acceptance is compared with the requested minimum acceptance.
////////////////////////////////////////////////////////////
static constexpr double REFERENCE_COVERAGE_ACCEPTANCE_ROUNDING = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Significant digits of the normalized multipliers in a two-qubit channel localization argument.
////////////////////////////////////////////////////////////
static constexpr int TWO_QUBIT_MULTIPLIER_SIGNIFICANT_DIGITS = 3;

////////////////////////////////////////////////////////////
/// @brief Rounding allowance outside [0, 1] accepted for a resolved per-location fault probability.
////////////////////////////////////////////////////////////
static constexpr double FAULT_PROBABILITY_ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Bit pattern of negative infinity, the stored log mass of an impossible selection.
////////////////////////////////////////////////////////////
static constexpr std::uint64_t NEGATIVE_INFINITY_BITS = 0xfff0000000000000ULL;

////////////////////////////////////////////////////////////
/// @brief Nonzero fault-count probabilities printed per line in the verbose fault-distribution listing.
////////////////////////////////////////////////////////////
static constexpr int FAULT_DISTRIBUTION_ENTRIES_PER_LINE = 5;

////////////////////////////////////////////////////////////
/// @brief Seconds the verbose fault-distribution listing stays on screen before the run continues.
////////////////////////////////////////////////////////////
static constexpr int FAULT_DISTRIBUTION_DISPLAY_PAUSE_SECONDS = 4;

////////////////////////////////////////////////////////////
/// @brief Bisection steps used to locate a strength boundary between a valid and an invalid bound.
////////////////////////////////////////////////////////////
static constexpr std::size_t STRENGTH_BISECTION_STEPS = 40;

////////////////////////////////////////////////////////////
/// @brief Largest lower bound of the reference search domain, in the configured physical metric.
////////////////////////////////////////////////////////////
static constexpr double REFERENCE_SEARCH_LOWER_BOUND = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Factor by which an unreachable lower search bound is raised until every channel can be built.
////////////////////////////////////////////////////////////
static constexpr double REFERENCE_SEARCH_LOWER_BOUND_STEP = 10.0;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the allowed difference between conditional fault-type probabilities or fault-odds ratios.
////////////////////////////////////////////////////////////
static constexpr double CONDITIONAL_RATIO_ABSOLUTE_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative allowed difference between conditional fault-type probabilities or fault-odds ratios.
////////////////////////////////////////////////////////////
static constexpr double CONDITIONAL_RATIO_RELATIVE_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Largest log-mass difference at which an adjacent fault count counts as a near tie for the rejection envelope.
////////////////////////////////////////////////////////////
static constexpr double ADJACENT_FAULT_COUNT_TIE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Magnitude below which a negative log rejection envelope is set to zero.
////////////////////////////////////////////////////////////
static constexpr double LOG_ENVELOPE_ZERO_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Rounding allowance when a log rejection envelope is compared with the largest allowed envelope.
////////////////////////////////////////////////////////////
static constexpr double LOG_ENVELOPE_COMPARISON_ALLOWANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Logarithmic target probes used to bound the acceptance of candidate reference intervals.
////////////////////////////////////////////////////////////
static constexpr std::size_t TARGET_PROBE_RESOLUTION = 128;

////////////////////////////////////////////////////////////
/// @brief Logarithmically spaced candidate references generated across the probe range.
////////////////////////////////////////////////////////////
static constexpr std::size_t COVERAGE_CANDIDATE_REFERENCE_COUNT = 33;

////////////////////////////////////////////////////////////
/// @brief Consecutive coverage steps advancing by one quantization lane before remaining targets are covered directly.
////////////////////////////////////////////////////////////
static constexpr std::size_t MAXIMUM_SINGLE_LANE_COVERAGE_STEPS = 3;

////////////////////////////////////////////////////////////
/// @brief Validation passes per selected interval; an interval still failing on the last pass shrinks to its reference.
////////////////////////////////////////////////////////////
static constexpr std::size_t COVERAGE_VALIDATION_PASSES = 4;

////////////////////////////////////////////////////////////
/// @brief Logarithmic probes on each side of a reference when a selected interval is validated.
////////////////////////////////////////////////////////////
static constexpr std::size_t COVERAGE_VALIDATION_PROBES_PER_SIDE = 17;

////////////////////////////////////////////////////////////
/// @brief Digits after the decimal point of physical-metric values and probability sums in error messages.
////////////////////////////////////////////////////////////
static constexpr int MESSAGE_SCIENTIFIC_PRECISION = 12;

double SumLargestFixedCountContributions(std::vector<std::pair<double, std::size_t>> contributions, std::size_t count) {
  std::sort(contributions.begin(), contributions.end(), [](const auto& left, const auto& right) {
    return left.first > right.first;
  });
  double result = 0.0;
  for (const auto& [contribution, multiplicity] : contributions) {
    if (count == 0) {
      break;
    }
    const std::size_t selected = std::min(count, multiplicity);
    result += selected * contribution;
    count -= selected;
  }
  return (count == 0) ? result : -std::numeric_limits<double>::infinity();
}

std::vector<std::size_t> SampleUniformLocations(const std::vector<std::size_t>& locations, const std::size_t count) {
  if (count > locations.size()) {
    throw std::invalid_argument("SampleUniformLocations: requested count exceeds group size.");
  }
  if (count == locations.size()) {
    return locations;
  }
  if (count == 0) {
    return {};
  }

  ////////////////////////////////////////////////////////////
  /// @brief Per-thread random stream for uniform location-subset draws.
  ////////////////////////////////////////////////////////////
  thread_local std::mt19937 rng(std::random_device{}());
  const bool sampleSelected = (count <= locations.size() - count);
  const std::size_t selectionCount = (sampleSelected ? count : locations.size() - count);
  std::unordered_set<std::size_t> selected;
  selected.reserve(selectionCount);
  for (std::size_t index = locations.size() - selectionCount; index < locations.size(); ++index) {
    const auto draw = std::uniform_int_distribution<std::size_t>(0, index)(rng);
    if (!selected.insert(draw).second) {
      selected.insert(index);
    }
  }
  std::vector<std::size_t> result;
  result.reserve(count);
  if (sampleSelected) {
    for (const auto index : selected) {
      result.push_back(locations[index]);
    }
  } else {
    for (std::size_t index = 0; index < locations.size(); ++index) {
      if (!selected.contains(index)) {
        result.push_back(locations[index]);
      }
    }
  }
  return result;
}

LocalizationBase::LocalizationBase(const std::string& localizationIdentifier)
    : localizationIdentifier(localizationIdentifier) {
}

std::string LocalizationBase::NormalizeTwoQubitChannelArgumentFormat(const std::string& localizationArgs) {
  const std::string normalizedArgs = RemoveWhitespace(localizationArgs);

  if (normalizedArgs.empty()) {
    return "0";
  }

  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() > 3) {
    throw std::invalid_argument(
        "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat: expected at most two '|' separators.");
  }

  const std::size_t parsedTwoQubitChannelFlag =
      ParseSize(tokens[0], "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat two-qubit channel flag");
  const bool useTwoQubitChannel = (parsedTwoQubitChannelFlag == 1);

  if (!useTwoQubitChannel) {
    if (tokens.size() > 1) {
      throw std::invalid_argument(
          "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat: physical-metric multipliers are only valid when "
          "the two-qubit channel flag is 1.");
    }
    return "0";
  }

  if (tokens.size() == 1) {
    return "1";
  }

  double singleQubitPhysicalMetricMultiplier = 1.0;
  double twoQubitPhysicalMetricMultiplier = 1.0;
  if (tokens.size() == 2) {
    twoQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[1], "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat two-qubit physical-metric multiplier");
  } else {
    singleQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[1], "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat single-qubit physical-metric multiplier");
    twoQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[2], "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat two-qubit physical-metric multiplier");
  }

  if (singleQubitPhysicalMetricMultiplier == 0.0 && twoQubitPhysicalMetricMultiplier == 0.0) {
    throw std::invalid_argument(
        "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat: at least one physical-metric multiplier must be "
        "positive.");
  }

  const double maximumMultiplier = std::max(singleQubitPhysicalMetricMultiplier, twoQubitPhysicalMetricMultiplier);
  singleQubitPhysicalMetricMultiplier /= maximumMultiplier;
  twoQubitPhysicalMetricMultiplier /= maximumMultiplier;

  std::ostringstream singleQubitStream;
  singleQubitStream << std::setprecision(TWO_QUBIT_MULTIPLIER_SIGNIFICANT_DIGITS) << std::defaultfloat
                    << singleQubitPhysicalMetricMultiplier;
  std::ostringstream twoQubitStream;
  twoQubitStream << std::setprecision(TWO_QUBIT_MULTIPLIER_SIGNIFICANT_DIGITS) << std::defaultfloat
                 << twoQubitPhysicalMetricMultiplier;

  const std::string singleQubitToken = singleQubitStream.str();
  const std::string twoQubitToken = twoQubitStream.str();
  if (singleQubitToken == "1" && twoQubitToken == "1") {
    return "1";
  }

  return "1|" + singleQubitToken + "|" + twoQubitToken;
}

std::tuple<bool, double, double> LocalizationBase::ParseTwoQubitChannelArguments(const std::string& normalizedArgs) {
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  const bool useTwoQubitChannelsFlag = (tokens[0] == "1");
  double singleQubitPhysicalMetricMultiplier = 1.0;
  double twoQubitPhysicalMetricMultiplier = 1.0;
  if (tokens.size() == 3) {
    singleQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[1], "LocalizationBase::ParseTwoQubitChannelArguments single-qubit physical-metric multiplier");
    twoQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[2], "LocalizationBase::ParseTwoQubitChannelArguments two-qubit physical-metric multiplier");
  }
  return {useTwoQubitChannelsFlag, singleQubitPhysicalMetricMultiplier, twoQubitPhysicalMetricMultiplier};
}

double LocalizationBase::GetLocalizedPhysicalMetricMultiplier(const CircuitLocation& circuitLocation) const {
  if (useTwoQubitChannels && circuitLocation.qubits.size() == 2 &&
      TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
    return twoQubitPhysicalMetricMultiplier;
  }
  return singleQubitPhysicalMetricMultiplier;
}

bool LocalizationBase::RequiresFaultTolerance() const {
  return requiresFaultTolerance;
}

const std::vector<std::pair<CircuitLocation, uint8_t>>& LocalizationBase::GetEncodedLocalizedSchedule() const {
  return encodedLocalizedInfo;
}

const std::vector<double>& LocalizationBase::GetEncodedLocalizedMultipliers() const {
  return encodedLocalizedMultipliers;
}

void LocalizationBase::ValidateFaultConfiguration(const SampledFaultConfiguration& faults, const Noise& noise) const {
  std::set<std::size_t> used;
  const auto& labels = GetSerializedFaultOperationLabelTable();
  for (const auto& [cycle, slots] : faults) {
    for (const bool before : {true, false}) {
      const auto& slot = (before ? slots.first : slots.second);
      if (slot.first.size() != slot.second.size()) {
        throw std::invalid_argument("Replay: fault site/label counts differ.");
      }
      for (std::size_t i = 0; i < slot.first.size(); ++i) {
        const auto index = slot.first[i];
        if (index >= encodedLocalizedInfo.size()) {
          throw std::invalid_argument("Replay: invalid fault site.");
        }
        const auto& [location, channel] = encodedLocalizedInfo[index];
        if (location.cycleIndex != cycle || !used.insert(index).second ||
            (GetEncodedLocalizedNoisePlacement(index) == NoisePlacement::BEFORE) != before ||
            slot.second[i] >= labels.size()) {
          throw std::invalid_argument("Replay: inconsistent or duplicated fault site.");
        }
        const auto value =
            encodedLocalizedMultipliers.at(index) * (relativePhysicalMetricValues ? noiseParameter : 1.0);
        const auto& definition = noise.GetChannel(channel)();
        const auto infidelity =
            definition.ResolveChannelInfidelity(value, location.qubits.size(), noise.GetPhysicalMetric());
        const auto distribution = definition.GetQuasiDistribution(
            infidelity, location.qubits.size(), noise.GetDecompositionApproximationTolerance());
        if (labels[slot.second[i]] == "I" || !distribution.contains(labels[slot.second[i]])) {
          throw std::invalid_argument("Replay: fault operation is outside the channel support.");
        }
      }
    }
  }
}

const LocalizedScheduleIndices& LocalizationBase::GetEncodedLocalizedScheduleIndices(
    const std::uint64_t noisyCycleIndex) const {
  ////////////////////////////////////////////////////////////
  /// @brief Stable empty before/after index lists for a cycle without localized noise.
  ////////////////////////////////////////////////////////////
  static const LocalizedScheduleIndices EMPTY_LOCALIZED_SCHEDULE_INDICES = {};
  const auto scheduleIndices = encodedLocalizedScheduleIndices.find(noisyCycleIndex);
  if (scheduleIndices == encodedLocalizedScheduleIndices.end()) {
    return EMPTY_LOCALIZED_SCHEDULE_INDICES;
  }
  return scheduleIndices->second;
}

NoisePlacement LocalizationBase::GetEncodedLocalizedNoisePlacement(std::size_t localizedScheduleIndex) const {
  if (localizedScheduleIndex >= encodedLocalizedInfo.size()) {
    throw std::out_of_range(
        "LocalizationBase::GetEncodedLocalizedNoisePlacement: localized schedule index is out of range.");
  }

  const auto& circuitLocation = encodedLocalizedInfo[localizedScheduleIndex].first;
  const auto& [preIdealIndices, postIdealIndices] = GetEncodedLocalizedScheduleIndices(circuitLocation.cycleIndex);
  const bool isPreIdeal =
      (std::find(preIdealIndices.begin(), preIdealIndices.end(), localizedScheduleIndex) != preIdealIndices.end());
  const bool isPostIdeal =
      (std::find(postIdealIndices.begin(), postIdealIndices.end(), localizedScheduleIndex) != postIdealIndices.end());
  if (isPreIdeal == isPostIdeal) {
    throw std::runtime_error(
        "LocalizationBase::GetEncodedLocalizedNoisePlacement: localized schedule index has an invalid pre/post "
        "partition.");
  }
  return isPreIdeal ? NoisePlacement::BEFORE : NoisePlacement::AFTER;
}

void LocalizationBase::ConstructNoisePlacementMap(const Noise& noise) {
  encodedLocalizedScheduleIndices.clear();
  for (std::size_t siteIndex = 0; siteIndex < encodedLocalizedInfo.size(); ++siteIndex) {
    const CircuitLocation& circuitLocation = encodedLocalizedInfo[siteIndex].first;
    auto& [preIdealIndices, postIdealIndices] = encodedLocalizedScheduleIndices[circuitLocation.cycleIndex];
    if (noise.ResolveNoisePlacement(circuitLocation.operationType) == NoisePlacement::BEFORE) {
      preIdealIndices.push_back(siteIndex);
    } else {
      postIdealIndices.push_back(siteIndex);
    }
  }
}

void LocalizationBase::ConstructNoiseMap(const Encoding& encoding, const Noise& noise) {
  operationSamplingData.clear();
  samplingLocations.clear();
  samplingLocations.reserve(encodedLocalizedInfo.size());
  std::map<std::tuple<std::size_t, std::size_t, std::int64_t>, std::size_t> samplerIndices;
  operationWeights.clear();
  eventLogProbabilityData.clear();
  ConstructNoisePlacementMap(noise);
  localizedFaultLocationSamplingCacheFile = GetLocalizationDir() / GetLocalizationIdentifier(true) /
      noise.GetNoiseCacheIdentifier(true) / noise.GetPhysicalMetric(true) / encoding().GetEncodingIdentifier(true) /
      "LocalizedGroupSampling";
  for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); channelIndex++) {
    noise.GetChannel(channelIndex)().ClearKrausCaches();
  }

  maxImportanceWeight = 0.0;

  for (std::size_t i = 0; i < encodedLocalizedInfo.size(); i++) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[i];
    const auto configuredPhysicalMetricValue = encodedLocalizedMultipliers[i];
    const auto effectiveNoiseParameter =
        (relativePhysicalMetricValues ? (configuredPhysicalMetricValue * noiseParameter)
                                      : configuredPhysicalMetricValue);
    const std::int64_t noiseParameterLane = QuantizeDouble(effectiveNoiseParameter);
    std::size_t numQubits = circuitLocation.qubits.size();

    if (numQubits == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }

    const std::size_t channelQubitArity = numQubits;
    const auto samplerKey = std::make_tuple(channelIndex, numQubits, noiseParameterLane);
    if (!samplerIndices.contains(samplerKey)) {
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity =
          channel().ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
      const auto& samplingDistribution = channel().GetSamplingDistribution(
          channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
      const auto quasiDistribution = channel().GetQuasiDistribution(
          channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
      if (channel().IsUnitary()) {
        (void)(channel().GetQuestCompMatr(channelInfidelity, channelQubitArity));
      } else {
        (void)(channel().GetQuestKrausMap(channelInfidelity, channelQubitArity));
        (void)(channel().GetQuestKrausMatrices(channelInfidelity, channelQubitArity));
      }

      std::vector<std::string> operations;
      std::vector<double> operationProbabilities;
      for (const auto& [operation, probability] : samplingDistribution) {
        if (operation != "I") {
          operations.push_back(operation);
          operationProbabilities.push_back(probability);
          operationWeights[channelIndex][numQubits][noiseParameterLane][operation] =
              quasiDistribution.at(operation) / probability;
          maxImportanceWeight = std::max(maxImportanceWeight, std::abs(quasiDistribution.at(operation) / probability));
        }
      }

      std::discrete_distribution<std::size_t>::param_type samplingParameters(
          operationProbabilities.begin(), operationProbabilities.end());
      OperationSamplingData samplingData{
          std::move(operations), std::move(operationProbabilities), std::move(samplingParameters), {}, {}};
      for (const auto& operation : samplingData.operations) {
        samplingData.importanceWeights.push_back(
            operationWeights.at(channelIndex).at(numQubits).at(noiseParameterLane).at(operation));
        samplingData.operationLabels.push_back(GetSerializedFaultOperationLabelIndexMap().at(operation));
      }
      samplerIndices.emplace(samplerKey, operationSamplingData.size());
      operationSamplingData.push_back(std::move(samplingData));
    }
    samplingLocations.push_back(
        {circuitLocation.cycleIndex, GetEncodedLocalizedNoisePlacement(i), samplerIndices.at(samplerKey)});
  }

  for (auto& [channelIndex, byQubitCount] : operationWeights) {
    (void)(channelIndex);
    for (auto& [numQubits, byInfidelity] : byQubitCount) {
      (void)(numQubits);
      for (auto& [channelInfidelity, operationWeightMapping] : byInfidelity) {
        (void)(channelInfidelity);
        for (auto& [operation, weight] : operationWeightMapping) {
          (void)(operation);
          weight /= maxImportanceWeight;
        }
      }
    }
  }

  for (auto& samplingData : operationSamplingData) {
    for (auto& weight : samplingData.importanceWeights) {
      weight /= maxImportanceWeight;
    }
  }

  if (maxImportanceWeight <= 0.0) {
    maxImportanceWeight = 1.0;
  }

  UpdateLocalizedFaultProbabilities(noise);
}

void LocalizationBase::UpdateLocalizedFaultProbabilities(const Noise& noise) {
  encodedLocalizedFaultProbabilities.assign(encodedLocalizedInfo.size(), 0.0);
  localizedEqualFaultProbabilityGroups.clear();
  localizedGroupFaultProbabilityLanes.clear();
  localizedFaultLocationSamplingState = {};
  localizedAlwaysFaultCount = 0;
  localizedAlwaysFaultLocations.clear();
  localizedAlwaysNonFaultCount = 0;

  std::unordered_map<uint8_t, std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>>>
      cachedFaultProbabilities;
  std::unordered_map<std::int64_t, std::size_t> localizedGroupIndexByFaultProbabilityLane;
  for (std::size_t i = 0; i < encodedLocalizedInfo.size(); ++i) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[i];
    const auto configuredPhysicalMetricValue = encodedLocalizedMultipliers[i];
    const double effectiveNoiseParameter =
        (relativePhysicalMetricValues ? (configuredPhysicalMetricValue * noiseParameter)
                                      : configuredPhysicalMetricValue);
    const std::int64_t effectiveLane = QuantizeDouble(effectiveNoiseParameter);

    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }

    const std::size_t channelQubitArity = numQubits;
    if (!cachedFaultProbabilities.contains(channelIndex) ||
        !cachedFaultProbabilities[channelIndex].contains(numQubits) ||
        !cachedFaultProbabilities[channelIndex][numQubits].contains(effectiveLane)) {
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity =
          channel().ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
      const auto& samplingDistribution = channel().GetSamplingDistribution(
          channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
      double faultProbability = 1.0;
      if (samplingDistribution.contains("I")) {
        faultProbability -= samplingDistribution.at("I");
      }
      cachedFaultProbabilities[channelIndex][numQubits][effectiveLane] = faultProbability;
    }

    double faultProbability = cachedFaultProbabilities.at(channelIndex).at(numQubits).at(effectiveLane);
    if (!IsFiniteDistributionDouble(faultProbability) || faultProbability < -FAULT_PROBABILITY_ROUNDING_TOLERANCE ||
        faultProbability > 1.0 + FAULT_PROBABILITY_ROUNDING_TOLERANCE) {
      throw std::runtime_error(
          "LocalizationBase::UpdateLocalizedFaultProbabilities: resolved fault probability is outside [0, 1].");
    }

    faultProbability = std::clamp(faultProbability, 0.0, 1.0);
    const std::int64_t faultProbabilityLane = QuantizeDouble(faultProbability);
    const double canonicalFaultProbability = std::clamp(RepresentativeDouble(faultProbabilityLane), 0.0, 1.0);
    encodedLocalizedFaultProbabilities[i] = canonicalFaultProbability;

    if (canonicalFaultProbability == 0.0) {
      ++localizedAlwaysNonFaultCount;
      continue;
    }
    if (canonicalFaultProbability == 1.0) {
      ++localizedAlwaysFaultCount;
      localizedAlwaysFaultLocations.push_back(i);
      continue;
    }

    if (!localizedGroupIndexByFaultProbabilityLane.contains(faultProbabilityLane)) {
      const std::size_t groupIndex = localizedEqualFaultProbabilityGroups.size();
      localizedGroupIndexByFaultProbabilityLane[faultProbabilityLane] = groupIndex;
      localizedEqualFaultProbabilityGroups.emplace_back();
      localizedGroupFaultProbabilityLanes.push_back(faultProbabilityLane);
    }
    const std::size_t groupIndex = localizedGroupIndexByFaultProbabilityLane.at(faultProbabilityLane);
    localizedEqualFaultProbabilityGroups[groupIndex].push_back(i);
  }

  std::vector<std::size_t> groupOrder(localizedEqualFaultProbabilityGroups.size());
  std::iota(groupOrder.begin(), groupOrder.end(), std::size_t{0});
  std::sort(groupOrder.begin(), groupOrder.end(), [&](std::size_t first, std::size_t second) {
    const std::size_t firstSize = localizedEqualFaultProbabilityGroups[first].size();
    const std::size_t secondSize = localizedEqualFaultProbabilityGroups[second].size();
    if (firstSize != secondSize) {
      return firstSize > secondSize;
    }
    return localizedGroupFaultProbabilityLanes[first] < localizedGroupFaultProbabilityLanes[second];
  });

  std::vector<std::vector<std::size_t>> sortedGroups;
  std::vector<std::int64_t> sortedLanes;
  sortedGroups.reserve(groupOrder.size());
  sortedLanes.reserve(groupOrder.size());
  for (const std::size_t groupIndex : groupOrder) {
    sortedGroups.push_back(std::move(localizedEqualFaultProbabilityGroups[groupIndex]));
    sortedLanes.push_back(localizedGroupFaultProbabilityLanes[groupIndex]);
  }
  localizedEqualFaultProbabilityGroups = std::move(sortedGroups);
  localizedGroupFaultProbabilityLanes = std::move(sortedLanes);

  if (!localizedFaultLocationSamplingCacheFile.empty() &&
      localizedFaultLocationSamplingCacheFile.extension() == ".bin") {
    localizedFaultLocationSamplingCacheFile = localizedFaultLocationSamplingCacheFile.parent_path();
  }

  if (!localizedFaultLocationSamplingCacheFile.empty()) {
    const std::filesystem::path cacheDirectory = localizedFaultLocationSamplingCacheFile;
    if (ShouldInvalidateCache() || ShouldInvalidateDataCache("Localization", GetLocalizationIdentifier(false))) {
      ClearCachePath(cacheDirectory);
    }
    std::filesystem::create_directories(cacheDirectory);

    std::uint64_t fingerprint = FNV1A_64_OFFSET_BASIS;
    const auto AddFingerprintValue = [&](std::uint64_t value) {
      std::array<char, sizeof(value)> bytes;
      for (std::size_t byteIndex = 0; byteIndex < sizeof(value); ++byteIndex) {
        bytes[byteIndex] = static_cast<char>((value >> (8 * byteIndex)) & 0xffULL);
      }
      fingerprint = HashFnv1a64(std::string_view(bytes.data(), bytes.size()), fingerprint);
    };
    AddFingerprintValue(encodedLocalizedInfo.size());
    AddFingerprintValue(localizedAlwaysFaultCount);
    AddFingerprintValue(localizedAlwaysNonFaultCount);
    AddFingerprintValue(localizedEqualFaultProbabilityGroups.size());
    for (std::size_t groupIndex = 0; groupIndex < localizedEqualFaultProbabilityGroups.size(); ++groupIndex) {
      AddFingerprintValue(localizedEqualFaultProbabilityGroups[groupIndex].size());
      AddFingerprintValue(static_cast<std::uint64_t>(localizedGroupFaultProbabilityLanes[groupIndex]));
    }

    std::ostringstream fingerprintStream;
    fingerprintStream << std::hex << std::setfill('0') << std::setw(16) << fingerprint;
    localizedFaultLocationSamplingCacheFile = cacheDirectory / ("Tables_" + fingerprintStream.str() + ".bin");

    if (localizedEqualFaultProbabilityGroups.size() > 1 &&
        std::filesystem::exists(localizedFaultLocationSamplingCacheFile) &&
        !LoadLocalizedFaultLocationSamplingCache(
            localizedFaultLocationSamplingCacheFile, localizedFaultLocationSamplingState)) {
      std::error_code removalError;
      std::filesystem::remove(localizedFaultLocationSamplingCacheFile, removalError);
      localizedFaultLocationSamplingState = {};
    }
  }

  PrepareFaultLocationSampling(faultCount);
}

void LocalizationBase::PrepareFaultLocationSampling(std::size_t sampledFaultCount) {
  const std::size_t locationCount = encodedLocalizedInfo.size();
  const std::size_t maximumFaultCount = locationCount - localizedAlwaysNonFaultCount;
  if (sampledFaultCount < localizedAlwaysFaultCount || sampledFaultCount > maximumFaultCount) {
    throw std::runtime_error(
        "LocalizationBase::SampleFaultLocations: requested fault count has zero probability under the active localized "
        "noise model.");
  }

  const std::size_t variableFaultCount = sampledFaultCount - localizedAlwaysFaultCount;
  const std::size_t variableNonFaultCount = (locationCount - sampledFaultCount) - localizedAlwaysNonFaultCount;
  const bool sampleFaults = (variableFaultCount <= variableNonFaultCount);
  const std::size_t requiredDepth = (sampleFaults ? variableFaultCount : variableNonFaultCount);
  const std::size_t groupCount = localizedEqualFaultProbabilityGroups.size();

  if (groupCount <= 1) {
    return;
  }

  bool stateInitialized = false;
  if (localizedFaultLocationSamplingState.faultGroupLogMasses.size() != groupCount ||
      localizedFaultLocationSamplingState.nonFaultGroupLogMasses.size() != groupCount ||
      localizedFaultLocationSamplingState.faultSuffixLogMasses.size() != groupCount ||
      localizedFaultLocationSamplingState.nonFaultSuffixLogMasses.size() != groupCount) {
    localizedFaultLocationSamplingState = {};
    localizedFaultLocationSamplingState.faultGroupLogMasses.assign(groupCount, std::vector<double>{0.0});
    localizedFaultLocationSamplingState.nonFaultGroupLogMasses.assign(groupCount, std::vector<double>{0.0});
    localizedFaultLocationSamplingState.faultSuffixLogMasses.assign(groupCount, std::vector<double>{0.0});
    localizedFaultLocationSamplingState.nonFaultSuffixLogMasses.assign(groupCount, std::vector<double>{0.0});
    stateInitialized = true;
  }

  auto& groupLogMasses =
      (sampleFaults ? localizedFaultLocationSamplingState.faultGroupLogMasses
                    : localizedFaultLocationSamplingState.nonFaultGroupLogMasses);
  auto& suffixLogMasses =
      (sampleFaults ? localizedFaultLocationSamplingState.faultSuffixLogMasses
                    : localizedFaultLocationSamplingState.nonFaultSuffixLogMasses);
  std::size_t& preparedDepth =
      (sampleFaults ? localizedFaultLocationSamplingState.preparedFaultDepth
                    : localizedFaultLocationSamplingState.preparedNonFaultDepth);

  if (requiredDepth <= preparedDepth && !stateInitialized) {
    return;
  }

  const std::size_t previousDepth = preparedDepth;
  for (std::size_t groupIndex = 0; groupIndex < groupCount; ++groupIndex) {
    const std::size_t groupSize = localizedEqualFaultProbabilityGroups[groupIndex].size();
    const double faultProbability = RepresentativeDouble(localizedGroupFaultProbabilityLanes[groupIndex]);
    const double logOdds = std::log(faultProbability) - std::log1p(-faultProbability);
    const double selectionLogOdds = (sampleFaults ? logOdds : -logOdds);
    auto& groupMasses = groupLogMasses[groupIndex];
    const std::size_t maximumGroupSelection = std::min(groupSize, requiredDepth);
    while (groupMasses.size() <= maximumGroupSelection) {
      const std::size_t selectedCount = groupMasses.size() - 1;
      groupMasses.push_back(
          groupMasses.back() + std::log(static_cast<double>(groupSize - selectedCount)) -
          std::log(static_cast<double>(selectedCount + 1)) + selectionLogOdds);
    }
  }

  const double negativeInfinity = -std::numeric_limits<double>::infinity();
  const auto IsNegativeInfinity = [](double value) {
    return std::bit_cast<std::uint64_t>(value) == NEGATIVE_INFINITY_BITS;
  };
  auto& terminalSuffix = suffixLogMasses.back();
  terminalSuffix.resize(requiredDepth + 1, negativeInfinity);
  terminalSuffix[0] = 0.0;

  for (std::size_t groupIndex = groupCount - 1; groupIndex > 0; --groupIndex) {
    const std::size_t outputIndex = groupIndex - 1;
    const std::size_t groupSize = localizedEqualFaultProbabilityGroups[groupIndex].size();
    const auto& groupMasses = groupLogMasses[groupIndex];
    const auto& followingSuffix = suffixLogMasses[groupIndex];
    auto& outputSuffix = suffixLogMasses[outputIndex];
    outputSuffix.resize(requiredDepth + 1, negativeInfinity);

    for (std::size_t selectedTotal = previousDepth + 1; selectedTotal <= requiredDepth; ++selectedTotal) {
      const std::size_t maximumGroupSelection = std::min(groupSize, selectedTotal);
      double maximumLogMass = negativeInfinity;
      for (std::size_t groupSelection = 0; groupSelection <= maximumGroupSelection; ++groupSelection) {
        const double followingMass = followingSuffix[selectedTotal - groupSelection];
        if (IsNegativeInfinity(followingMass)) {
          continue;
        }
        maximumLogMass = std::max(maximumLogMass, groupMasses[groupSelection] + followingMass);
      }

      if (IsNegativeInfinity(maximumLogMass)) {
        continue;
      }

      double scaledMassSum = 0.0;
      for (std::size_t groupSelection = 0; groupSelection <= maximumGroupSelection; ++groupSelection) {
        const double followingMass = followingSuffix[selectedTotal - groupSelection];
        if (IsNegativeInfinity(followingMass)) {
          continue;
        }
        scaledMassSum += std::exp(groupMasses[groupSelection] + followingMass - maximumLogMass);
      }
      outputSuffix[selectedTotal] = maximumLogMass + std::log(scaledMassSum);
    }
  }

  preparedDepth = requiredDepth;
  if (!localizedFaultLocationSamplingCacheFile.empty()) {
    SaveLocalizedFaultLocationSamplingCache(
        localizedFaultLocationSamplingCacheFile, localizedFaultLocationSamplingState);
  }
}

std::vector<std::size_t> LocalizationBase::SampleFaultLocations(std::size_t sampledFaultCount) const {
  const std::size_t locationCount = encodedLocalizedInfo.size();
  const std::size_t maximumFaultCount = locationCount - localizedAlwaysNonFaultCount;
  if (sampledFaultCount < localizedAlwaysFaultCount || sampledFaultCount > maximumFaultCount) {
    throw std::runtime_error(
        "LocalizationBase::SampleFaultLocations: requested fault count has zero probability under the active localized "
        "noise model.");
  }

  if (sampledFaultCount == 0) {
    return {};
  }
  if (sampledFaultCount == locationCount) {
    std::vector<std::size_t> allLocations(locationCount);
    std::iota(allLocations.begin(), allLocations.end(), std::size_t{0});
    return allLocations;
  }

  const std::size_t variableFaultCount = sampledFaultCount - localizedAlwaysFaultCount;
  const std::size_t variableNonFaultCount = (locationCount - sampledFaultCount) - localizedAlwaysNonFaultCount;
  const bool sampleFaults = (variableFaultCount <= variableNonFaultCount);
  const std::size_t requiredSelectionCount = (sampleFaults ? variableFaultCount : variableNonFaultCount);
  const std::size_t groupCount = localizedEqualFaultProbabilityGroups.size();

  std::vector<std::size_t> selectedVariableLocations;
  selectedVariableLocations.reserve(requiredSelectionCount);

  if (requiredSelectionCount > 0 && groupCount == 1) {
    const auto& group = localizedEqualFaultProbabilityGroups.front();
    if (requiredSelectionCount == group.size()) {
      selectedVariableLocations = group;
    } else {
      selectedVariableLocations = SampleUniformLocations(group, requiredSelectionCount);
    }
  } else if (requiredSelectionCount > 0 && groupCount > 1) {
    const auto& groupLogMasses =
        (sampleFaults ? localizedFaultLocationSamplingState.faultGroupLogMasses
                      : localizedFaultLocationSamplingState.nonFaultGroupLogMasses);
    const auto& suffixLogMasses =
        (sampleFaults ? localizedFaultLocationSamplingState.faultSuffixLogMasses
                      : localizedFaultLocationSamplingState.nonFaultSuffixLogMasses);
    const std::size_t preparedDepth =
        (sampleFaults ? localizedFaultLocationSamplingState.preparedFaultDepth
                      : localizedFaultLocationSamplingState.preparedNonFaultDepth);
    if (preparedDepth < requiredSelectionCount) {
      throw std::runtime_error(
          "LocalizationBase::SampleFaultLocations: fixed-count sampling tables were not prepared to the requested "
          "depth.");
    }

    std::size_t remainingSelectionCount = requiredSelectionCount;
    const double negativeInfinity = -std::numeric_limits<double>::infinity();
    const auto IsNegativeInfinity = [](double value) {
      return std::bit_cast<std::uint64_t>(value) == NEGATIVE_INFINITY_BITS;
    };
    for (std::size_t groupIndex = 0; groupIndex < groupCount; ++groupIndex) {
      const auto& group = localizedEqualFaultProbabilityGroups[groupIndex];
      const auto& groupMasses = groupLogMasses[groupIndex];
      const auto& followingSuffix = suffixLogMasses[groupIndex];
      const std::size_t maximumGroupSelection = std::min(group.size(), remainingSelectionCount);

      std::vector<std::size_t> candidateCounts;
      std::vector<double> candidateLogMasses;
      double maximumLogMass = negativeInfinity;
      for (std::size_t groupSelection = 0; groupSelection <= maximumGroupSelection; ++groupSelection) {
        const double followingMass = followingSuffix[remainingSelectionCount - groupSelection];
        if (IsNegativeInfinity(followingMass)) {
          continue;
        }
        const double candidateLogMass = groupMasses[groupSelection] + followingMass;
        candidateCounts.push_back(groupSelection);
        candidateLogMasses.push_back(candidateLogMass);
        maximumLogMass = std::max(maximumLogMass, candidateLogMass);
      }

      if (candidateCounts.empty()) {
        throw std::runtime_error(
            "LocalizationBase::SampleFaultLocations: no feasible group allocation exists for the requested fault "
            "count.");
      }

      std::vector<double> candidateWeights(candidateLogMasses.size());
      for (std::size_t candidateIndex = 0; candidateIndex < candidateLogMasses.size(); ++candidateIndex) {
        candidateWeights[candidateIndex] = std::exp(candidateLogMasses[candidateIndex] - maximumLogMass);
      }

      const auto [sampledCounts, sampledCountWeights] = Sample(candidateCounts, 1, true, candidateWeights, false);
      (void)(sampledCountWeights);
      const std::size_t groupSelection = sampledCounts.front();
      if (groupSelection == group.size()) {
        selectedVariableLocations.insert(selectedVariableLocations.end(), group.begin(), group.end());
      } else if (groupSelection > 0) {
        const auto sampledGroupLocations = SampleUniformLocations(group, groupSelection);
        selectedVariableLocations.insert(
            selectedVariableLocations.end(), sampledGroupLocations.begin(), sampledGroupLocations.end());
      }
      remainingSelectionCount -= groupSelection;
    }

    if (remainingSelectionCount != 0) {
      throw std::runtime_error(
          "LocalizationBase::SampleFaultLocations: sampled group counts do not sum to the requested variable count.");
    }
  }

  std::vector<std::size_t> sampledLocations;
  sampledLocations.reserve(sampledFaultCount);
  if (sampleFaults) {
    sampledLocations.insert(
        sampledLocations.end(), localizedAlwaysFaultLocations.begin(), localizedAlwaysFaultLocations.end());
    sampledLocations.insert(sampledLocations.end(), selectedVariableLocations.begin(), selectedVariableLocations.end());
  } else {
    std::vector<bool> selectedNonFaultLocations(locationCount, false);
    for (const std::size_t locationIndex : selectedVariableLocations) {
      selectedNonFaultLocations[locationIndex] = true;
    }
    for (std::size_t locationIndex = 0; locationIndex < locationCount; ++locationIndex) {
      if (encodedLocalizedFaultProbabilities[locationIndex] == 0.0 || selectedNonFaultLocations[locationIndex]) {
        continue;
      }
      sampledLocations.push_back(locationIndex);
    }
  }

  std::sort(sampledLocations.begin(), sampledLocations.end());
  if (sampledLocations.size() != sampledFaultCount ||
      std::adjacent_find(sampledLocations.begin(), sampledLocations.end()) != sampledLocations.end()) {
    throw std::runtime_error(
        "LocalizationBase::SampleFaultLocations: sampled locations are not a unique set of the requested size.");
  }
  return sampledLocations;
}

bool LocalizationBase::LoadLocalizedFaultLocationSamplingCache(
    const std::filesystem::path& cacheFile,
    LocalizedFaultLocationSamplingState& state) const {
  const std::size_t groupCount = localizedEqualFaultProbabilityGroups.size();
  const std::size_t variableLocationCount =
      encodedLocalizedInfo.size() - localizedAlwaysFaultCount - localizedAlwaysNonFaultCount;

  try {
    std::ifstream file(cacheFile, std::ios::binary);
    if (!file.is_open() || ReadBinaryPod<std::uint64_t>(file, cacheFile) != encodedLocalizedInfo.size() ||
        ReadBinaryPod<std::uint64_t>(file, cacheFile) != localizedAlwaysFaultCount ||
        ReadBinaryPod<std::uint64_t>(file, cacheFile) != localizedAlwaysNonFaultCount ||
        ReadBinaryPod<std::uint64_t>(file, cacheFile) != groupCount) {
      return false;
    }

    for (std::size_t groupIndex = 0; groupIndex < groupCount; ++groupIndex) {
      if (ReadBinaryPod<std::uint64_t>(file, cacheFile) != localizedEqualFaultProbabilityGroups[groupIndex].size() ||
          ReadBinaryPod<std::int64_t>(file, cacheFile) != localizedGroupFaultProbabilityLanes[groupIndex]) {
        return false;
      }
    }

    LocalizedFaultLocationSamplingState loadedState;
    loadedState.preparedFaultDepth = ReadBinaryPod<std::uint64_t>(file, cacheFile);
    loadedState.preparedNonFaultDepth = ReadBinaryPod<std::uint64_t>(file, cacheFile);
    if (loadedState.preparedFaultDepth > variableLocationCount ||
        loadedState.preparedNonFaultDepth > variableLocationCount) {
      return false;
    }

    const auto ReadMatrix = [&](std::vector<std::vector<double>>& matrix, std::size_t depth, bool groupMassMatrix) {
      const std::uint64_t rowCount = ReadBinaryPod<std::uint64_t>(file, cacheFile);
      if (rowCount != groupCount) {
        throw std::runtime_error("Localized fault-location sampling cache has an invalid row count.");
      }
      matrix.resize(groupCount);
      for (std::size_t row = 0; row < groupCount; ++row) {
        const std::size_t expectedColumnCount =
            (groupMassMatrix ? std::min(localizedEqualFaultProbabilityGroups[row].size(), depth) + 1 : depth + 1);
        const std::uint64_t columnCount = ReadBinaryPod<std::uint64_t>(file, cacheFile);
        if (columnCount != expectedColumnCount) {
          throw std::runtime_error("Localized fault-location sampling cache has an invalid column count.");
        }
        matrix[row].resize(expectedColumnCount);
        for (double& value : matrix[row]) {
          value = ReadBinaryPod<double>(file, cacheFile);
          if (!IsFiniteDistributionDouble(value) && std::bit_cast<std::uint64_t>(value) != NEGATIVE_INFINITY_BITS) {
            throw std::runtime_error("Localized fault-location sampling cache contains an invalid log mass.");
          }
        }
      }
    };

    ReadMatrix(loadedState.faultGroupLogMasses, loadedState.preparedFaultDepth, true);
    ReadMatrix(loadedState.nonFaultGroupLogMasses, loadedState.preparedNonFaultDepth, true);
    ReadMatrix(loadedState.faultSuffixLogMasses, loadedState.preparedFaultDepth, false);
    ReadMatrix(loadedState.nonFaultSuffixLogMasses, loadedState.preparedNonFaultDepth, false);

    if (file.peek() != std::ifstream::traits_type::eof()) {
      return false;
    }
    state = std::move(loadedState);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

void LocalizationBase::SaveLocalizedFaultLocationSamplingCache(
    const std::filesystem::path& cacheFile,
    const LocalizedFaultLocationSamplingState& state) const {
  if (localizedEqualFaultProbabilityGroups.size() <= 1) {
    return;
  }

  WriteFileAtomically(cacheFile, [&](std::ostream& file) {
    WriteBinaryPod(file, static_cast<std::uint64_t>(encodedLocalizedInfo.size()));
    WriteBinaryPod(file, static_cast<std::uint64_t>(localizedAlwaysFaultCount));
    WriteBinaryPod(file, static_cast<std::uint64_t>(localizedAlwaysNonFaultCount));
    WriteBinaryPod(file, static_cast<std::uint64_t>(localizedEqualFaultProbabilityGroups.size()));
    for (std::size_t groupIndex = 0; groupIndex < localizedEqualFaultProbabilityGroups.size(); ++groupIndex) {
      WriteBinaryPod(file, static_cast<std::uint64_t>(localizedEqualFaultProbabilityGroups[groupIndex].size()));
      WriteBinaryPod(file, localizedGroupFaultProbabilityLanes[groupIndex]);
    }
    WriteBinaryPod(file, static_cast<std::uint64_t>(state.preparedFaultDepth));
    WriteBinaryPod(file, static_cast<std::uint64_t>(state.preparedNonFaultDepth));

    const auto WriteMatrix = [&](const std::vector<std::vector<double>>& matrix) {
      WriteBinaryPod(file, static_cast<std::uint64_t>(matrix.size()));
      for (const auto& row : matrix) {
        WriteBinaryPod(file, static_cast<std::uint64_t>(row.size()));
        for (const double value : row) {
          WriteBinaryPod(file, value);
        }
      }
    };
    WriteMatrix(state.faultGroupLogMasses);
    WriteMatrix(state.nonFaultGroupLogMasses);
    WriteMatrix(state.faultSuffixLogMasses);
    WriteMatrix(state.nonFaultSuffixLogMasses);
  });
}

std::pair<SampledFaultConfiguration, double> LocalizationBase::SampleCircuit() const {
  if (Verbose()) {
    std::cout << "\nSampling Circuit Locations:\n"
              << "\tFault Count: " << faultCount << "\n"
              << "\tNumber of Fault Locations: " << encodedLocalizedInfo.size() << "\n";
  }

  const std::size_t numLocations = encodedLocalizedInfo.size();
  if (faultCount > numLocations) {
    throw std::invalid_argument(
        "LocalizationBase::SampleCircuit: faultCount " + std::to_string(faultCount) +
        " exceeds available fault locations (" + std::to_string(numLocations) +
        "). The fault-count schedule is inconsistent with the current encoded circuit.");
  }

  const std::vector<std::size_t> sampledLocationIndices = SampleFaultLocations(faultCount);

  if (sampledLocationIndices.empty()) {
    return {{}, 1.0};
  }

  if (Verbose()) {
    std::cout << "\nSampled Fault Locations: \n";
    for (std::size_t i = 0; i < sampledLocationIndices.size(); i++) {
      const std::size_t sampledIdx = sampledLocationIndices[i];
      const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[sampledIdx];
      const auto& [cycleIndex, operation, qubits] = circuitLocation;
      (void)(channelIndex);
      std::cout << "\t" << cycleIndex << " " << operation << " [";
      for (const auto& qubit : qubits) {
        std::cout << "(";
        for (const auto& cord : qubit) {
          std::cout << cord << ", ";
        }
        std::cout << "), ";
      }
      std::cout << "] " << encodedLocalizedFaultProbabilities[sampledIdx] << "\n";
    }
    std::cout << "Sampled Fault Operation: \n";
  }

  SampledFaultConfiguration faultConfiguration;
  double sampleWeight = 1.0;

  ////////////////////////////////////////////////////////////
  /// @brief Per-thread random stream shared by categorical operation draws across calls.
  ////////////////////////////////////////////////////////////
  thread_local std::mt19937 operationSamplingRng(std::random_device{}());
  std::discrete_distribution<std::size_t> operationSampler;

  for (std::size_t i = 0; i < sampledLocationIndices.size(); i++) {
    const std::size_t locationIndex = sampledLocationIndices[i];
    const auto& location = samplingLocations.at(locationIndex);
    const auto& samplingData = operationSamplingData[location.samplerIndex];
    if (samplingData.operations.empty()) {
      throw std::invalid_argument("Data cannot be empty.");
    }
    const std::size_t operationIndex = operationSampler(operationSamplingRng, samplingData.parameters);
    const auto& noiseOperation = samplingData.operations[operationIndex];
    const double sampleProbability = samplingData.probabilities[operationIndex];

    sampleWeight *= samplingData.importanceWeights[operationIndex];
    if (Verbose()) {
      std::cout << "\t" << std::scientific << noiseOperation << " : " << sampleProbability << " : " << std::fixed
                << sampleWeight << "\n";
    }
    auto& cycleFaultConfiguration = faultConfiguration[location.cycleIndex];
    auto& cycleFaults =
        ((location.placement == NoisePlacement::BEFORE) ? cycleFaultConfiguration.first
                                                        : cycleFaultConfiguration.second);
    cycleFaults.first.push_back(locationIndex);
    cycleFaults.second.push_back(samplingData.operationLabels[operationIndex]);
  }
  return {faultConfiguration, sampleWeight};
}

std::string LocalizationBase::GetLocalizationIdentifier(bool filesystemSafe) const {
  if (!filesystemSafe) {
    return localizationIdentifier;
  }
  return SanitizeFilenameToken(localizationIdentifier);
}

std::vector<std::pair<std::size_t, double>> LocalizationBase::CalculateFaultDistribution(
    const Noise& noise,
    double noiseParameter) const {
  if (encodedLocalizedInfo.empty()) {
    return {{0, 1.0}};
  }

  std::vector<double> weights(encodedLocalizedInfo.size());
  bool equalFaultProbabilities = true;
  std::unordered_map<uint8_t, std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>>>
      faultProbabilities;
  std::int64_t firstFaultProbabilityLane = 0;
  std::size_t index = 0;
  for (const auto& [circuitLocation, channelIndex] : encodedLocalizedInfo) {
    const auto configuredPhysicalMetricValue = encodedLocalizedMultipliers[index];
    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }
    const double effectivePhysicalMetricValue =
        (relativePhysicalMetricValues ? (configuredPhysicalMetricValue * noiseParameter)
                                      : configuredPhysicalMetricValue);
    const std::int64_t effectivePhysicalMetricLane = QuantizeDouble(effectivePhysicalMetricValue);
    const std::size_t channelQubitArity = numQubits;
    if (!faultProbabilities.contains(channelIndex) || !faultProbabilities[channelIndex].contains(numQubits) ||
        !faultProbabilities[channelIndex][numQubits].contains(effectivePhysicalMetricLane)) {
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity = channel().ResolveChannelInfidelity(
          effectivePhysicalMetricValue, channelQubitArity, noise.GetPhysicalMetric());
      const auto& samplingDistribution = channel().GetSamplingDistribution(
          channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
      double faultProbability = 1.0;
      if (samplingDistribution.contains("I")) {
        faultProbability -= samplingDistribution.at("I");
      }
      if (!IsFiniteDistributionDouble(faultProbability) || faultProbability < -FAULT_PROBABILITY_ROUNDING_TOLERANCE ||
          faultProbability > 1.0 + FAULT_PROBABILITY_ROUNDING_TOLERANCE) {
        throw std::runtime_error(
            "LocalizationBase::CalculateFaultDistribution: resolved fault probability is outside [0, 1].");
      }
      faultProbability = std::clamp(faultProbability, 0.0, 1.0);
      const std::int64_t faultProbabilityLane = QuantizeDouble(faultProbability);
      faultProbabilities[channelIndex][numQubits][effectivePhysicalMetricLane] =
          std::clamp(RepresentativeDouble(faultProbabilityLane), 0.0, 1.0);
    }
    const double faultProbability = faultProbabilities.at(channelIndex).at(numQubits).at(effectivePhysicalMetricLane);
    weights[index] = faultProbability;
    const std::int64_t faultProbabilityLane = QuantizeDouble(faultProbability);
    if (index == 0) {
      firstFaultProbabilityLane = faultProbabilityLane;
    } else if (faultProbabilityLane != firstFaultProbabilityLane) {
      equalFaultProbabilities = false;
    }
    ++index;
  }

  std::vector<double> faultDistribution;
  if (equalFaultProbabilities) {
    if (weights[0] == 0.0 || weights[0] == 1.0) {
      faultDistribution.assign(weights.size() + 1, 0.0);
      faultDistribution[(weights[0] == 0.0) ? 0 : weights.size()] = 1.0;
    } else {
      faultDistribution = BinomialPMF(weights.size(), weights[0]);
    }
  } else {
    faultDistribution = PoissonBinomialPMF(weights);
  }

  std::vector<std::size_t> faultCounts(faultDistribution.size());
  std::iota(faultCounts.begin(), faultCounts.end(), std::size_t{0});
  std::sort(std::execution::par_unseq, faultCounts.begin(), faultCounts.end(), [&](std::size_t i, std::size_t j) {
    if (faultDistribution[i] > faultDistribution[j]) {
      return true;
    } else if (faultDistribution[i] == faultDistribution[j]) {
      return i < j;
    } else {
      return false;
    }
  });

  std::vector<std::pair<std::size_t, double>> sortedFaultDistribution;
  for (const std::size_t faultCount : faultCounts) {
    sortedFaultDistribution.emplace_back(faultCount, faultDistribution[faultCount]);
  }

  return sortedFaultDistribution;
}

std::vector<std::pair<std::size_t, double>> LocalizationBase::GetFaultDistribution(
    const std::string& circuitIdentifier,
    const Noise& noise,
    const Encoding& encoding,
    double noiseParameter) const {
  std::filesystem::path dir = GetLocalizationDir() / GetLocalizationIdentifier(true) /
      noise.GetNoiseCacheIdentifier(true) / noise.GetPhysicalMetric(true) / encoding().GetEncodingIdentifier(true) /
      SanitizeFilenameToken(circuitIdentifier);
  std::filesystem::create_directories(dir);
  if (ShouldInvalidateCache() || ShouldInvalidateDataCache("Localization", GetLocalizationIdentifier(false))) {
    ClearCachePath(dir);
    std::filesystem::create_directories(dir);
  }

  std::map<std::string, std::size_t> locationCounts;
  for (std::size_t index = 0; index < encodedLocalizedInfo.size(); ++index) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[index];
    const bool twoQubit =
        (circuitLocation.qubits.size() == 2 && useTwoQubitChannels &&
         TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType));
    const std::string locationKey = noise.GetChannel(channelIndex)().GetChannelIdentifier(true) +
        (twoQubit ? "/2/" : "/1/") + std::to_string(std::bit_cast<std::uint64_t>(encodedLocalizedMultipliers[index]));
    ++locationCounts[locationKey];
  }
  std::uint64_t fingerprint = HashFnv1a64(relativePhysicalMetricValues ? "relative" : "absolute");
  for (const auto& [location, count] : locationCounts) {
    fingerprint = HashFnv1a64(location + "x" + std::to_string(count) + ";", fingerprint);
  }
  std::ostringstream fingerprintText;
  fingerprintText << std::hex << std::setw(16) << std::setfill('0') << fingerprint;
  const std::string stem = "FaultDistribution_" + fingerprintText.str() + "_" + ToScientificString(noiseParameter);
  std::string filename = (dir / (stem + ".bin")).string();

  std::vector<std::pair<std::size_t, double>> faultDistribution;
  bool loaded = false;
  if (std::filesystem::exists(filename)) {
    try {
      faultDistribution = LoadFaultDistribution(filename);
      loaded = true;
    } catch (const std::runtime_error& error) {
      if (Verbose()) {
        std::osyncstream(std::cerr) << "Recomputing the fault distribution because " << error.what() << " | "
                                    << filename << '\n';
      }
    }
  }

  if (!loaded) {
    faultDistribution = CalculateFaultDistribution(noise, noiseParameter);

    SaveFaultDistribution(filename, faultDistribution);

    if (Verbose()) {
      std::cout << "Fault Distribution :\n"
                << noise.GetPhysicalMetric() << " " << std::scientific << noiseParameter << " :";
      int counter = 0;
      for (std::size_t i = 0; i < faultDistribution.size(); i++) {
        if (faultDistribution[i].second != 0) {
          if (counter % FAULT_DISTRIBUTION_ENTRIES_PER_LINE == 0) {
            std::cout << "\n";
          }
          std::cout << "\t" << std::fixed << faultDistribution[i].first << std::scientific << " : "
                    << faultDistribution[i].second;
          counter++;
        }
      }
      std::cout << "\n\n";
      std::this_thread::sleep_for(std::chrono::seconds(FAULT_DISTRIBUTION_DISPLAY_PAUSE_SECONDS));
    }
  }

  return faultDistribution;
}

std::vector<double> LocalizationBase::CalculateNoiseParameters(
    const Noise& noise,
    const Encoding& encoding,
    double minimumRejectionAcceptance) const {
  return CalculateNoiseParameterCoverage(
      noise, encoding, minimumRejectionAcceptance, noise.GetChannelInfidelityRange());
}

bool LocalizationBase::IsStrengthReachable(const Noise& noise, double parameter) const {
  try {
    std::set<std::tuple<uint8_t, std::size_t, std::int64_t>> checked;
    for (std::size_t index = 0; index < encodedLocalizedInfo.size(); ++index) {
      const auto& [location, channelIndex] = encodedLocalizedInfo[index];
      const std::size_t arity =
          ((location.qubits.size() == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(location.operationType))
               ? 2
               : 1);
      const double value = encodedLocalizedMultipliers[index] * parameter;
      if (!checked.emplace(channelIndex, arity, QuantizeDouble(value)).second) {
        continue;
      }
      const auto& channel = noise.GetChannel(channelIndex);
      const double infidelity = channel().ResolveChannelInfidelity(value, arity, noise.GetPhysicalMetric());
      (void)channel().GetPauliTransferMatrix(infidelity, arity);
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

double LocalizationBase::GetMaximumReachableStrength(const Noise& noise, double reachable, double unreachable) const {
  for (std::size_t iteration = 0; iteration < STRENGTH_BISECTION_STEPS && unreachable > reachable; ++iteration) {
    const double midpoint = 0.5 * (reachable + unreachable);
    (IsStrengthReachable(noise, midpoint) ? reachable : unreachable) = midpoint;
  }
  return reachable;
}

std::pair<double, double> LocalizationBase::GetReferenceSearchRange(const Noise& noise) const {
  const auto [requestedLower, requestedUpper, resolution] = noise.GetChannelInfidelityRange();
  (void)resolution;
  double upper = std::max(1.0, requestedUpper);
  for (const double multiplier : encodedLocalizedMultipliers) {
    if (multiplier > 0.0) {
      upper = std::min(upper, 1.0 / multiplier);
    }
  }
  const auto IsValid = [&](double parameter) { return IsStrengthReachable(noise, parameter); };
  if (!IsValid(requestedUpper)) {
    throw std::runtime_error("LocalizationBase::GetReferenceSearchRange: requested upper strength is invalid.");
  }
  if (!IsValid(upper)) {
    upper = GetMaximumReachableStrength(noise, requestedUpper, upper);
  }
  double lower =
      std::min((requestedLower > 0.0) ? requestedLower : REFERENCE_SEARCH_LOWER_BOUND, REFERENCE_SEARCH_LOWER_BOUND);
  while (!IsValid(lower) && lower < requestedUpper) {
    lower = std::min(requestedUpper, lower * REFERENCE_SEARCH_LOWER_BOUND_STEP);
  }
  return {lower, std::max(requestedUpper, upper)};
}

std::vector<double> LocalizationBase::CalculateNoiseParameterCoverage(
    const Noise& noise,
    const Encoding& encoding,
    double minimumRejectionAcceptance,
    const std::tuple<double, double, std::size_t>& constructionRange) const {
  if (noise.GetChannelCount() == 0) {
    throw std::runtime_error("LocalizationBase::CalculateNoiseParameters: no channels configured.");
  }
  if (encodedLocalizedInfo.size() != encodedLocalizedMultipliers.size()) {
    throw std::runtime_error(
        "LocalizationBase::CalculateNoiseParameters: localized schedule and multiplier sizes differ.");
  }
  if (minimumRejectionAcceptance <= 0.0 || minimumRejectionAcceptance > 1.0) {
    throw std::invalid_argument(
        "LocalizationBase::CalculateNoiseParameters: minimum rejection acceptance must be in (0, 1].");
  }

  const auto [requestedLowerBound, requestedUpperBound, configuredResolution] = constructionRange;
  coveredRanges.clear();

  if (!relativePhysicalMetricValues || encodedLocalizedInfo.empty()) {
    coveredRanges[QuantizeDouble(requestedLowerBound)] = {requestedLowerBound, requestedUpperBound, 1.0, 0, 0};
    return {requestedLowerBound};
  }

  std::map<std::tuple<uint8_t, std::size_t, std::int64_t>, std::size_t> groupIndexBySignature;
  std::vector<std::tuple<uint8_t, std::size_t, std::int64_t, std::size_t>> localizedGroups;
  for (std::size_t index = 0; index < encodedLocalizedInfo.size(); ++index) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[index];
    const std::size_t channelQubitArity =
        ((circuitLocation.qubits.size() == 2 && useTwoQubitChannels &&
          TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType))
             ? 2
             : 1);
    const std::int64_t multiplierLane = QuantizeDouble(encodedLocalizedMultipliers[index]);
    const auto signature = std::make_tuple(channelIndex, channelQubitArity, multiplierLane);
    const auto groupIt = groupIndexBySignature.find(signature);
    if (groupIt == groupIndexBySignature.end()) {
      groupIndexBySignature[signature] = localizedGroups.size();
      localizedGroups.emplace_back(channelIndex, channelQubitArity, multiplierLane, 1);
    } else {
      ++std::get<3>(localizedGroups[groupIt->second]);
    }
  }

  std::size_t minimumSignificantFaultCount = 1;
  // Reference planning has no selected decoder guarantee. Retain the weakest
  // advertised distance here; sector-specific promotion is certified in Experiment.
  const auto& correctionCapacities = encoding().GetCodeDistances();
  if (!correctionCapacities.empty()) {
    std::size_t correctionCapacity = std::numeric_limits<std::size_t>::max();
    for (const auto& [errorType, distance] : correctionCapacities) {
      (void)errorType;
      if (distance > 0) {
        correctionCapacity = std::min(correctionCapacity, static_cast<std::size_t>((distance - 1U) / 2U));
      }
    }
    if (correctionCapacity != std::numeric_limits<std::size_t>::max()) {
      minimumSignificantFaultCount = correctionCapacity + 1;
    }
  }

  const double negativeInfinity = -std::numeric_limits<double>::infinity();
  const auto LogAdd = [negativeInfinity](double left, double right) {
    if (left == negativeInfinity) {
      return right;
    }
    if (right == negativeInfinity) {
      return left;
    }
    const double maximum = std::max(left, right);
    return maximum + std::log(std::exp(left - maximum) + std::exp(right - maximum));
  };

  std::map<
      std::int64_t,
      std::tuple<std::vector<std::unordered_map<std::string, double>>, std::vector<double>, std::size_t, bool, bool>>
      parameterData;
  const auto EvaluateParameter = [&](double parameter, const auto& GetChannel) {
    std::vector<std::unordered_map<std::string, double>> distributions;
    distributions.reserve(localizedGroups.size());
    std::vector<double> faultProbabilities;
    faultProbabilities.reserve(encodedLocalizedInfo.size());
    bool valid = true;
    try {
      for (const auto& [channelIndex, channelQubitArity, multiplierLane, multiplicity] : localizedGroups) {
        const double effectivePhysicalMetricValue = RepresentativeDouble(multiplierLane) * parameter;
        const auto& channel = GetChannel(channelIndex);
        const double channelInfidelity = channel().ResolveChannelInfidelity(
            effectivePhysicalMetricValue, channelQubitArity, noise.GetPhysicalMetric());
        const auto& samplingDistribution = channel().GetSamplingDistribution(
            channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
        distributions.push_back(samplingDistribution);

        const auto identityIt = samplingDistribution.find("I");
        const double identityProbability = ((identityIt == samplingDistribution.end()) ? 0.0 : identityIt->second);
        const double faultProbability = std::clamp(1.0 - identityProbability, 0.0, 1.0);
        faultProbabilities.insert(faultProbabilities.end(), multiplicity, faultProbability);
      }
    } catch (const std::exception&) {
      valid = false;
    }

    std::size_t significantFaultCount = 0;
    bool hasSignificantFaultCount = false;
    if (valid && minimumSignificantFaultCount <= faultProbabilities.size()) {
      const double meanFaultCount = std::accumulate(faultProbabilities.begin(), faultProbabilities.end(), 0.0);
      const std::size_t maximumModeCandidate = std::min(
          faultProbabilities.size(),
          std::max(minimumSignificantFaultCount, static_cast<std::size_t>(std::ceil(meanFaultCount))));
      std::vector<double> logFaultProbabilities(maximumModeCandidate + 1, negativeInfinity);
      logFaultProbabilities[0] = 0.0;
      std::size_t processedLocations = 0;
      for (const double faultProbability : faultProbabilities) {
        const double logFault = ((faultProbability == 0.0) ? negativeInfinity : std::log(faultProbability));
        const double logIdentity = ((faultProbability == 1.0) ? negativeInfinity : std::log1p(-faultProbability));
        const std::size_t maximumUpdatedCount = std::min(processedLocations + 1, maximumModeCandidate);
        for (std::size_t faultCount = maximumUpdatedCount; faultCount > 0; --faultCount) {
          logFaultProbabilities[faultCount] =
              LogAdd(logFaultProbabilities[faultCount] + logIdentity, logFaultProbabilities[faultCount - 1] + logFault);
        }
        logFaultProbabilities[0] += logIdentity;
        ++processedLocations;
      }

      double bestLogProbability = negativeInfinity;
      for (std::size_t faultCount = minimumSignificantFaultCount; faultCount <= maximumModeCandidate; ++faultCount) {
        if (logFaultProbabilities[faultCount] > bestLogProbability) {
          bestLogProbability = logFaultProbabilities[faultCount];
          significantFaultCount = faultCount;
          hasSignificantFaultCount = std::isfinite(bestLogProbability);
        }
      }
    }

    return std::make_tuple(
        std::move(distributions),
        std::move(faultProbabilities),
        significantFaultCount,
        valid,
        hasSignificantFaultCount);
  };

  const auto ResolveParameter = [&](double parameter) -> const std::tuple<
                                                          std::vector<std::unordered_map<std::string, double>>,
                                                          std::vector<double>,
                                                          std::size_t,
                                                          bool,
                                                          bool>& {
    const std::int64_t parameterLane = QuantizeDouble(parameter);
    const auto cachedIt = parameterData.find(parameterLane);
    if (cachedIt != parameterData.end()) {
      return cachedIt->second;
    }

    auto [insertedIt, inserted] = parameterData.emplace(
        parameterLane, EvaluateParameter(parameter, [&](std::size_t channelIndex) -> const Channel& {
          return noise.GetChannel(channelIndex);
        }));
    (void)inserted;
    return insertedIt->second;
  };

  const auto SignificantFaultCount = [&](double targetParameter) {
    const auto& targetData = ResolveParameter(targetParameter);
    return std::get<4>(targetData) ? std::get<2>(targetData) : std::size_t{0};
  };

  auto [referenceLowerBound, referenceUpperBound] = GetReferenceSearchRange(noise);

  if (localizedGroups.size() == 1) {
    const auto& [channelIndex, channelQubitArity, multiplierLane, multiplicity] = localizedGroups.front();
    (void)multiplierLane;
    (void)multiplicity;
    const auto& channel = noise.GetChannel(channelIndex);
    if (noise.GetDecompositionApproximationTolerance() == 0.0 &&
        channel().HasParameterIndependentConditionalDistribution(channelQubitArity)) {
      while (!std::get<3>(ResolveParameter(referenceUpperBound)) && referenceUpperBound > requestedUpperBound) {
        referenceUpperBound = std::max(requestedUpperBound, referenceUpperBound / 2.0);
      }
      const double referenceParameter = std::sqrt(referenceLowerBound * referenceUpperBound);
      if (std::get<3>(ResolveParameter(referenceParameter))) {
        coveredRanges[QuantizeDouble(referenceParameter)] = {
            referenceLowerBound,
            referenceUpperBound,
            1.0,
            SignificantFaultCount(referenceLowerBound),
            SignificantFaultCount(referenceUpperBound)};
        return {referenceParameter};
      }
    }
  }

  const auto HaveEqualFixedCountDistribution = [&](const auto& referenceData, const auto& targetData) {
    const auto& referenceDistributions = std::get<0>(referenceData);
    const auto& targetDistributions = std::get<0>(targetData);
    bool haveCommonOddsRatio = false;
    double commonOddsRatio = 0.0;

    for (std::size_t groupIndex = 0; groupIndex < localizedGroups.size(); ++groupIndex) {
      const auto& referenceDistribution = referenceDistributions[groupIndex];
      const auto& targetDistribution = targetDistributions[groupIndex];
      const double referenceIdentity = (referenceDistribution.contains("I") ? referenceDistribution.at("I") : 0.0);
      const double targetIdentity = (targetDistribution.contains("I") ? targetDistribution.at("I") : 0.0);
      const double referenceFaultProbability = 1.0 - referenceIdentity;
      const double targetFaultProbability = 1.0 - targetIdentity;
      if (referenceIdentity <= 0.0 || targetIdentity <= 0.0 || referenceFaultProbability <= 0.0 ||
          targetFaultProbability <= 0.0) {
        return false;
      }

      for (const auto& [operation, referenceProbability] : referenceDistribution) {
        if (operation == "I") {
          continue;
        }
        const auto targetIt = targetDistribution.find(operation);
        if (targetIt == targetDistribution.end()) {
          return false;
        }
        const double referenceConditionalProbability = referenceProbability / referenceFaultProbability;
        const double targetConditionalProbability = targetIt->second / targetFaultProbability;
        const double allowedDifference = std::max(
            CONDITIONAL_RATIO_ABSOLUTE_TOLERANCE,
            CONDITIONAL_RATIO_RELATIVE_TOLERANCE *
                std::max(std::abs(referenceConditionalProbability), std::abs(targetConditionalProbability)));
        if (std::abs(referenceConditionalProbability - targetConditionalProbability) > allowedDifference) {
          return false;
        }
      }
      for (const auto& [operation, targetProbability] : targetDistribution) {
        if (operation != "I" && targetProbability > 0.0 && !referenceDistribution.contains(operation)) {
          return false;
        }
      }

      const double referenceOdds = referenceFaultProbability / referenceIdentity;
      const double targetOdds = targetFaultProbability / targetIdentity;
      const double oddsRatio = targetOdds / referenceOdds;
      if (!haveCommonOddsRatio) {
        commonOddsRatio = oddsRatio;
        haveCommonOddsRatio = true;
      } else {
        const double allowedDifference = std::max(
            CONDITIONAL_RATIO_ABSOLUTE_TOLERANCE,
            CONDITIONAL_RATIO_RELATIVE_TOLERANCE * std::max(std::abs(commonOddsRatio), std::abs(oddsRatio)));
        if (std::abs(oddsRatio - commonOddsRatio) > allowedDifference) {
          return false;
        }
      }
    }

    return true;
  };

  std::map<std::pair<std::int64_t, std::size_t>, double> logFaultCountProbabilityCache;
  const auto CalculateLogFaultCountProbability = [&](double parameter, std::size_t requestedFaultCount) {
    const auto cacheKey = std::make_pair(QuantizeDouble(parameter), requestedFaultCount);
    const auto cachedIt = logFaultCountProbabilityCache.find(cacheKey);
    if (cachedIt != logFaultCountProbabilityCache.end()) {
      return cachedIt->second;
    }

    const auto& parameterEntry = ResolveParameter(parameter);
    const auto& faultProbabilities = std::get<1>(parameterEntry);
    if (!std::get<3>(parameterEntry) || requestedFaultCount > faultProbabilities.size()) {
      logFaultCountProbabilityCache[cacheKey] = negativeInfinity;
      return negativeInfinity;
    }

    std::vector<double> logProbabilities(requestedFaultCount + 1, negativeInfinity);
    logProbabilities[0] = 0.0;
    std::size_t processedLocations = 0;
    for (const double faultProbability : faultProbabilities) {
      const double logFault = ((faultProbability == 0.0) ? negativeInfinity : std::log(faultProbability));
      const double logIdentity = ((faultProbability == 1.0) ? negativeInfinity : std::log1p(-faultProbability));
      const std::size_t maximumUpdatedCount = std::min(processedLocations + 1, requestedFaultCount);
      for (std::size_t faultCount = maximumUpdatedCount; faultCount > 0; --faultCount) {
        logProbabilities[faultCount] =
            LogAdd(logProbabilities[faultCount] + logIdentity, logProbabilities[faultCount - 1] + logFault);
      }
      logProbabilities[0] += logIdentity;
      ++processedLocations;
    }

    logFaultCountProbabilityCache[cacheKey] = logProbabilities[requestedFaultCount];
    return logProbabilities[requestedFaultCount];
  };

  std::map<std::pair<std::int64_t, std::int64_t>, double> logEnvelopeCache;
  const auto CalculateLogEnvelope = [&](double referenceParameter, double targetParameter) {
    const auto cacheKey = std::make_pair(QuantizeDouble(referenceParameter), QuantizeDouble(targetParameter));
    const auto cachedIt = logEnvelopeCache.find(cacheKey);
    if (cachedIt != logEnvelopeCache.end()) {
      return cachedIt->second;
    }
    if (cacheKey.first == cacheKey.second) {
      logEnvelopeCache[cacheKey] = 0.0;
      return 0.0;
    }

    const auto& referenceData = ResolveParameter(referenceParameter);
    const auto& targetData = ResolveParameter(targetParameter);
    if (!std::get<3>(targetData)) {
      logEnvelopeCache[cacheKey] = std::numeric_limits<double>::infinity();
      return std::numeric_limits<double>::infinity();
    }
    if (!std::get<4>(targetData)) {
      logEnvelopeCache[cacheKey] = 0.0;
      return 0.0;
    }
    if (!std::get<3>(referenceData)) {
      logEnvelopeCache[cacheKey] = std::numeric_limits<double>::infinity();
      return std::numeric_limits<double>::infinity();
    }
    if (HaveEqualFixedCountDistribution(referenceData, targetData)) {
      logEnvelopeCache[cacheKey] = 0.0;
      return 0.0;
    }

    const std::size_t targetFaultCount = std::get<2>(targetData);
    const double referenceLogFaultCountProbability =
        CalculateLogFaultCountProbability(referenceParameter, targetFaultCount);
    const double targetLogFaultCountProbability = CalculateLogFaultCountProbability(targetParameter, targetFaultCount);
    if (!std::isfinite(referenceLogFaultCountProbability) || !std::isfinite(targetLogFaultCountProbability)) {
      logEnvelopeCache[cacheKey] = std::numeric_limits<double>::infinity();
      return std::numeric_limits<double>::infinity();
    }

    const auto& referenceDistributions = std::get<0>(referenceData);
    const auto& targetDistributions = std::get<0>(targetData);
    double logIdentityRatio = 0.0;
    std::vector<std::pair<double, std::size_t>> selectedContributions;
    selectedContributions.reserve(localizedGroups.size());

    for (std::size_t groupIndex = 0; groupIndex < localizedGroups.size(); ++groupIndex) {
      const auto& referenceDistribution = referenceDistributions[groupIndex];
      const auto& targetDistribution = targetDistributions[groupIndex];
      const std::size_t multiplicity = std::get<3>(localizedGroups[groupIndex]);
      const double referenceIdentity = (referenceDistribution.contains("I") ? referenceDistribution.at("I") : 0.0);
      const double targetIdentity = (targetDistribution.contains("I") ? targetDistribution.at("I") : 0.0);
      if (referenceIdentity <= 0.0 || targetIdentity <= 0.0) {
        logEnvelopeCache[cacheKey] = std::numeric_limits<double>::infinity();
        return std::numeric_limits<double>::infinity();
      }

      const double groupLogIdentityRatio = std::log(targetIdentity) - std::log(referenceIdentity);
      logIdentityRatio += multiplicity * groupLogIdentityRatio;

      double maximumOperationLogRatio = negativeInfinity;
      for (const auto& [operation, targetProbability] : targetDistribution) {
        if (operation == "I" || targetProbability <= 0.0) {
          continue;
        }
        const auto referenceOperationIt = referenceDistribution.find(operation);
        if (referenceOperationIt == referenceDistribution.end() || referenceOperationIt->second <= 0.0) {
          logEnvelopeCache[cacheKey] = std::numeric_limits<double>::infinity();
          return std::numeric_limits<double>::infinity();
        }
        maximumOperationLogRatio =
            std::max(maximumOperationLogRatio, std::log(targetProbability) - std::log(referenceOperationIt->second));
      }
      if (!std::isfinite(maximumOperationLogRatio)) {
        logEnvelopeCache[cacheKey] = std::numeric_limits<double>::infinity();
        return std::numeric_limits<double>::infinity();
      }
      selectedContributions.emplace_back(maximumOperationLogRatio - groupLogIdentityRatio, multiplicity);
    }

    const double selectedContribution = SumLargestFixedCountContributions(selectedContributions, targetFaultCount);
    if (!std::isfinite(selectedContribution)) {
      logEnvelopeCache[cacheKey] = std::numeric_limits<double>::infinity();
      return std::numeric_limits<double>::infinity();
    }

    double logEnvelope =
        logIdentityRatio + selectedContribution + referenceLogFaultCountProbability - targetLogFaultCountProbability;
    for (const std::size_t adjacentCount : {targetFaultCount - 1, targetFaultCount + 1}) {
      if (adjacentCount < minimumSignificantFaultCount || adjacentCount > std::get<1>(targetData).size()) {
        continue;
      }
      const double adjacentTargetMass = CalculateLogFaultCountProbability(targetParameter, adjacentCount);
      if (!std::isfinite(adjacentTargetMass) ||
          std::abs(adjacentTargetMass - targetLogFaultCountProbability) > ADJACENT_FAULT_COUNT_TIE_TOLERANCE) {
        continue;
      }
      const double adjacentReferenceMass = CalculateLogFaultCountProbability(referenceParameter, adjacentCount);
      if (!std::isfinite(adjacentReferenceMass)) {
        logEnvelope = std::numeric_limits<double>::infinity();
        break;
      }
      logEnvelope = std::max(
          logEnvelope,
          logIdentityRatio + SumLargestFixedCountContributions(selectedContributions, adjacentCount) +
              adjacentReferenceMass - adjacentTargetMass);
    }
    if (logEnvelope < 0.0 && std::abs(logEnvelope) < LOG_ENVELOPE_ZERO_TOLERANCE) {
      logEnvelope = 0.0;
    }
    logEnvelopeCache[cacheKey] = logEnvelope;
    return logEnvelope;
  };

  // Keep validation headroom within the remaining acceptance margin. Adding the
  // full allowance near one would require identical distributions at every target.
  const double acceptanceHeadroom =
      std::min(REFERENCE_COVERAGE_ACCEPTANCE_HEADROOM, 0.5 * (1.0 - minimumRejectionAcceptance));
  const double maximumAllowedLogEnvelope = -std::log(minimumRejectionAcceptance + acceptanceHeadroom);
  const auto IsCompatible = [&](double referenceParameter, double targetParameter) {
    return CalculateLogEnvelope(referenceParameter, targetParameter) <=
        maximumAllowedLogEnvelope + LOG_ENVELOPE_COMPARISON_ALLOWANCE;
  };

  std::vector<double> channelRegionTransitions;
  for (const auto& [channelIndex, channelQubitArity, multiplierLane, multiplicity] : localizedGroups) {
    (void)multiplicity;
    const auto& channel = noise.GetChannel(channelIndex);
    const double multiplier = RepresentativeDouble(multiplierLane);
    if (!(multiplier > 0.0) ||
        (noise.GetDecompositionApproximationTolerance() == 0.0 &&
         channel().HasParameterIndependentConditionalDistribution(channelQubitArity))) {
      continue;
    }
    const auto ResolveWrst = [&](double globalParameter) {
      return channel().ResolveChannelInfidelity(
          multiplier * globalParameter, channelQubitArity, noise.GetPhysicalMetric());
    };
    const std::vector<StableChannelDistributionRegion>* stableRegions = nullptr;
    double validUpper = referenceUpperBound;
    const double requestedWrst = ResolveWrst(requestedUpperBound);
    const double initialWrstUpper = std::max(MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY, requestedWrst);
    if (ResolveWrst(validUpper) > initialWrstUpper) {
      double lower = requestedUpperBound;
      double upper = validUpper;
      for (std::size_t iteration = 0; iteration < STRENGTH_BISECTION_STEPS; ++iteration) {
        const double midpoint = 0.5 * (lower + upper);
        if (ResolveWrst(midpoint) <= initialWrstUpper) {
          lower = midpoint;
        } else {
          upper = midpoint;
        }
      }
      validUpper = lower;
    }
    while (true) {
      try {
        stableRegions = &channel().GetStableChannelDistributionRegions(
            channelQubitArity,
            std::max(MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY, ResolveWrst(validUpper)),
            noise.GetDecompositionApproximationTolerance(),
            std::min(MINIMUM_STABLE_DISTRIBUTION_INFIDELITY, ResolveWrst(referenceLowerBound)));
        break;
      } catch (const std::runtime_error&) {
        if (validUpper <= requestedUpperBound) {
          break;
        }
        validUpper = std::max(requestedUpperBound, validUpper / 2.0);
      }
    }
    referenceUpperBound = std::min(referenceUpperBound, validUpper);
    if (stableRegions == nullptr) {
      continue;
    }
    const double lowerWrst = ResolveWrst(referenceLowerBound);
    const double upperWrst = ResolveWrst(referenceUpperBound);
    for (std::size_t regionIndex = 1; regionIndex < stableRegions->size(); ++regionIndex) {
      const double boundaryWrst = RepresentativeDouble((*stableRegions)[regionIndex].minimumChannelInfidelityLane);
      if (boundaryWrst <= std::min(lowerWrst, upperWrst) || boundaryWrst >= std::max(lowerWrst, upperWrst)) {
        continue;
      }
      double lowerParameter = referenceLowerBound;
      double upperParameter = referenceUpperBound;
      while (std::abs(std::log(upperParameter / lowerParameter)) > REJECTION_RANGE_BOUNDARY_LOG_TOLERANCE) {
        const double midpoint = std::sqrt(lowerParameter * upperParameter);
        const double midpointWrst = ResolveWrst(midpoint);
        const bool boundaryAboveMidpoint =
            ((lowerWrst <= upperWrst) ? midpointWrst < boundaryWrst : midpointWrst > boundaryWrst);
        if (boundaryAboveMidpoint) {
          lowerParameter = midpoint;
        } else {
          upperParameter = midpoint;
        }
      }
      channelRegionTransitions.push_back(upperParameter);
    }
  }
  const double probeLowerBound = referenceLowerBound;
  const double probeUpperBound = referenceUpperBound;
  std::erase_if(channelRegionTransitions, [&](double value) { return value > probeUpperBound; });

  std::size_t workerCount = UsableCoreCount();
  if (workerCount == 0) {
    workerCount = 1;
  } else if (workerCount > 1) {
    --workerCount;
  }

  std::vector<std::vector<Channel>> workerChannels(workerCount);
  for (auto& channels : workerChannels) {
    channels.reserve(noise.GetChannelCount());
    for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); ++channelIndex) {
      channels.push_back(noise.GetChannel(channelIndex));
    }
  }

  const auto ResolveParameters = [&](const std::vector<double>& requestedParameters) {
    std::vector<double> missingParameters;
    missingParameters.reserve(requestedParameters.size());
    for (const double parameter : requestedParameters) {
      if (!parameterData.contains(QuantizeDouble(parameter))) {
        missingParameters.push_back(parameter);
      }
    }

    std::sort(missingParameters.begin(), missingParameters.end(), [](double left, double right) {
      return QuantizeDouble(left) < QuantizeDouble(right);
    });
    missingParameters.erase(
        std::unique(
            missingParameters.begin(),
            missingParameters.end(),
            [](double left, double right) { return QuantizeDouble(left) == QuantizeDouble(right); }),
        missingParameters.end());
    if (missingParameters.empty()) {
      return;
    }

    const std::size_t activeWorkerCount = std::min(workerChannels.size(), missingParameters.size());
    if (activeWorkerCount == 1) {
      for (const double parameter : missingParameters) {
        ResolveParameter(parameter);
      }
      return;
    }

    std::vector<decltype(parameterData)::mapped_type> results(missingParameters.size());
    std::atomic_size_t nextParameterIndex{0};
    std::vector<std::size_t> workerIndices(activeWorkerCount);
    std::iota(workerIndices.begin(), workerIndices.end(), std::size_t{0});
    std::vector<std::exception_ptr> workerErrors(activeWorkerCount);
    // par, not par_unseq: workers take parameters from a shared atomic counter and catch exceptions, which
    // unsequenced execution does not permit.
    std::transform(
        std::execution::par,
        workerIndices.begin(),
        workerIndices.end(),
        workerErrors.begin(),
        [&](std::size_t workerIndex) noexcept -> std::exception_ptr {
          try {
            while (true) {
              const std::size_t parameterIndex = nextParameterIndex.fetch_add(1, std::memory_order_relaxed);
              if (parameterIndex >= missingParameters.size()) {
                break;
              }

              results[parameterIndex] =
                  EvaluateParameter(missingParameters[parameterIndex], [&](std::size_t channelIndex) -> const Channel& {
                    return workerChannels[workerIndex][channelIndex];
                  });
            }
          } catch (...) {
            return std::current_exception();
          }
          return {};
        });

    for (const auto& workerError : workerErrors) {
      if (workerError) {
        std::rethrow_exception(workerError);
      }
    }
    for (std::size_t parameterIndex = 0; parameterIndex < missingParameters.size(); ++parameterIndex) {
      parameterData.emplace(QuantizeDouble(missingParameters[parameterIndex]), std::move(results[parameterIndex]));
    }
  };

  std::vector<double> targetProbes = GenerateRange(probeLowerBound, probeUpperBound, TARGET_PROBE_RESOLUTION, true);
  targetProbes.insert(targetProbes.end(), channelRegionTransitions.begin(), channelRegionTransitions.end());
  std::sort(targetProbes.begin(), targetProbes.end());
  const std::vector<double> initialTargetProbes = targetProbes;
  ResolveParameters(initialTargetProbes);
  std::vector<std::tuple<double, std::size_t, double, std::size_t>> targetModeTransitionIntervals;
  for (std::size_t probeIndex = 1; probeIndex < initialTargetProbes.size(); ++probeIndex) {
    const double lowerProbe = initialTargetProbes[probeIndex - 1];
    const double upperProbe = initialTargetProbes[probeIndex];
    const std::size_t lowerFaultCount = SignificantFaultCount(lowerProbe);
    const std::size_t upperFaultCount = SignificantFaultCount(upperProbe);
    if (lowerFaultCount != upperFaultCount) {
      targetModeTransitionIntervals.emplace_back(lowerProbe, lowerFaultCount, upperProbe, upperFaultCount);
    }
  }
  while (!targetModeTransitionIntervals.empty()) {
    std::vector<double> midpoints;
    midpoints.reserve(targetModeTransitionIntervals.size());
    for (const auto& [lowerProbe, lowerFaultCount, upperProbe, upperFaultCount] : targetModeTransitionIntervals) {
      (void)lowerFaultCount;
      (void)upperFaultCount;
      const std::int64_t lowerProbeLane = QuantizeDouble(lowerProbe);
      const std::int64_t upperProbeLane = QuantizeDouble(upperProbe);
      if (upperProbeLane > lowerProbeLane + 1) {
        midpoints.push_back(RepresentativeDouble(lowerProbeLane + (upperProbeLane - lowerProbeLane) / 2));
      }
    }
    ResolveParameters(midpoints);

    std::vector<std::tuple<double, std::size_t, double, std::size_t>> nextTargetModeTransitionIntervals;
    nextTargetModeTransitionIntervals.reserve(targetModeTransitionIntervals.size() * 2);
    for (const auto& [lowerProbe, lowerFaultCount, upperProbe, upperFaultCount] : targetModeTransitionIntervals) {
      const std::int64_t lowerProbeLane = QuantizeDouble(lowerProbe);
      const std::int64_t upperProbeLane = QuantizeDouble(upperProbe);
      if (upperProbeLane <= lowerProbeLane + 1) {
        continue;
      }

      const std::int64_t midpointLane = lowerProbeLane + (upperProbeLane - lowerProbeLane) / 2;
      const double midpoint = RepresentativeDouble(midpointLane);
      const std::size_t midpointFaultCount = SignificantFaultCount(midpoint);
      targetProbes.push_back(midpoint);
      if (lowerFaultCount != midpointFaultCount) {
        nextTargetModeTransitionIntervals.emplace_back(lowerProbe, lowerFaultCount, midpoint, midpointFaultCount);
      }
      if (midpointFaultCount != upperFaultCount) {
        nextTargetModeTransitionIntervals.emplace_back(midpoint, midpointFaultCount, upperProbe, upperFaultCount);
      }
    }
    targetModeTransitionIntervals = std::move(nextTargetModeTransitionIntervals);
  }
  std::sort(targetProbes.begin(), targetProbes.end());
  targetProbes.erase(
      std::unique(
          targetProbes.begin(),
          targetProbes.end(),
          [](double left, double right) { return QuantizeDouble(left) == QuantizeDouble(right); }),
      targetProbes.end());
  const auto CalculateAcceptance = [&](double referenceParameter, double targetParameter) {
    const double logEnvelope = CalculateLogEnvelope(referenceParameter, targetParameter);
    if (!std::isfinite(logEnvelope)) {
      return 0.0;
    }
    return std::clamp(std::exp(-logEnvelope), 0.0, 1.0);
  };
  const auto CalculateWorstAcceptance =
      [&](double referenceParameter, double lowerBoundary, double upperBoundary, const std::vector<double>& probes) {
        double worstAcceptance = std::min(
            CalculateAcceptance(referenceParameter, lowerBoundary),
            CalculateAcceptance(referenceParameter, upperBoundary));
        for (const double targetProbe : probes) {
          if (targetProbe >= lowerBoundary && targetProbe <= upperBoundary) {
            worstAcceptance = std::min(worstAcceptance, CalculateAcceptance(referenceParameter, targetProbe));
          }
        }
        return worstAcceptance;
      };
  std::vector<double> candidateReferences =
      GenerateRange(probeLowerBound, probeUpperBound, COVERAGE_CANDIDATE_REFERENCE_COUNT, true);
  const auto requestedReferences = GenerateRange(requestedLowerBound, requestedUpperBound, configuredResolution);
  candidateReferences.insert(candidateReferences.end(), requestedReferences.begin(), requestedReferences.end());
  candidateReferences.insert(
      candidateReferences.end(), channelRegionTransitions.begin(), channelRegionTransitions.end());
  std::sort(candidateReferences.begin(), candidateReferences.end());
  candidateReferences.erase(
      std::unique(
          candidateReferences.begin(),
          candidateReferences.end(),
          [](double left, double right) { return QuantizeDouble(left) == QuantizeDouble(right); }),
      candidateReferences.end());
  ResolveParameters(candidateReferences);

  const auto RefineBoundary = [&](double referenceParameter, double incompatible, double compatible) {
    const std::int64_t initialCompatibleLane = QuantizeDouble(compatible);
    while (std::abs(std::log(compatible / incompatible)) > REJECTION_RANGE_BOUNDARY_LOG_TOLERANCE) {
      const double midpoint = std::sqrt(incompatible * compatible);
      if (QuantizeDouble(midpoint) == QuantizeDouble(compatible) ||
          QuantizeDouble(midpoint) == QuantizeDouble(incompatible)) {
        break;
      }
      if (IsCompatible(referenceParameter, midpoint)) {
        compatible = midpoint;
      } else {
        incompatible = midpoint;
      }
    }

    std::int64_t compatibleLane = QuantizeDouble(compatible);
    std::int64_t incompatibleLane = QuantizeDouble(incompatible);
    if (compatibleLane == initialCompatibleLane) {
      while (std::abs(incompatibleLane - compatibleLane) > 1) {
        const std::int64_t midpointLane = compatibleLane + (incompatibleLane - compatibleLane) / 2;
        if (IsCompatible(referenceParameter, RepresentativeDouble(midpointLane))) {
          compatibleLane = midpointLane;
        } else {
          incompatibleLane = midpointLane;
        }
      }
      compatible = RepresentativeDouble(compatibleLane);
    }
    return compatible;
  };

  std::vector<std::tuple<double, double, double, double, std::size_t, std::size_t>> candidateIntervals;
  std::set<std::int64_t> candidateIntervalLanes;
  const auto CalculateCandidateInterval =
      [&](double referenceParameter,
          const std::vector<double>& probes,
          std::tuple<double, double, double, double, std::size_t, std::size_t>& interval) {
        if (!std::get<3>(ResolveParameter(referenceParameter)) ||
            !IsCompatible(referenceParameter, referenceParameter)) {
          return false;
        }

        const auto nearestProbeIt = std::lower_bound(probes.begin(), probes.end(), referenceParameter);
        std::size_t nearestProbeIndex =
            ((nearestProbeIt == probes.end()) ? probes.size() - 1
                                              : static_cast<std::size_t>(nearestProbeIt - probes.begin()));
        if (nearestProbeIndex > 0 &&
            std::abs(std::log(probes[nearestProbeIndex] / referenceParameter)) >
                std::abs(std::log(referenceParameter / probes[nearestProbeIndex - 1]))) {
          --nearestProbeIndex;
        }

        double lowerBoundary = referenceParameter;
        double upperBoundary = referenceParameter;
        double previousCompatible = referenceParameter;
        for (std::size_t probeIndex = nearestProbeIndex + 1; probeIndex > 0; --probeIndex) {
          const double targetParameter = probes[probeIndex - 1];
          if (targetParameter >= referenceParameter) {
            continue;
          }
          if (!IsCompatible(referenceParameter, targetParameter)) {
            lowerBoundary = RefineBoundary(referenceParameter, targetParameter, previousCompatible);
            break;
          }
          previousCompatible = targetParameter;
          lowerBoundary = targetParameter;
        }

        previousCompatible = referenceParameter;
        for (std::size_t probeIndex = nearestProbeIndex; probeIndex < probes.size(); ++probeIndex) {
          const double targetParameter = probes[probeIndex];
          if (targetParameter <= referenceParameter) {
            continue;
          }
          if (!IsCompatible(referenceParameter, targetParameter)) {
            upperBoundary = RefineBoundary(referenceParameter, targetParameter, previousCompatible);
            break;
          }
          previousCompatible = targetParameter;
          upperBoundary = targetParameter;
        }

        interval = std::make_tuple(
            referenceParameter,
            lowerBoundary,
            upperBoundary,
            CalculateWorstAcceptance(referenceParameter, lowerBoundary, upperBoundary, probes),
            SignificantFaultCount(lowerBoundary),
            SignificantFaultCount(upperBoundary));
        return true;
      };

  const auto AddCandidateInterval = [&](double referenceParameter) {
    const std::int64_t referenceLane = QuantizeDouble(referenceParameter);
    if (candidateIntervalLanes.contains(referenceLane)) {
      return true;
    }

    std::tuple<double, double, double, double, std::size_t, std::size_t> interval;
    if (!CalculateCandidateInterval(referenceParameter, targetProbes, interval)) {
      return false;
    }
    candidateIntervals.push_back(std::move(interval));
    candidateIntervalLanes.insert(referenceLane);
    return true;
  };

  for (std::size_t candidateIndex = 0; candidateIndex < candidateReferences.size(); ++candidateIndex) {
    const double candidateReference = candidateReferences[candidateIndex];
    AddCandidateInterval(candidateReference);
  }

  std::vector<std::tuple<double, double, double, double, std::size_t, std::size_t>> selectedIntervals;
  const auto RefineReferenceForUncoveredPoint = [&](double uncoveredPoint) {
    double compatibleReference = uncoveredPoint;
    double incompatibleReference = std::numeric_limits<double>::infinity();

    for (const auto& interval : candidateIntervals) {
      const auto& [referenceParameter, lowerBoundary, upperBoundary, worstAcceptance, lowK, highK] = interval;
      (void)worstAcceptance;
      (void)lowK;
      (void)highK;
      if (referenceParameter <= uncoveredPoint) {
        continue;
      }
      if (QuantizeDouble(lowerBoundary) <= QuantizeDouble(uncoveredPoint) &&
          QuantizeDouble(upperBoundary) >= QuantizeDouble(uncoveredPoint)) {
        compatibleReference = std::max(compatibleReference, referenceParameter);
      }
    }

    for (const auto& interval : candidateIntervals) {
      const double referenceParameter = std::get<0>(interval);
      if (referenceParameter <= compatibleReference) {
        continue;
      }
      const bool coversUncoveredPoint =
          (QuantizeDouble(std::get<1>(interval)) <= QuantizeDouble(uncoveredPoint) &&
           QuantizeDouble(std::get<2>(interval)) >= QuantizeDouble(uncoveredPoint));
      if (!coversUncoveredPoint) {
        incompatibleReference = std::min(incompatibleReference, referenceParameter);
      }
    }

    const double referenceSearchUpperBound = referenceUpperBound;
    if (!std::isfinite(incompatibleReference) && referenceSearchUpperBound > compatibleReference) {
      if (IsCompatible(referenceSearchUpperBound, uncoveredPoint)) {
        compatibleReference = referenceSearchUpperBound;
      } else {
        incompatibleReference = referenceSearchUpperBound;
      }
    }

    if (std::isfinite(incompatibleReference)) {
      while (std::abs(std::log(incompatibleReference / compatibleReference)) > REJECTION_RANGE_BOUNDARY_LOG_TOLERANCE) {
        const double midpoint = std::sqrt(compatibleReference * incompatibleReference);
        if (QuantizeDouble(midpoint) == QuantizeDouble(compatibleReference) ||
            QuantizeDouble(midpoint) == QuantizeDouble(incompatibleReference)) {
          break;
        }
        if (IsCompatible(midpoint, uncoveredPoint)) {
          compatibleReference = midpoint;
        } else {
          incompatibleReference = midpoint;
        }
      }
    }

    AddCandidateInterval(compatibleReference);
  };

  const auto CoverRequestedTargets = [&]() {
    selectedIntervals.clear();
    std::vector<double> remaining = requestedReferences;
    while (!remaining.empty()) {
      std::size_t bestIndex = candidateIntervals.size();
      std::size_t bestCount = 0;
      for (std::size_t index = 0; index < candidateIntervals.size(); ++index) {
        const auto& interval = candidateIntervals[index];
        std::size_t count = 0;
        for (const double target : remaining) {
          if (QuantizeDouble(target) >= QuantizeDouble(std::get<1>(interval)) &&
              QuantizeDouble(target) <= QuantizeDouble(std::get<2>(interval)) &&
              IsCompatible(std::get<0>(interval), target)) {
            ++count;
          }
        }
        if (count > bestCount) {
          bestIndex = index;
          bestCount = count;
        }
      }
      if (bestCount == 0) {
        const double target = remaining.front();
        if (!std::get<3>(ResolveParameter(target))) {
          throw std::runtime_error(
              "LocalizationBase::CalculateNoiseParameterCoverage: no valid decomposition at requested target " +
              ToScientificString(target) + ".");
        }
        const auto faultCount = SignificantFaultCount(target);
        selectedIntervals.emplace_back(target, target, target, 1.0, faultCount, faultCount);
        remaining.erase(remaining.begin());
        continue;
      }
      const auto interval = candidateIntervals[bestIndex];
      selectedIntervals.push_back(interval);
      std::erase_if(remaining, [&](double target) {
        return QuantizeDouble(target) >= QuantizeDouble(std::get<1>(interval)) &&
            QuantizeDouble(target) <= QuantizeDouble(std::get<2>(interval)) &&
            IsCompatible(std::get<0>(interval), target);
      });
    }
  };

  const std::int64_t requestedUpperBoundLane = QuantizeDouble(requestedUpperBound);
  double uncoveredPoint = requestedLowerBound;
  std::size_t consecutiveSingleLaneCoverageCount = 0;
  while (QuantizeDouble(uncoveredPoint) <= requestedUpperBoundLane) {
    RefineReferenceForUncoveredPoint(uncoveredPoint);
    std::size_t bestIntervalIndex = candidateIntervals.size();
    for (std::size_t intervalIndex = 0; intervalIndex < candidateIntervals.size(); ++intervalIndex) {
      const auto& interval = candidateIntervals[intervalIndex];
      const auto& [referenceParameter, lowerBoundary, upperBoundary, worstAcceptance, lowK, highK] = interval;
      (void)lowK;
      (void)highK;
      if (QuantizeDouble(lowerBoundary) > QuantizeDouble(uncoveredPoint) ||
          QuantizeDouble(upperBoundary) < QuantizeDouble(uncoveredPoint)) {
        continue;
      }
      const std::int64_t upperBoundaryLane = QuantizeDouble(upperBoundary);
      const std::int64_t bestUpperBoundaryLane =
          ((bestIntervalIndex == candidateIntervals.size())
               ? std::numeric_limits<std::int64_t>::min()
               : QuantizeDouble(std::get<2>(candidateIntervals[bestIntervalIndex])));
      const std::int64_t lowerBoundaryLane = QuantizeDouble(lowerBoundary);
      const std::int64_t bestLowerBoundaryLane =
          ((bestIntervalIndex == candidateIntervals.size())
               ? std::numeric_limits<std::int64_t>::max()
               : QuantizeDouble(std::get<1>(candidateIntervals[bestIntervalIndex])));
      const std::int64_t worstAcceptanceLane = QuantizeDouble(worstAcceptance);
      const std::int64_t bestWorstAcceptanceLane =
          ((bestIntervalIndex == candidateIntervals.size())
               ? std::numeric_limits<std::int64_t>::min()
               : QuantizeDouble(std::get<3>(candidateIntervals[bestIntervalIndex])));
      if (bestIntervalIndex == candidateIntervals.size() || upperBoundaryLane > bestUpperBoundaryLane ||
          (upperBoundaryLane == bestUpperBoundaryLane && lowerBoundaryLane < bestLowerBoundaryLane) ||
          (upperBoundaryLane == bestUpperBoundaryLane && lowerBoundaryLane == bestLowerBoundaryLane &&
           worstAcceptanceLane > bestWorstAcceptanceLane) ||
          (upperBoundaryLane == bestUpperBoundaryLane && lowerBoundaryLane == bestLowerBoundaryLane &&
           worstAcceptanceLane == bestWorstAcceptanceLane &&
           std::abs(std::log(referenceParameter / uncoveredPoint)) <
               std::abs(std::log(std::get<0>(candidateIntervals[bestIntervalIndex]) / uncoveredPoint))) ||
          (upperBoundaryLane == bestUpperBoundaryLane && lowerBoundaryLane == bestLowerBoundaryLane &&
           worstAcceptanceLane == bestWorstAcceptanceLane &&
           QuantizeDouble(std::abs(std::log(referenceParameter / uncoveredPoint))) ==
               QuantizeDouble(
                   std::abs(std::log(std::get<0>(candidateIntervals[bestIntervalIndex]) / uncoveredPoint))) &&
           QuantizeDouble(referenceParameter) < QuantizeDouble(std::get<0>(candidateIntervals[bestIntervalIndex])))) {
        bestIntervalIndex = intervalIndex;
      }
    }

    if (bestIntervalIndex == candidateIntervals.size()) {
      const std::size_t previousSize = candidateIntervals.size();
      AddCandidateInterval(uncoveredPoint);
      if (candidateIntervals.size() == previousSize) {
        CoverRequestedTargets();
        break;
      }
      continue;
    }

    selectedIntervals.push_back(candidateIntervals[bestIntervalIndex]);
    const std::int64_t selectedUpperBoundaryLane = QuantizeDouble(std::get<2>(candidateIntervals[bestIntervalIndex]));
    if (selectedUpperBoundaryLane >= requestedUpperBoundLane) {
      break;
    }
    if (selectedUpperBoundaryLane == QuantizeDouble(uncoveredPoint)) {
      ++consecutiveSingleLaneCoverageCount;
    } else {
      consecutiveSingleLaneCoverageCount = 0;
    }
    if (consecutiveSingleLaneCoverageCount == MAXIMUM_SINGLE_LANE_COVERAGE_STEPS ||
        selectedIntervals.size() >= requestedReferences.size()) {
      CoverRequestedTargets();
      break;
    }
    uncoveredPoint = RepresentativeDouble(selectedUpperBoundaryLane + 1);
  }

  if (selectedIntervals.empty()) {
    AddCandidateInterval(requestedLowerBound);
    for (const auto& interval : candidateIntervals) {
      if (QuantizeDouble(std::get<0>(interval)) == QuantizeDouble(requestedLowerBound)) {
        selectedIntervals.push_back(interval);
        break;
      }
    }
  }

  bool refinedSelectedCoverage = false;
  for (auto& interval : selectedIntervals) {
    auto& [reference, lower, upper, acceptance, lowerK, upperK] = interval;
    for (std::size_t pass = 0; pass < COVERAGE_VALIDATION_PASSES; ++pass) {
      auto probes = GenerateRange(lower, reference, COVERAGE_VALIDATION_PROBES_PER_SIDE, true);
      const auto upperProbes = GenerateRange(reference, upper, COVERAGE_VALIDATION_PROBES_PER_SIDE, true);
      probes.insert(probes.end(), upperProbes.begin(), upperProbes.end());
      for (const double target : requestedReferences) {
        if (target >= lower && target <= upper) {
          probes.push_back(target);
        }
      }
      ResolveParameters(probes);
      std::optional<double> lowerFailure;
      std::optional<double> upperFailure;
      for (const double target : probes) {
        if (IsCompatible(reference, target)) {
          continue;
        }
        if (target < reference && (!lowerFailure || target > *lowerFailure)) {
          lowerFailure = target;
        }
        if (target > reference && (!upperFailure || target < *upperFailure)) {
          upperFailure = target;
        }
      }
      if (!lowerFailure && !upperFailure) {
        acceptance = CalculateWorstAcceptance(reference, lower, upper, probes);
        break;
      }
      refinedSelectedCoverage = true;
      if (pass == COVERAGE_VALIDATION_PASSES - 1) {
        lower = upper = reference;
        acceptance = 1.0;
        break;
      }
      if (lowerFailure) {
        lower = RefineBoundary(reference, *lowerFailure, reference);
      }
      if (upperFailure) {
        upper = RefineBoundary(reference, *upperFailure, reference);
      }
    }
    lowerK = SignificantFaultCount(lower);
    upperK = SignificantFaultCount(upper);
  }
  if (refinedSelectedCoverage) {
    candidateIntervals = selectedIntervals;
    CoverRequestedTargets();
  }

  std::sort(selectedIntervals.begin(), selectedIntervals.end(), [](const auto& left, const auto& right) {
    return std::get<0>(left) < std::get<0>(right);
  });

  std::vector<double> selectedReferences;
  for (const auto& interval : selectedIntervals) {
    const auto [reference, lower, upper, acceptance, lowerK, upperK] = interval;
    if (acceptance + REFERENCE_COVERAGE_ACCEPTANCE_ROUNDING < minimumRejectionAcceptance) {
      throw std::runtime_error("LocalizationBase::CalculateNoiseParameterCoverage: invalid selected coverage.");
    }
    selectedReferences.push_back(reference);
    coveredRanges[QuantizeDouble(reference)] = {lower, upper, acceptance, lowerK, upperK};
  }

  WarmSamplingDistributionsForNoiseParameters(noise, selectedReferences);
  return selectedReferences;
}

std::vector<double> LocalizationBase::GetStoredNoiseReferencesCoveringRange(
    const std::string& circuitIdentifier,
    const Noise& noise,
    const Encoding& encoding,
    const std::vector<double>& availableReferences,
    double minimumPhysicalMetric,
    double maximumPhysicalMetric,
    double minimumRejectionAcceptance) const {
  if (minimumPhysicalMetric > maximumPhysicalMetric) {
    throw std::invalid_argument("Invalid diagnostic physical interval.");
  }
  if (availableReferences.empty()) {
    return {};
  }
  if (!relativePhysicalMetricValues) {
    return {availableReferences.front()};
  }
  const auto directory = GetLocalizationDir() / GetLocalizationIdentifier(true) / noise.GetNoiseCacheIdentifier(true) /
      noise.GetPhysicalMetric(true) / encoding().GetEncodingIdentifier(true) /
      SanitizeFilenameToken(circuitIdentifier) /
      ("Acceptance_" + std::to_string(QuantizeDouble(minimumRejectionAcceptance)));
  if (!std::filesystem::exists(directory)) {
    throw std::runtime_error("Missing diagnostic reference coverage: " + directory.string());
  }
  std::map<std::size_t, std::filesystem::path> partitions;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const auto stem = entry.path().stem().string();
    if (entry.path().extension() != ".bin" || stem.empty() ||
        !std::all_of(stem.begin(), stem.end(), [](unsigned char c) { return std::isdigit(c); })) {
      continue;
    }
    partitions.emplace(
        ParseSize(stem, "LocalizationBase::GetStoredNoiseReferencesCoveringRange rejection coverage partition"),
        entry.path());
  }
  auto reader = Clone();
  std::set<double> selected;
  std::vector<std::pair<std::int64_t, std::int64_t>> claimed;
  for (const auto& [index, file] : partitions) {
    (void)index;
    std::vector<double> references;
    try {
      references = reader->LoadNoiseParameters(file.string(), minimumRejectionAcceptance);
    } catch (const std::runtime_error&) {
      std::filesystem::remove(file);
      continue;
    }
    std::sort(references.begin(), references.end(), [&](double left, double right) {
      return std::tie(std::get<0>(reader->coveredRanges.at(QuantizeDouble(left))), left) <
          std::tie(std::get<0>(reader->coveredRanges.at(QuantizeDouble(right))), right);
    });
    for (std::size_t position = 0; position < references.size(); ++position) {
      const auto reference = references[position];
      const bool available = std::any_of(availableReferences.begin(), availableReferences.end(), [&](double candidate) {
        return ToScientificString(reference) == ToScientificString(candidate);
      });
      const auto& [lower, upper, acceptance, lowK, highK] = reader->coveredRanges.at(QuantizeDouble(reference));
      (void)acceptance;
      (void)lowK;
      (void)highK;
      const auto lowerLane = QuantizeDouble(lower);
      const auto first = std::max(lowerLane, QuantizeDouble(minimumPhysicalMetric));
      const auto last = std::min(QuantizeDouble(upper), QuantizeDouble(maximumPhysicalMetric));
      if (first > last) {
        continue;
      }
      std::vector<std::pair<std::int64_t, std::int64_t>> remaining{{first, last}};
      for (const auto& [a, b] : claimed) {
        std::vector<std::pair<std::int64_t, std::int64_t>> next;
        for (const auto& [c, d] : remaining) {
          if (b < c || a > d) {
            next.emplace_back(c, d);
          } else {
            if (c < a) {
              next.emplace_back(c, a - 1);
            }
            if (d > b) {
              next.emplace_back(b + 1, d);
            }
          }
        }
        remaining = std::move(next);
      }
      if (available && !remaining.empty()) {
        selected.insert(reference);
      }
      claimed.emplace_back(first, last);
    }
  }
  return {selected.begin(), selected.end()};
}

std::vector<double> LocalizationBase::GetNoiseParameters(
    const std::string& circuitIdentifier,
    const Noise& noise,
    const Encoding& encoding,
    double minimumRejectionAcceptance,
    const std::optional<std::vector<double>>& availableReferences,
    const std::vector<std::string>& componentCircuitIdentifiers) const {
  if (!std::isfinite(minimumRejectionAcceptance) || minimumRejectionAcceptance <= 0.0 ||
      minimumRejectionAcceptance > 1.0) {
    throw std::invalid_argument(
        "LocalizationBase::GetNoiseParameters: minimum rejection acceptance must be in (0, 1].");
  }
  const auto [minimumPhysicalMetric, maximumPhysicalMetric, resolution] = noise.GetChannelInfidelityRange();
  const auto targets = GenerateRange(minimumPhysicalMetric, maximumPhysicalMetric, resolution);
  referenceAssignments.clear();
  coveredRanges.clear();
  if (!relativePhysicalMetricValues) {
    const double reference =
        ((availableReferences && !availableReferences->empty()) ? availableReferences->front() : minimumPhysicalMetric);
    if (availableReferences && availableReferences->empty()) {
      throw std::runtime_error(
          "LocalizationBase::GetNoiseParameters: no reference data available for absolute localization.");
    }
    coveredRanges[QuantizeDouble(reference)] = {minimumPhysicalMetric, maximumPhysicalMetric, 1.0, 0, 0};
    for (const double target : targets) {
      referenceAssignments[QuantizeDouble(target)] = QuantizeDouble(reference);
    }
    return {reference};
  }

  const std::filesystem::path circuitDirectory = GetLocalizationDir() / GetLocalizationIdentifier(true) /
      noise.GetNoiseCacheIdentifier(true) / noise.GetPhysicalMetric(true) / encoding().GetEncodingIdentifier(true) /
      SanitizeFilenameToken(circuitIdentifier);
  const std::filesystem::path coverageDirectory =
      circuitDirectory / ("Acceptance_" + std::to_string(QuantizeDouble(minimumRejectionAcceptance)));
  const bool invalidate =
      (ShouldInvalidateCache() || ShouldInvalidateDataCache("Localization", GetLocalizationIdentifier(false)));

  const auto PreparePartitions = [&](const std::filesystem::path& circuitDirectory) {
    const auto coverageDirectory =
        circuitDirectory / ("Acceptance_" + std::to_string(QuantizeDouble(minimumRejectionAcceptance)));
    if (invalidate) {
      ClearCachePath(coverageDirectory);
    }
    std::filesystem::create_directories(coverageDirectory);

    std::vector<std::pair<std::size_t, std::filesystem::path>> partitions;
    for (const auto& entry : std::filesystem::directory_iterator(coverageDirectory)) {
      const auto stem = entry.path().stem().string();
      if (entry.is_regular_file() && entry.path().extension() == ".bin" && !stem.empty() &&
          std::all_of(stem.begin(), stem.end(), [](unsigned char c) { return std::isdigit(c); })) {
        partitions.emplace_back(ParseSize(stem, "rejection coverage partition"), entry.path());
      }
    }
    std::sort(partitions.begin(), partitions.end());
    return partitions;
  };
  auto partitions = PreparePartitions(circuitDirectory);
  std::size_t nextPartition = (partitions.empty() ? 0 : partitions.back().first + 1);

  decltype(coveredRanges) establishedRanges;
  std::set<std::string> availableDirectories;
  std::set<std::string> knownReferenceDirectories;
  if (availableReferences) {
    for (const double reference : *availableReferences) {
      availableDirectories.insert(ToScientificString(reference));
    }
  }
  const auto AssignPartition = [&](const std::vector<double>& references) {
    auto orderedReferences = references;
    std::sort(orderedReferences.begin(), orderedReferences.end(), [&](double left, double right) {
      return std::tie(std::get<0>(coveredRanges.at(QuantizeDouble(left))), left) <
          std::tie(std::get<0>(coveredRanges.at(QuantizeDouble(right))), right);
    });
    for (std::size_t index = 0; index < orderedReferences.size(); ++index) {
      const double reference = orderedReferences[index];
      knownReferenceDirectories.insert(ToScientificString(reference));
      const auto lane = QuantizeDouble(reference);
      const auto& range = coveredRanges.at(lane);
      const auto [lower, upper, acceptance, lowerK, upperK] = range;
      if (acceptance + REFERENCE_COVERAGE_ACCEPTANCE_ROUNDING < minimumRejectionAcceptance) {
        throw std::runtime_error(
            "LocalizationBase::GetNoiseParameters: constructed rejection coverage does not meet the requested "
            "acceptance.");
      }
      const auto lowerLane = QuantizeDouble(lower);
      const auto upperLane = QuantizeDouble(upper);
      if (availableReferences && !availableDirectories.contains(ToScientificString(reference))) {
        continue;
      }
      for (const double target : targets) {
        const auto targetLane = QuantizeDouble(target);
        if (targetLane >= lowerLane && targetLane <= upperLane) {
          referenceAssignments.try_emplace(targetLane, lane);
        }
      }
      auto [it, inserted] = establishedRanges.try_emplace(lane, range);
      if (!inserted) {
        auto& [storedLower, storedUpper, storedAcceptance, storedLowerK, storedUpperK] = it->second;
        // Only overlapping validated intervals may be combined for diagnostics.
        if (QuantizeDouble(lower) <= QuantizeDouble(storedUpper) &&
            QuantizeDouble(upper) >= QuantizeDouble(storedLower)) {
          if (lower < storedLower) {
            storedLower = lower;
            storedLowerK = lowerK;
          }
          if (upper > storedUpper) {
            storedUpper = upper;
            storedUpperK = upperK;
          }
          storedAcceptance = std::min(storedAcceptance, acceptance);
        }
      }
    }
  };

  // A stored partition that fails to load is deleted; the targets it covered are rebuilt below as uncovered targets.
  const auto LoadStoredPartitions = [&](std::vector<std::pair<std::size_t, std::filesystem::path>>& stored,
                                        const bool assign) {
    std::vector<std::pair<std::size_t, std::filesystem::path>> loaded;
    for (const auto& partition : stored) {
      std::vector<double> references;
      try {
        references = LoadNoiseParameters(partition.second.string(), minimumRejectionAcceptance);
      } catch (const std::runtime_error&) {
        std::filesystem::remove(partition.second);
        continue;
      }
      if (assign) {
        AssignPartition(references);
      }
      loaded.push_back(partition);
    }
    stored = std::move(loaded);
  };
  LoadStoredPartitions(partitions, true);

  std::vector<double> missingTargets;
  for (const double target : targets) {
    const auto lane = QuantizeDouble(target);
    if (!referenceAssignments.contains(lane) && availableReferences &&
        availableDirectories.contains(ToScientificString(target)) &&
        !knownReferenceDirectories.contains(ToScientificString(target))) {
      referenceAssignments[lane] = lane;
      establishedRanges.try_emplace(lane, target, target, 1.0, 0, 0);
    }
    if (!referenceAssignments.contains(lane)) {
      missingTargets.push_back(target);
    }
  }
  if (!missingTargets.empty() && availableReferences) {
    coveredRanges = std::move(establishedRanges);
    throw std::runtime_error(
        "LocalizationBase::GetNoiseParameters: no reference with raw data covers requested physical metric " +
        ToScientificString(missingTargets.front(), MESSAGE_SCIENTIFIC_PRECISION) + " for circuit " + circuitIdentifier +
        ".");
  }

  // Construct consecutive uncovered target groups; earlier assignments remain authoritative.
  for (std::size_t first = 0; first < targets.size();) {
    if (referenceAssignments.contains(QuantizeDouble(targets[first]))) {
      ++first;
      continue;
    }
    std::size_t last = first;
    while (last + 1 < targets.size() && !referenceAssignments.contains(QuantizeDouble(targets[last + 1]))) {
      ++last;
    }
    const auto references = CalculateNoiseParameterCoverage(
        noise, encoding, minimumRejectionAcceptance, {targets[first], targets[last], last - first + 1});
    const auto destination = coverageDirectory / (std::to_string(nextPartition++) + ".bin");
    SaveNoiseParameters(destination.string(), references);
    partitions.emplace_back(nextPartition - 1, destination);
    AssignPartition(references);
    for (std::size_t index = first; index <= last; ++index) {
      if (!referenceAssignments.contains(QuantizeDouble(targets[index]))) {
        throw std::runtime_error(
            "LocalizationBase::GetNoiseParameters: constructed partition leaves a requested target uncovered.");
      }
    }
    first = last + 1;
  }
  if (!availableReferences) {
    for (const auto& component : componentCircuitIdentifiers) {
      const auto componentDirectory = circuitDirectory.parent_path() / SanitizeFilenameToken(component);
      if (componentDirectory == circuitDirectory) {
        continue;
      }
      auto componentPartitions = PreparePartitions(componentDirectory);
      std::size_t nextComponentPartition = (componentPartitions.empty() ? 0 : componentPartitions.back().first + 1);
      LoadStoredPartitions(componentPartitions, false);
      for (const auto& [index, source] : partitions) {
        (void)index;
        const bool alreadyStored =
            std::any_of(componentPartitions.begin(), componentPartitions.end(), [&](const auto& partition) {
              if (std::filesystem::file_size(source) != std::filesystem::file_size(partition.second)) {
                return false;
              }
              std::ifstream sourceStream(source, std::ios::binary);
              std::ifstream destinationStream(partition.second, std::ios::binary);
              // An unreadable copy counts as absent; the source is copied again under a new index.
              const bool equal =
                  (sourceStream && destinationStream &&
                   std::equal(
                       std::istreambuf_iterator<char>(sourceStream),
                       std::istreambuf_iterator<char>(),
                       std::istreambuf_iterator<char>(destinationStream),
                       std::istreambuf_iterator<char>()));
              return (equal && !sourceStream.bad() && !destinationStream.bad());
            });
        if (alreadyStored) {
          continue;
        }
        const auto destination =
            componentDirectory / coverageDirectory.filename() / (std::to_string(nextComponentPartition) + ".bin");
        WriteFileAtomically(destination, [&](std::ostream& output) {
          std::ifstream input(source, std::ios::binary);
          std::string contents(std::filesystem::file_size(source), '\0');
          input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
          if (!input) {
            throw std::runtime_error("Cannot read rejection coverage partition: " + source.string());
          }
          output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        });
        componentPartitions.emplace_back(nextComponentPartition++, destination);
      }
    }
  }
  coveredRanges = std::move(establishedRanges);

  std::set<std::int64_t> selectedLanes;
  for (const auto& [target, reference] : referenceAssignments) {
    (void)target;
    selectedLanes.insert(reference);
  }
  std::vector<double> selectedReferences;
  for (const auto lane : selectedLanes) {
    selectedReferences.push_back(RepresentativeDouble(lane));
  }
  WarmSamplingDistributionsForNoiseParameters(noise, selectedReferences);
  return selectedReferences;
}

double LocalizationBase::GetReferenceNoiseParameter(double physicalMetricValue) const {
  return RepresentativeDouble(referenceAssignments.at(QuantizeDouble(physicalMetricValue)));
}

std::tuple<double, std::size_t> LocalizationBase::GetNoiseParameter() const {
  return {noiseParameter, faultCount};
}

std::size_t LocalizationBase::GetFaultLocationCount() const {
  return encodedLocalizedInfo.size();
}

void LocalizationBase::UpdateNoiseParameter(double noiseParameter, std::size_t faultCount) {
  const bool noiseParameterChanged = (QuantizeDouble(this->noiseParameter) != QuantizeDouble(noiseParameter));
  this->noiseParameter = noiseParameter;
  this->faultCount = faultCount;

  if (noiseParameterChanged) {
    samplingLocations.clear();
    operationSamplingData.clear();
    encodedLocalizedFaultProbabilities.clear();
    localizedEqualFaultProbabilityGroups.clear();
    localizedGroupFaultProbabilityLanes.clear();
    localizedFaultLocationSamplingState = {};
    localizedFaultLocationSamplingCacheFile.clear();
    localizedAlwaysFaultCount = 0;
    localizedAlwaysFaultLocations.clear();
    localizedAlwaysNonFaultCount = 0;
  } else if (!localizedFaultLocationSamplingCacheFile.empty()) {
    PrepareFaultLocationSampling(faultCount);
  }
}

std::tuple<double, double> LocalizationBase::GetCoveredRange(double noiseParameter) const {
  const std::int64_t lane = QuantizeDouble(noiseParameter);
  if (coveredRanges.contains(lane)) {
    const auto& [lowerBound, upperBound, minimumAcceptance, lowerK, upperK] = coveredRanges.at(lane);
    (void)minimumAcceptance;
    (void)lowerK;
    (void)upperK;
    return {lowerBound, upperBound};
  }
  return {noiseParameter, noiseParameter};
}

const LocalizationBase::EventLogProbabilityData& LocalizationBase::GetEventLogProbabilityData(
    const Noise& noise,
    const double noiseParameter) const {
  const std::int64_t noiseParameterLane = QuantizeDouble(noiseParameter);
  const auto cachedData = eventLogProbabilityData.find(noiseParameterLane);
  if (cachedData != eventLogProbabilityData.end()) {
    return cachedData->second;
  }

  EventLogProbabilityData probabilityData;
  probabilityData.faultLogRatios.resize(encodedLocalizedInfo.size());
  probabilityData.normalizedWeights.resize(encodedLocalizedInfo.size());
  probabilityData.identityProbabilities.resize(encodedLocalizedInfo.size());
  probabilityData.maximumImportanceWeight = 0.0;
  const std::string physicalMetric = noise.GetPhysicalMetric();
  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();

  ////////////////////////////////////////////////////////////
  /// @brief Validated sampling distributions keyed by channel, arity, and resolved infidelity lane.
  ////////////////////////////////////////////////////////////
  std::map<std::tuple<std::size_t, std::size_t, std::int64_t>, std::unordered_map<std::string, double>>
      samplingDistributions;

  std::map<std::tuple<std::size_t, std::size_t, std::int64_t>, std::unordered_map<std::string, double>>
      quasiDistributions;

  for (std::size_t scheduleIndex = 0; scheduleIndex < encodedLocalizedInfo.size(); ++scheduleIndex) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[scheduleIndex];
    const double configuredPhysicalMetricValue = encodedLocalizedMultipliers[scheduleIndex];
    const double effectiveNoiseParameter =
        (relativePhysicalMetricValues ? (configuredPhysicalMetricValue * noiseParameter)
                                      : configuredPhysicalMetricValue);

    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }

    const auto& channel = noise.GetChannel(channelIndex);
    const auto& channelBase = channel();
    const std::size_t channelQubitArity = numQubits;
    const double channelInfidelity =
        channelBase.ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, physicalMetric);
    const auto distributionKey = std::make_tuple(channelIndex, channelQubitArity, QuantizeDouble(channelInfidelity));
    auto [distributionIt, inserted] = samplingDistributions.try_emplace(distributionKey);
    if (inserted) {
      distributionIt->second = channelBase.GetSamplingDistribution(
          channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
      quasiDistributions[distributionKey] = channelBase.GetQuasiDistribution(
          channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
    }
    const auto& distribution = distributionIt->second;
    const auto identityIt = distribution.find("I");
    const double identityProbability = ((identityIt != distribution.end()) ? identityIt->second : 0.0);
    probabilityData.identityProbabilities[scheduleIndex] = identityProbability;
    const double identityLogProbability = ((identityProbability > 0.0) ? std::log(identityProbability) : 0.0);
    if (identityProbability > 0.0) {
      probabilityData.allIdentityLogProbability += identityLogProbability;
    } else {
      probabilityData.forcedFaultSites.insert(scheduleIndex);
    }

    auto& faultLogRatios = probabilityData.faultLogRatios[scheduleIndex];
    for (const auto& [operationLabel, operationProbability] : distribution) {
      if (operationLabel == "I" || operationProbability <= 0.0) {
        continue;
      }
      const auto labelIndex = labelIndexMap.find(operationLabel);
      if (labelIndex == labelIndexMap.end()) {
        continue;
      }
      faultLogRatios[labelIndex->second] = std::log(operationProbability) - identityLogProbability;
      const double weight = quasiDistributions.at(distributionKey).at(operationLabel) / operationProbability;
      probabilityData.normalizedWeights[scheduleIndex][labelIndex->second] = weight;
      probabilityData.maximumImportanceWeight = std::max(probabilityData.maximumImportanceWeight, std::abs(weight));
    }
  }

  if (probabilityData.maximumImportanceWeight <= 0.0) {
    probabilityData.maximumImportanceWeight = 1.0;
  }
  for (auto& weights : probabilityData.normalizedWeights) {
    for (auto& [label, weight] : weights) {
      (void)label;
      weight /= probabilityData.maximumImportanceWeight;
    }
  }
  return eventLogProbabilityData.emplace(noiseParameterLane, std::move(probabilityData)).first->second;
}

std::string LocalizationBase::GetImportContextIdentity(const Noise& noise, const std::vector<double>& noiseParameters)
    const {
  nlohmann::json identity = {
      {"labels", GetSerializedFaultOperationLabelTable()},
      {"relative", relativePhysicalMetricValues},
      {"twoQubit", useTwoQubitChannels}};
  identity["schedule"] = nlohmann::json::array();
  for (std::size_t index = 0; index < encodedLocalizedInfo.size(); ++index) {
    const auto& [location, channel] = encodedLocalizedInfo[index];
    identity["schedule"].push_back(
        {location.cycleIndex,
         location.operationType,
         location.qubits,
         channel,
         static_cast<int>(GetEncodedLocalizedNoisePlacement(index)),
         std::bit_cast<std::uint64_t>(encodedLocalizedMultipliers.at(index))});
  }
  std::set<std::uint64_t> parameters;
  for (double parameter : noiseParameters) {
    parameters.insert(std::bit_cast<std::uint64_t>(parameter));
  }
  identity["parameters"] = nlohmann::json::array();
  for (const auto bits : parameters) {
    const double parameter = std::bit_cast<double>(bits);
    const auto& data = GetEventLogProbabilityData(noise, parameter);
    nlohmann::json point = {
        {"bits", bits},
        {"lane", QuantizeDouble(parameter)},
        {"identityLog", std::bit_cast<std::uint64_t>(data.allIdentityLogProbability)},
        {"maximumWeight", std::bit_cast<std::uint64_t>(data.maximumImportanceWeight)}};
    point["sites"] = nlohmann::json::array();
    for (std::size_t index = 0; index < data.identityProbabilities.size(); ++index) {
      nlohmann::json site = {{"identity", std::bit_cast<std::uint64_t>(data.identityProbabilities[index])}};
      site["factors"] = nlohmann::json::array();
      const std::map<std::uint16_t, double> ordered(
          data.faultLogRatios[index].begin(), data.faultLogRatios[index].end());
      for (const auto& [label, ratio] : ordered) {
        site["factors"].push_back(
            {label,
             std::bit_cast<std::uint64_t>(ratio),
             std::bit_cast<std::uint64_t>(data.normalizedWeights[index].at(label))});
      }
      point["sites"].push_back(std::move(site));
    }
    identity["parameters"].push_back(std::move(point));
  }
  return identity.dump();
}

double LocalizationBase::GetImportLogEnvelope(
    const Noise& noise,
    double referenceParameter,
    double targetParameter,
    std::size_t faultCount) const {
  const auto& reference = GetEventLogProbabilityData(noise, referenceParameter);
  const auto& target = GetEventLogProbabilityData(noise, targetParameter);
  if (!reference.forcedFaultSites.empty() || !target.forcedFaultSites.empty()) {
    throw std::runtime_error("Import envelope requires positive localized identity probabilities.");
  }
  if (faultCount == 0) {
    return target.allIdentityLogProbability - reference.allIdentityLogProbability;
  }
  std::vector<std::pair<double, std::size_t>> contributions;
  contributions.reserve(target.faultLogRatios.size());
  for (std::size_t i = 0; i < target.faultLogRatios.size(); ++i) {
    if (reference.identityProbabilities[i] <= 0.0 || target.identityProbabilities[i] <= 0.0) {
      throw std::runtime_error("Import envelope requires positive localized identity probabilities.");
    }
    double maximum = -std::numeric_limits<double>::infinity();
    for (const auto& [label, targetRatio] : target.faultLogRatios[i]) {
      const auto found = reference.faultLogRatios[i].find(label);
      if (found == reference.faultLogRatios[i].end()) {
        throw std::runtime_error("Import target has a fault operation absent from the reference support.");
      }
      maximum = std::max(maximum, targetRatio - found->second);
    }
    contributions.emplace_back(maximum, 1);
  }
  return target.allIdentityLogProbability - reference.allIdentityLogProbability +
      SumLargestFixedCountContributions(std::move(contributions), faultCount);
}

double LocalizationBase::GetNormalizedTrialWeight(const Noise& noise, double targetParameter, const TrialData& trial)
    const {
  const auto& data = GetEventLogProbabilityData(noise, targetParameter);
  double weight = 1.0;
  for (const auto& configuration : trial.trialFaultConfiguration) {
    for (const auto& [cycle, faults] : configuration) {
      (void)cycle;
      for (const auto* placements : {&faults.first, &faults.second}) {
        for (std::size_t i = 0; i < placements->first.size(); ++i) {
          const auto& weights = data.normalizedWeights.at(placements->first[i]);
          const auto found = weights.find(placements->second[i]);
          if (found == weights.end()) {
            return 0.0;
          }
          weight *= found->second;
        }
      }
    }
  }
  return weight;
}

bool LocalizationBase::CheckLocalizedNormalizedWeightEquality(
    const Noise& noise,
    double referenceParameter,
    double targetParameter,
    double relativeTolerance) const {
  const auto& reference = GetEventLogProbabilityData(noise, referenceParameter).normalizedWeights;
  const auto& target = GetEventLogProbabilityData(noise, targetParameter).normalizedWeights;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    if (reference[i].size() != target[i].size()) {
      return false;
    }
    for (const auto& [label, weight] : reference[i]) {
      const auto found = target[i].find(label);
      if (found == target[i].end() ||
          std::abs(weight - found->second) > relativeTolerance * std::max(std::abs(weight), std::abs(found->second))) {
        return false;
      }
    }
  }
  return true;
}

double LocalizationBase::GetTrialWeightDenormalizationFactor(
    const Noise& noise,
    double targetParameter,
    std::size_t faultCount) const {
  if (faultCount == 0) {
    return 1.0;
  }
  return std::pow(GetEventLogProbabilityData(noise, targetParameter).maximumImportanceWeight, faultCount);
}

double LocalizationBase::GetAllIdentityLogProbability(const Noise& noise, const double& noiseParameter) const {
  const auto& data = GetEventLogProbabilityData(noise, noiseParameter);
  return data.forcedFaultSites.empty() ? data.allIdentityLogProbability : -std::numeric_limits<double>::infinity();
}

double LocalizationBase::GetEventLogProbability(
    const Noise& noise,
    const double& noiseParameter,
    const TrialData& trialData,
    double allIdentityLogProbability) const {
  const auto& data = GetEventLogProbabilityData(noise, noiseParameter);
  if (!data.forcedFaultSites.empty()) {
    if (trialData.trialFaultConfiguration.empty()) {
      return -std::numeric_limits<double>::infinity();
    }
    allIdentityLogProbability = data.allIdentityLogProbability;
  }
  if (allIdentityLogProbability > 0.0) {
    allIdentityLogProbability = GetAllIdentityLogProbability(noise, noiseParameter);
  }
  double eventLogProbability = allIdentityLogProbability;
  for (const auto& faultConfiguration : trialData.trialFaultConfiguration) {
    eventLogProbability += GetEventLogProbability(noise, noiseParameter, faultConfiguration, 0.0);
  }
  return eventLogProbability;
}

double LocalizationBase::GetEventLogProbability(
    const Noise& noise,
    const double& noiseParameter,
    const SampledFaultConfiguration& faultConfiguration,
    double allIdentityLogProbability) const {
  const auto& probabilityData = GetEventLogProbabilityData(noise, noiseParameter);
  if (allIdentityLogProbability > 0.0) {
    allIdentityLogProbability = probabilityData.allIdentityLogProbability;
  } else if (
      allIdentityLogProbability == -std::numeric_limits<double>::infinity() &&
      !probabilityData.forcedFaultSites.empty()) {
    allIdentityLogProbability = probabilityData.allIdentityLogProbability;
  }
  double eventLogProbability = allIdentityLogProbability;
  auto missingForcedSites = probabilityData.forcedFaultSites;

  const auto ApplyFaultProbability = [&](const std::size_t scheduleIndex, const std::uint16_t labelIndex) {
    missingForcedSites.erase(scheduleIndex);
    if (scheduleIndex >= encodedLocalizedInfo.size()) {
      throw std::runtime_error(
          "LocalizationBase::GetEventLogProbability: faulted schedule index is out of range: " +
          std::to_string(scheduleIndex));
    }
    const auto& faultLogRatios = probabilityData.faultLogRatios[scheduleIndex];
    const auto faultLogRatio = faultLogRatios.find(labelIndex);
    if (faultLogRatio == faultLogRatios.end()) {
      eventLogProbability = -std::numeric_limits<double>::infinity();
      return;
    }
    eventLogProbability += faultLogRatio->second;
  };

  for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
    (void)(cycleIndex);
    for (std::size_t faultIndex = 0; faultIndex < cycleFaultConfiguration.first.first.size(); ++faultIndex) {
      ApplyFaultProbability(
          cycleFaultConfiguration.first.first[faultIndex], cycleFaultConfiguration.first.second[faultIndex]);
    }
    for (std::size_t faultIndex = 0; faultIndex < cycleFaultConfiguration.second.first.size(); ++faultIndex) {
      ApplyFaultProbability(
          cycleFaultConfiguration.second.first[faultIndex], cycleFaultConfiguration.second.second[faultIndex]);
    }
  }

  return missingForcedSites.empty() ? eventLogProbability : -std::numeric_limits<double>::infinity();
}

bool LocalizationBase::CheckLocalizedSamplingDistributionEquality(
    const Noise& noise,
    const double referenceNoiseParameter,
    const double targetNoiseParameter,
    const double relativeTolerance) const {
  bool haveCommonOddsRatio = false;
  double commonOddsRatio = 0.0;

  for (std::size_t index = 0; index < encodedLocalizedInfo.size(); ++index) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[index];
    std::uint64_t qubitCount = circuitLocation.qubits.size();
    if (qubitCount == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      qubitCount = 2;
    } else {
      qubitCount = 1;
    }

    const double configuredChannelInfidelity = encodedLocalizedMultipliers[index];
    const double referenceEffectiveNoiseParameter =
        (relativePhysicalMetricValues ? (configuredChannelInfidelity * referenceNoiseParameter)
                                      : configuredChannelInfidelity);
    const double targetEffectiveNoiseParameter =
        (relativePhysicalMetricValues ? (configuredChannelInfidelity * targetNoiseParameter)
                                      : configuredChannelInfidelity);

    const std::size_t channelQubitArity = qubitCount;
    const auto& channel = noise.GetChannel(channelIndex);
    const double referenceChannelInfidelity = channel().ResolveChannelInfidelity(
        referenceEffectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
    const double targetChannelInfidelity =
        channel().ResolveChannelInfidelity(targetEffectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
    const auto& referenceSamplingDistribution = channel().GetSamplingDistribution(
        referenceChannelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
    const auto& targetSamplingDistribution = channel().GetSamplingDistribution(
        targetChannelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
    const double referenceIdentityWeight =
        (referenceSamplingDistribution.contains("I") ? referenceSamplingDistribution.at("I") : 0.0);
    const double targetIdentityWeight =
        (targetSamplingDistribution.contains("I") ? targetSamplingDistribution.at("I") : 0.0);
    const double referenceFaultProbability = 1.0 - referenceIdentityWeight;
    const double targetFaultProbability = 1.0 - targetIdentityWeight;

    for (const auto& [operation, referenceOperationProbability] : referenceSamplingDistribution) {
      if (operation == "I") {
        continue;
      }
      if (!targetSamplingDistribution.contains(operation)) {
        return false;
      }
      const double normalizedReferenceProbability = referenceOperationProbability / referenceFaultProbability;
      const double normalizedTargetProbability = targetSamplingDistribution.at(operation) / targetFaultProbability;
      const double probabilityScale =
          std::max(std::abs(normalizedReferenceProbability), std::abs(normalizedTargetProbability));
      if (std::abs(normalizedReferenceProbability - normalizedTargetProbability) >
          relativeTolerance * probabilityScale) {
        return false;
      }
    }

    const double referenceOdds = referenceFaultProbability / referenceIdentityWeight;
    const double targetOdds = targetFaultProbability / targetIdentityWeight;
    const double oddsRatio = targetOdds / referenceOdds;

    if (!haveCommonOddsRatio) {
      commonOddsRatio = oddsRatio;
      haveCommonOddsRatio = true;
    } else {
      const double ratioScale = std::max(std::abs(commonOddsRatio), std::abs(oddsRatio));
      if (std::abs(oddsRatio - commonOddsRatio) > relativeTolerance * ratioScale) {
        return false;
      }
    }
  }
  return true;
}

bool LocalizationBase::HasFixedFaultTypeRatios(const Noise& noise) const {
  if (noise.GetDecompositionApproximationTolerance() != 0.0) {
    return false;
  }
  for (const auto& [circuitLocation, channelIndex] : encodedLocalizedInfo) {
    const std::size_t channelQubitArity =
        ((circuitLocation.qubits.size() == 2 && useTwoQubitChannels &&
          TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType))
             ? 2
             : 1);
    if (!noise.GetChannel(channelIndex)().HasParameterIndependentConditionalDistribution(channelQubitArity)) {
      return false;
    }
  }
  return true;
}

void LocalizationBase::WarmSamplingDistributionsForNoiseParameters(
    const Noise& noise,
    const std::vector<double>& noiseParameters) const {
  std::set<std::tuple<uint8_t, std::size_t, std::int64_t>> warmedDistributions;
  for (const double noiseParameter : noiseParameters) {
    for (std::size_t index = 0; index < encodedLocalizedInfo.size(); ++index) {
      const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[index];
      std::size_t qubitCount = circuitLocation.qubits.size();
      if (qubitCount == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
        qubitCount = 2;
      } else {
        qubitCount = 1;
      }
      const double configuredChannelInfidelity = encodedLocalizedMultipliers[index];
      const double effectiveNoiseParameter =
          (relativePhysicalMetricValues ? (configuredChannelInfidelity * noiseParameter) : configuredChannelInfidelity);
      const std::size_t channelQubitArity = qubitCount;
      const auto distributionKey =
          std::make_tuple(channelIndex, channelQubitArity, QuantizeDouble(effectiveNoiseParameter));
      if (!warmedDistributions.insert(distributionKey).second) {
        continue;
      }
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity =
          channel().ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
      (void)channel().GetSamplingDistribution(
          channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
    }
  }
}

double LocalizationBase::GetTrialWeightDenormalizationFactor(std::size_t faultCount) const {
  if (faultCount == 0) {
    return 1.0;
  }
  return std::pow(maxImportanceWeight, faultCount);
}

std::vector<std::string> LocalizationBase::GetRequiredChannelIdentifiers() const {
  return {};
}

bool LocalizationBase::RelativePhysicalMetricValues() const {
  return relativePhysicalMetricValues;
}

bool LocalizationBase::UseTwoQubitChannels() const {
  return useTwoQubitChannels;
}

std::vector<std::pair<std::size_t, double>> LocalizationBase::LoadFaultDistribution(const std::string& filename) const {
  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("the file cannot be opened");
  }

  constexpr std::size_t entryBytes = sizeof(std::size_t) + sizeof(double);
  const auto fileSize = std::filesystem::file_size(filename);
  if (fileSize < sizeof(std::size_t)) {
    throw std::runtime_error("the file has no entry count");
  }
  const auto entryCount = ReadBinaryPod<std::size_t>(file, filename);
  const auto payloadSize = fileSize - sizeof(std::size_t);
  if (payloadSize % entryBytes != 0 || payloadSize / entryBytes != entryCount) {
    throw std::runtime_error("the file size does not match its entry count");
  }
  const std::size_t locationCount = encodedLocalizedInfo.size();
  if (entryCount != locationCount + 1) {
    throw std::runtime_error(
        "the file has " + std::to_string(entryCount) + " entries for " + std::to_string(locationCount) + " locations");
  }

  std::vector<bool> faultCountSeen(entryCount, false);
  std::vector<std::pair<std::size_t, double>> faultDistribution;
  faultDistribution.reserve(entryCount);
  double probabilitySum = 0.0;
  for (std::size_t entry = 0; entry < entryCount; ++entry) {
    const auto faultCount = ReadBinaryPod<std::size_t>(file, filename);
    const auto probability = ReadBinaryPod<double>(file, filename);
    if (faultCount > locationCount || faultCountSeen[faultCount]) {
      throw std::runtime_error("fault count " + std::to_string(faultCount) + " is out of range or repeated");
    }
    if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
      throw std::runtime_error("the probability of fault count " + std::to_string(faultCount) + " is outside [0, 1]");
    }
    faultCountSeen[faultCount] = true;
    probabilitySum += probability;
    faultDistribution.emplace_back(faultCount, probability);
  }
  if (std::abs(probabilitySum - 1.0) > FAULT_DISTRIBUTION_CACHE_SUM_TOLERANCE) {
    throw std::runtime_error(
        "the probabilities sum to " + ToScientificString(probabilitySum, MESSAGE_SCIENTIFIC_PRECISION));
  }
  return faultDistribution;
}

void LocalizationBase::SaveFaultDistribution(
    const std::string& filename,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution) const {
  WriteFileAtomically(filename, [&](std::ostream& file) {
    WriteBinaryPod(file, faultDistribution.size());
    for (const auto& [faultCount, probability] : faultDistribution) {
      WriteBinaryPod(file, faultCount);
      WriteBinaryPod(file, probability);
    }
  });
}

std::vector<double> LocalizationBase::LoadNoiseParameters(
    const std::string& filename,
    double minimumRejectionAcceptance) const {
  std::vector<double> noiseParameters;

  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file: " + filename);
  }

  const auto fileSize = std::filesystem::file_size(filename);
  std::size_t numParameters = 0;
  file.read(reinterpret_cast<char*>(&numParameters), sizeof(std::size_t));
  if (!file || numParameters == 0 || numParameters > fileSize / sizeof(double)) {
    throw std::runtime_error("Invalid rejection reference count in " + filename);
  }
  for (std::size_t i = 0; i < numParameters; i++) {
    double parameter = 0.0;
    file.read(reinterpret_cast<char*>(&parameter), sizeof(double));
    if (!file || !std::isfinite(parameter) || parameter < 0.0) {
      throw std::runtime_error("Invalid rejection reference in " + filename);
    }
    noiseParameters.push_back(parameter);
  }

  coveredRanges.clear();
  std::size_t rangeSize = 0;
  file.read(reinterpret_cast<char*>(&rangeSize), sizeof(std::size_t));
  constexpr std::size_t rangeBytes = 4 * sizeof(double) + 2 * sizeof(std::size_t);
  if (!file || rangeSize != numParameters || rangeSize > fileSize / rangeBytes ||
      fileSize != 2 * sizeof(std::size_t) + numParameters * sizeof(double) + rangeSize * rangeBytes) {
    throw std::runtime_error("Invalid rejection coverage size in " + filename);
  }
  for (std::size_t i = 0; i < rangeSize; i++) {
    double referenceParameter;
    double lowerBound;
    double upperBound;
    double worstAcceptance;
    std::size_t lowerFaultCount;
    std::size_t upperFaultCount;
    file.read(reinterpret_cast<char*>(&referenceParameter), sizeof(double));
    file.read(reinterpret_cast<char*>(&lowerBound), sizeof(double));
    file.read(reinterpret_cast<char*>(&upperBound), sizeof(double));
    file.read(reinterpret_cast<char*>(&worstAcceptance), sizeof(double));
    file.read(reinterpret_cast<char*>(&lowerFaultCount), sizeof(std::size_t));
    file.read(reinterpret_cast<char*>(&upperFaultCount), sizeof(std::size_t));
    if (!file || !std::isfinite(referenceParameter) || !std::isfinite(lowerBound) || !std::isfinite(upperBound) ||
        !std::isfinite(worstAcceptance) || lowerBound < 0.0 || lowerBound > upperBound || worstAcceptance < 0.0 ||
        worstAcceptance > 1.0 ||
        worstAcceptance + REFERENCE_COVERAGE_ACCEPTANCE_ROUNDING < minimumRejectionAcceptance ||
        QuantizeDouble(referenceParameter) < QuantizeDouble(lowerBound) ||
        QuantizeDouble(referenceParameter) > QuantizeDouble(upperBound) ||
        coveredRanges.contains(QuantizeDouble(referenceParameter))) {
      throw std::runtime_error("Invalid rejection coverage entry in " + filename);
    }
    coveredRanges[QuantizeDouble(referenceParameter)] = {
        lowerBound, upperBound, worstAcceptance, lowerFaultCount, upperFaultCount};
  }

  file.close();

  std::set<std::int64_t> referenceLanes;
  for (const double reference : noiseParameters) {
    if (!coveredRanges.contains(QuantizeDouble(reference)) ||
        !referenceLanes.insert(QuantizeDouble(reference)).second) {
      throw std::runtime_error("Rejection reference/coverage mismatch in " + filename);
    }
  }
  return noiseParameters;
}

void LocalizationBase::SaveNoiseParameters(const std::string& filename, const std::vector<double>& data) const {
  WriteFileAtomically(filename, [&](std::ostream& file) {
    std::size_t numParameters = data.size();
    file.write(reinterpret_cast<const char*>(&numParameters), sizeof(std::size_t));
    for (std::size_t i = 0; i < data.size(); i++) {
      double parameter = data[i];
      file.write(reinterpret_cast<const char*>(&parameter), sizeof(double));
    }

    std::size_t rangeSize = coveredRanges.size();
    file.write(reinterpret_cast<const char*>(&rangeSize), sizeof(std::size_t));
    for (const auto& [lane, range] : coveredRanges) {
      const auto& [lowerBound, upperBound, worstAcceptance, lowerFaultCount, upperFaultCount] = range;
      const double referenceParameter = RepresentativeDouble(lane);
      file.write(reinterpret_cast<const char*>(&referenceParameter), sizeof(double));
      file.write(reinterpret_cast<const char*>(&lowerBound), sizeof(double));
      file.write(reinterpret_cast<const char*>(&upperBound), sizeof(double));
      file.write(reinterpret_cast<const char*>(&worstAcceptance), sizeof(double));
      file.write(reinterpret_cast<const char*>(&lowerFaultCount), sizeof(std::size_t));
      file.write(reinterpret_cast<const char*>(&upperFaultCount), sizeof(std::size_t));
    }
  });
}

std::filesystem::path GetLocalizationDir() {
  return RESOURCES_PATH / "Noise/Localization";
}

void LocalizationBase::RegisterChannelCacheDependencies(const Noise& noise) const {
  ////////////////////////////////////////////////////////////
  /// @brief Serializes dependency-file registration by concurrent noise constructors.
  ////////////////////////////////////////////////////////////
  static std::mutex dependencyMutex;
  const std::lock_guard lock(dependencyMutex);
  const auto directory = GetLocalizationDir() / GetLocalizationIdentifier(true) / noise.GetNoiseCacheIdentifier(true);
  const auto path = directory / "ChannelDependencies.json";
  std::set<std::string> channels;
  for (std::size_t index = 0; index < noise.GetChannelCount(); ++index) {
    channels.insert(noise.GetChannel(index)().GetChannelIdentifier());
  }
  const nlohmann::json dependencies = channels;
  if (std::ifstream input(path); input && nlohmann::json::parse(input, nullptr, false) == dependencies) {
    return;
  }
  WriteFileAtomically(path, [&](std::ostream& output) { output << dependencies.dump() << '\n'; });
}

void ClearChannelDependentLocalizationCaches(const std::string& familyIdentifier) {
  ////////////////////////////////////////////////////////////
  /// @brief Serializes dependent-cache clearing by concurrent channel constructors.
  ////////////////////////////////////////////////////////////
  static std::mutex clearedFamiliesMutex;

  ////////////////////////////////////////////////////////////
  /// @brief Localization directory and family identifier of every family already cleared in this process.
  ////////////////////////////////////////////////////////////
  static std::set<std::pair<std::string, std::string>> clearedFamilies;

  const std::lock_guard lock(clearedFamiliesMutex);
  const auto root = GetLocalizationDir();
  const std::pair<std::string, std::string> familyKey = {
      std::filesystem::absolute(root).lexically_normal().string(), familyIdentifier};
  if (clearedFamilies.contains(familyKey)) {
    return;
  }
  if (!std::filesystem::exists(root)) {
    clearedFamilies.insert(familyKey);
    return;
  }
  const auto token = SanitizeFilenameToken(familyIdentifier);
  const auto DependsOnFamily = [&](const std::string& identifier) {
    const auto name = SanitizeFilenameToken(identifier);
    const auto position = name.find(token);
    return (position != std::string::npos && (position == 0 || name[position - 1] == '_'));
  };
  std::vector<std::filesystem::path> paths;
  for (const auto& localizationEntry : std::filesystem::directory_iterator(root)) {
    if (!localizationEntry.is_directory()) {
      continue;
    }
    for (const auto& noiseEntry : std::filesystem::directory_iterator(localizationEntry.path())) {
      if (!noiseEntry.is_directory()) {
        continue;
      }
      bool affected = false;
      if (std::ifstream input(noiseEntry.path() / "ChannelDependencies.json"); input) {
        const auto channels = nlohmann::json::parse(input, nullptr, false);
        // A damaged record cannot rule the family out, so its caches are cleared and rebuilt.
        affected =
            (!channels.is_array() || std::any_of(channels.begin(), channels.end(), [&](const nlohmann::json& channel) {
              return (!channel.is_string() || DependsOnFamily(channel.get<std::string>()));
            }));
      } else if (!localizationEntry.path().filename().string().starts_with("LocalizationFile_")) {
        affected = DependsOnFamily(noiseEntry.path().filename().string());
      }
      if (affected) {
        paths.push_back(noiseEntry.path());
      }
    }
  }
  for (const auto& path : paths) {
    ClearCachePath(path);
  }
  clearedFamilies.insert(familyKey);
}
