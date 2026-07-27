////////////////////////////////////////////////////////////
/// @file LocalizationBase.cpp
/// @brief Implementation of the LocalizationBase class for noise localization strategies.
///
/// This file contains the implementation of the LocalizationBase class methods,
/// which serves as the foundational abstract base class for all noise localization
/// strategies used within FaultSim.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "LocalizationBase.hpp"

#include <Simulation/Noise/Noise.hpp>

#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

LocalizationBase::LocalizationBase(
    const std::string& localizationIdentifier)
    : localizationIdentifier(localizationIdentifier) {}

std::string LocalizationBase::NormalizeTwoQubitChannelArgumentFormat(
    const std::string& localizationArgs) {
  const std::string normalizedArgs = RemoveWhitespace(localizationArgs);

  if (normalizedArgs.empty()) {
    return "0";
  }

  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() > 3) {
    throw std::invalid_argument(
        "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat: expected at most two '|' separators.");
  }

  const std::size_t parsedTwoQubitChannelFlag = ParseSize(
      tokens[0],
      "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat two-qubit channel flag");
  const bool useTwoQubitChannel = (parsedTwoQubitChannelFlag == 1);

  if (!useTwoQubitChannel) {
    if (tokens.size() > 1) {
      throw std::invalid_argument(
          "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat: physical-metric multipliers are only valid when the two-qubit channel flag is 1.");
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
        tokens[1],
        "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat two-qubit physical-metric multiplier");
  } else {
    singleQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[1],
        "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat single-qubit physical-metric multiplier");
    twoQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[2],
        "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat two-qubit physical-metric multiplier");
  }

  if (singleQubitPhysicalMetricMultiplier == 0.0 &&
      twoQubitPhysicalMetricMultiplier == 0.0) {
    throw std::invalid_argument(
        "LocalizationBase::NormalizeTwoQubitChannelArgumentFormat: at least one physical-metric multiplier must be positive.");
  }

  const double maximumMultiplier =
      std::max(singleQubitPhysicalMetricMultiplier, twoQubitPhysicalMetricMultiplier);
  singleQubitPhysicalMetricMultiplier /= maximumMultiplier;
  twoQubitPhysicalMetricMultiplier /= maximumMultiplier;

  std::ostringstream singleQubitStream;
  singleQubitStream << std::setprecision(3) << std::defaultfloat
                    << singleQubitPhysicalMetricMultiplier;
  std::ostringstream twoQubitStream;
  twoQubitStream << std::setprecision(3) << std::defaultfloat
                 << twoQubitPhysicalMetricMultiplier;

  const std::string singleQubitToken = singleQubitStream.str();
  const std::string twoQubitToken = twoQubitStream.str();
  if (singleQubitToken == "1" && twoQubitToken == "1") {
    return "1";
  }

  return "1|" + singleQubitToken + "|" + twoQubitToken;
}

std::tuple<bool, double, double> LocalizationBase::ParseTwoQubitChannelArguments(
    const std::string& normalizedArgs) {
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  const bool useTwoQubitChannelsFlag = (tokens[0] == "1");
  double singleQubitPhysicalMetricMultiplier = 1.0;
  double twoQubitPhysicalMetricMultiplier = 1.0;
  if (tokens.size() == 3) {
    singleQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[1],
        "LocalizationBase::ParseTwoQubitChannelArguments single-qubit physical-metric multiplier");
    twoQubitPhysicalMetricMultiplier = ParseNonNegativeFloatingPoint(
        tokens[2],
        "LocalizationBase::ParseTwoQubitChannelArguments two-qubit physical-metric multiplier");
  }
  return {
      useTwoQubitChannelsFlag,
      singleQubitPhysicalMetricMultiplier,
      twoQubitPhysicalMetricMultiplier};
}

double LocalizationBase::GetDefaultLocalizedWeight(
    const CircuitLocation& circuitLocation) const {
  if (useTwoQubitChannels &&
      circuitLocation.qubits.size() == 2 &&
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

const std::vector<double>& LocalizationBase::GetEncodedLocalizedWeights() const {
  return encodedLocalizedWeights;
}

const std::pair<std::vector<std::size_t>, std::vector<std::size_t>>& LocalizationBase::GetEncodedLocalizedScheduleIndices(
    const std::uint64_t noisyCycleIndex) const {
  static const std::pair<std::vector<std::size_t>, std::vector<std::size_t>> EMPTY_LOCALIZED_SCHEDULE_INDICES = {};
  const auto scheduleIndices = encodedLocalizedScheduleIndices.find(noisyCycleIndex);
  if (scheduleIndices == encodedLocalizedScheduleIndices.end()) {
    return EMPTY_LOCALIZED_SCHEDULE_INDICES;
  }
  return scheduleIndices->second;
}

void LocalizationBase::ConstructNoiseMap(
    const Encoding& encoding,
    const Noise& noise) {
  (void)(encoding);

  vectorizedSampleChannelDistributions.clear();
  operationWeights.clear();
  exactChannelDistributions.clear();
  encodedLocalizedScheduleIndices.clear();
  for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); channelIndex++) {
    noise.GetChannel(channelIndex)().ClearKrausCaches();
  }

  maxImportanceWeight = 0.0;

  for (std::size_t i = 0; i < encodedLocalizedInfo.size(); i++) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[i];
    const auto configuredInfidelity = encodedLocalizedWeights[i];
    const auto effectiveNoiseParameter = relativeChannelInfidelity ? (configuredInfidelity * noiseParameter) : configuredInfidelity;
    const std::int64_t noiseParameterLane = QuantizeDouble(effectiveNoiseParameter);
    auto& [preIdealIndices, postIdealIndices] = encodedLocalizedScheduleIndices[circuitLocation.cycleIndex];
    if (!circuitLocation.operationType.empty() && circuitLocation.operationType[0] == 'M') {
      preIdealIndices.push_back(i);
    } else {
      postIdealIndices.push_back(i);
    }

    // Determine the number of qubits for this operation.
    std::size_t numQubits = circuitLocation.qubits.size();

    // Check if we need to handle two-qubit channels differently.
    if (numQubits == 2 && useTwoQubitChannels &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }

    const std::size_t channelQubitArity = numQubits;
    if (!vectorizedSampleChannelDistributions.contains(channelIndex) ||
        !vectorizedSampleChannelDistributions[channelIndex].contains(numQubits) ||
        !vectorizedSampleChannelDistributions[channelIndex][numQubits].contains(noiseParameterLane)) {
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity = channel().ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
      const auto& samplingDistribution = channel().GetSamplingDistribution(channelInfidelity, channelQubitArity);
      const auto exactDistribution = channel().GetExactDistribution(channelInfidelity, channelQubitArity);
      if (channel().IsUnitary()) {
        (void)(channel().GetQuestCompMatr(channelInfidelity, channelQubitArity));
      } else {
        (void)(channel().GetQuestKrausMap(channelInfidelity, channelQubitArity));
      }

      std::vector<std::string> operations;
      std::vector<double> operationProbabilities;
      for (const auto& [operation, probability] : samplingDistribution) {
        if (operation != "I") {
          operations.push_back(operation);
          operationProbabilities.push_back(probability);
          operationWeights[channelIndex][numQubits][noiseParameterLane][operation] = exactDistribution.at(operation) / probability;
          maxImportanceWeight = std::max(maxImportanceWeight, std::abs(exactDistribution.at(operation) / probability));
        }
      }

      vectorizedSampleChannelDistributions[channelIndex][numQubits][noiseParameterLane] = {operations, operationProbabilities};
      exactChannelDistributions[channelIndex][numQubits][noiseParameterLane] = exactDistribution;
    }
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

  if (maxImportanceWeight <= 0.0) {
    maxImportanceWeight = 1.0;
  }

  UpdateLocalizedFaultProbabilities(noise);
}

void LocalizationBase::UpdateLocalizedFaultProbabilities(
    const Noise& noise) {
  encodedLocalizedFaultProbabilities.assign(encodedLocalizedInfo.size(), 0.0);

  std::unordered_map<uint8_t, std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>>> cachedFaultProbabilities;
  for (std::size_t i = 0; i < encodedLocalizedInfo.size(); ++i) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[i];
    const auto configuredInfidelity = encodedLocalizedWeights[i];
    const double effectiveNoiseParameter = relativeChannelInfidelity ? (configuredInfidelity * noiseParameter) : configuredInfidelity;
    const std::int64_t effectiveLane = QuantizeDouble(effectiveNoiseParameter);

    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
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
      const auto& samplingDistribution = channel().GetSamplingDistribution(channelInfidelity, channelQubitArity);
      double faultProbability = 1.0;
      if (samplingDistribution.contains("I")) {
        faultProbability -= samplingDistribution.at("I");
      }
      cachedFaultProbabilities[channelIndex][numQubits][effectiveLane] = faultProbability;
    }
    encodedLocalizedFaultProbabilities[i] = cachedFaultProbabilities.at(channelIndex).at(numQubits).at(effectiveLane);
  }
}

std::pair<SampledFaultConfiguration, double> LocalizationBase::SampleCircuit() const {
  if (Verbose()) {
    std::cout << "\nSampling Circuit Locations:\n"
              << "\tFault Count: " << faultCount << "\n"
              << "\tNumber of Fault Locations: " << encodedLocalizedInfo.size() << "\n";
  }

  if (faultCount == 0) {
    return {{}, 1.0};
  }

  const std::size_t numLocations = encodedLocalizedInfo.size();
  if (faultCount > numLocations) {
    throw std::invalid_argument(
        "LocalizationBase::SampleCircuit: faultCount " + std::to_string(faultCount) +
        " exceeds available fault locations (" + std::to_string(numLocations) +
        "). The fault-count schedule is inconsistent with the current encoded circuit.");
  }

  std::vector<std::size_t> locationIndices(encodedLocalizedInfo.size());
  std::iota(locationIndices.begin(), locationIndices.end(), std::size_t{0});

  const auto [sampledLocationIndices, configuredInfidelities] = Sample(
      locationIndices,
      faultCount,
      false,
      encodedLocalizedFaultProbabilities,
      false);

  if (Verbose()) {
    std::cout << "\nSampled Fault Locations: \n";
    for (std::size_t i = 0; i < sampledLocationIndices.size(); i++) {
      const std::size_t sampledIdx = sampledLocationIndices[i];
      const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[sampledIdx];
      const auto& [cycleIndex, operation, qubits] = circuitLocation;
      const auto& weight = configuredInfidelities[i];
      (void)(channelIndex);
      std::cout << "\t" << cycleIndex << " " << operation << " [";
      for (const auto& qubit : qubits) {
        std::cout << "(";
        for (const auto& cord : qubit) {
          std::cout << cord << ", ";
        }
        std::cout << "), ";
      }
      std::cout << "] " << weight << "\n";
    }
    std::cout << "Sampled Fault Operation: \n";
  }

  SampledFaultConfiguration faultConfiguration;
  double sampleWeight = 1.0;
  
  for (std::size_t i = 0; i < sampledLocationIndices.size(); i++) {
    const std::size_t locationIndex = sampledLocationIndices[i];
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[locationIndex];
    const auto& [cycleIndex, operation, qubits] = circuitLocation;
    double configuredInfidelity = encodedLocalizedWeights[locationIndex];
    const double effectiveInfidelity = relativeChannelInfidelity ? (configuredInfidelity * noiseParameter) : configuredInfidelity;
    const bool isMeasurement = operation[0] == 'M';

    // Determine the number of qubits for this operation
    std::size_t numQubits = qubits.size();
    
    // Check if we need to handle two-qubit channels differently
    if (numQubits == 2 && useTwoQubitChannels && 
        TWO_QUBIT_OPERATIONS.contains(operation)) {
      numQubits = 2; // Use 2-qubit channel
    } else {
      numQubits = 1; // Use single-qubit channel for each qubit
    }

    const auto& [noiseOperations, noiseProbabilities] = vectorizedSampleChannelDistributions.at(channelIndex).at(numQubits).at(QuantizeDouble(effectiveInfidelity));
    const auto [noiseOperation, sampleProbability] = Sample(noiseOperations, 1, true, noiseProbabilities, false);

    double operationWeight = operationWeights.at(channelIndex).at(numQubits).at(QuantizeDouble(effectiveInfidelity)).at(noiseOperation[0]);
    sampleWeight *= operationWeight;
    if (Verbose()) {
      std::cout << "\t" << std::scientific << noiseOperation[0] << " : " << sampleProbability[0] << " : " << std::fixed << sampleWeight << "\n";
    }
    auto& cycleFaultConfiguration = faultConfiguration[cycleIndex];
    auto& cycleFaults = isMeasurement ? cycleFaultConfiguration.first : cycleFaultConfiguration.second;
    cycleFaults.first.push_back(locationIndex);
    const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
    const auto labelIt = labelIndexMap.find(noiseOperation[0]);
    if (labelIt == labelIndexMap.end()) {
      throw std::runtime_error(
          "LocalizationBase::SampleCircuit: sampled operation label is not in the serialized label table: " +
          noiseOperation[0]);
    }
    cycleFaults.second.push_back(labelIt->second);
  }
  return {faultConfiguration, sampleWeight};
}

std::string LocalizationBase::GetLocalizationIdentifier(
    bool filesystemSafe) const {
  if (!filesystemSafe) {
    return localizationIdentifier;
  }
  return FilesystemPathSanitizer(localizationIdentifier);
}

std::vector<std::pair<std::size_t, double>> LocalizationBase::CalculateFaultDistribution(
    const Noise& noise,
    double noiseParameter) const {
  if (encodedLocalizedInfo.empty()) {
    return {{0, 1.0}};
  }

  std::vector<double> weights(encodedLocalizedInfo.size());
  bool equalFaultProbabilities = true;
  std::unordered_map<uint8_t, std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>>> faultProbabilities;
  std::size_t index = 0;
  for (const auto& [circuitLocation, channelIndex] : encodedLocalizedInfo) {
    const auto configuredInfidelity = encodedLocalizedWeights[index];
    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }
    const double weightedNoiseParameter = relativeChannelInfidelity ? (configuredInfidelity * noiseParameter) : configuredInfidelity;
    const std::int64_t weightedLane = QuantizeDouble(weightedNoiseParameter);
    const std::size_t channelQubitArity = numQubits;
    if (!faultProbabilities.contains(channelIndex) ||
        !faultProbabilities[channelIndex].contains(numQubits) ||
        !faultProbabilities[channelIndex][numQubits].contains(weightedLane)) {
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity =
          channel().ResolveChannelInfidelity(weightedNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
      const auto& samplingDistribution = channel().GetSamplingDistribution(channelInfidelity, channelQubitArity);
      double faultProbability = 1.0;
      if (samplingDistribution.contains("I")) {
        faultProbability -= samplingDistribution.at("I");
      }
      faultProbabilities[channelIndex][numQubits][weightedLane] = faultProbability;
    }
    const double faultProbability =
        faultProbabilities.at(channelIndex).at(numQubits).at(weightedLane);
    weights[index] = faultProbability;
    if (index > 0 &&
        std::abs(faultProbability - weights[0]) > 1e-12) {
      equalFaultProbabilities = false;
    }
    ++index;
  }

  std::vector<double> faultDistribution;
  if (equalFaultProbabilities) {
    faultDistribution = BinomialPMF(weights.size(), weights[0]);
  } else {
    faultDistribution = PoissonBinomialPMF(weights);
  }

  // Sort indices based on the probabilities
  std::vector<std::size_t> faultCounts(faultDistribution.size());
  std::iota(faultCounts.begin(), faultCounts.end(), std::size_t{0});
  std::sort(std::execution::par, faultCounts.begin(), faultCounts.end(), [&](std::size_t i, std::size_t j) {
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
  // Construct the directory for the localization scheme
  std::filesystem::path dir = GetLocalizationDir() / GetLocalizationIdentifier(true) / noise.GetNoiseIdentifier(true) /
      noise.GetPhysicalMetric(true) / encoding().GetEncodingIdentifier(true) / FilesystemPathSanitizer(circuitIdentifier);
  std::filesystem::create_directories(dir);
  if (ShouldInvalidateCache() ||
      ShouldInvalidateDataCache("Localization", GetLocalizationIdentifier(false))) {
    ClearCachePath(dir);
    std::filesystem::create_directories(dir);
  }

  // Construct the filename for the fault distribution
  std::string filename = (dir / ("FaultDistribution_" + ToScientificString(noiseParameter) + ".bin")).string();

  std::vector<std::pair<std::size_t, double>> faultDistribution;

  // Check if the fault distribution file exists
  if (std::filesystem::exists(filename)) {
    // Load and return the distribution from file
    faultDistribution = LoadFaultDistribution(filename);
  } else {
    // If not cached, calculate the fault distribution
    faultDistribution = CalculateFaultDistribution(noise, noiseParameter);

    // Save the computed fault distribution to the file
    SaveFaultDistribution(filename, faultDistribution);

    if (Verbose()) {
      std::cout << "Fault Distribution :\n"
                << noise.GetPhysicalMetric() << " " << std::scientific << noiseParameter << " :";
      int counter = 0;
      for (std::size_t i = 0; i < faultDistribution.size(); i++) {
        if (faultDistribution[i].second != 0) {
          if (counter % 5 == 0) {
            std::cout << "\n";
          }
          std::cout << "\t" << std::fixed << faultDistribution[i].first
                    << std::scientific
                    << " : " << faultDistribution[i].second;
          counter++;
        }
      }
      std::cout << "\n\n";
      std::this_thread::sleep_for(std::chrono::seconds(4));
    }
  }

  return faultDistribution;
}

std::vector<double> LocalizationBase::CalculateNoiseParameters(
    const Noise& noise) const {
  const double THRESHOLD_CONSTANT = 1.03;

  if (noise.GetChannelCount() == 0) {
    throw std::runtime_error("LocalizationBase::CalculateNoiseParameters: no channels configured.");
  }
  const auto& channel = noise.GetChannel(noise.GetDefaultChannelIndex());

  double lowerBound = 1e-9;
  double upperBound = 1e-1;
  std::size_t resolution = 1000;
  std::vector<double> noiseParameters = GenerateRange(lowerBound, upperBound, resolution);

  coveredRanges.clear();

  if (Verbose()) {
    std::cout << "\nNoise Parameter Calculations: " << noise.GetPhysicalMetric() << "\n";
  }

  // Precompute all normalized distributions up front
  std::unordered_map<std::int64_t, std::unordered_map<std::string, double>> normalizedDistributions;
  const std::size_t channelQubitArity = useTwoQubitChannels ? 2U : 1U;

  std::vector<std::int64_t> noiseParameterLanes(noiseParameters.size());
  std::vector<double> channelInfidelities(noiseParameters.size());
  for (std::size_t i = 0; i < noiseParameters.size(); ++i) {
    const double noiseParameter = noiseParameters[i];
    noiseParameterLanes[i] = QuantizeDouble(noiseParameter);
    channelInfidelities[i] =
        channel().ResolveChannelInfidelity(
            noiseParameter,
            channelQubitArity,
            noise.GetPhysicalMetric());
  }

  std::vector<std::unordered_map<std::string, double>> normalizedByIndex(noiseParameters.size());
  std::vector<std::size_t> indices(noiseParameters.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::for_each(std::execution::par_unseq, indices.begin(), indices.end(), [&, channelCopy = channel](std::size_t i) {
    const auto& samplingDist =
        channelCopy().GetSamplingDistribution(
            channelInfidelities[i],
            channelQubitArity);
    double identityWeight = samplingDist.contains("I") ? samplingDist.at("I") : 0.0;

    std::unordered_map<std::string, double> normDist;
    for (const auto& [op, prob] : samplingDist) {
      if (op != "I") {
        normDist[op] = prob / (1.0 - identityWeight);
      }
    }

    normalizedByIndex[i] = std::move(normDist);
  });

  for (std::size_t i = 0; i < noiseParameters.size(); ++i) {
    normalizedDistributions[noiseParameterLanes[i]] = std::move(normalizedByIndex[i]);
  }

  std::vector<double> sparseNoiseParameters;
  std::unordered_set<std::int64_t> coveredValueLanes;
  while (!noiseParameters.empty()) {
    double bestNoiseParameter = -1;
    double bestMaxConstant = std::numeric_limits<double>::max();
    std::vector<double> bestCoveredRange;

    if (Verbose()) {
      std::cout << "\tRemaining Noise Parameters:\n\t\t";
      for (const auto& candidateNoiseParameter : noiseParameters) {
        std::cout << std::scientific << candidateNoiseParameter << " ";
      }
      std::cout << "\n\n";
    }

    bool validRange;
    for (const auto& candidateNoiseParameter : noiseParameters) {
      std::vector<double> coveredRange;
      double worstCaseMaxConstant = 0.0;

      validRange = false;
      for (const auto& comparisonNoiseParameter : noiseParameters) {
        double maxConstant = 0;
        const std::int64_t refLane = QuantizeDouble(candidateNoiseParameter);
        const std::int64_t compLane = QuantizeDouble(comparisonNoiseParameter);
        for (const auto& [operation, probability] : normalizedDistributions[refLane]) {
          maxConstant = std::max(maxConstant, normalizedDistributions[compLane][operation] / probability);
        }

        if (maxConstant <= THRESHOLD_CONSTANT) {
          coveredRange.push_back(comparisonNoiseParameter);
          worstCaseMaxConstant = std::max(worstCaseMaxConstant, maxConstant);
          validRange = true;
        } else if (validRange) {
          break;
        }
      }

      if (coveredRange.size() > bestCoveredRange.size() ||
          (coveredRange.size() == bestCoveredRange.size() &&
              worstCaseMaxConstant < bestMaxConstant)) {
        bestMaxConstant = worstCaseMaxConstant;
        bestNoiseParameter = candidateNoiseParameter;
        bestCoveredRange = std::move(coveredRange);
      }
    }

    if (bestNoiseParameter != -1) {
      sparseNoiseParameters.push_back(bestNoiseParameter);
      for (double v : bestCoveredRange) {
        coveredValueLanes.insert(QuantizeDouble(v));
      }

      double maxInRange = *std::max_element(bestCoveredRange.begin(), bestCoveredRange.end());
      double minInRange = *std::min_element(bestCoveredRange.begin(), bestCoveredRange.end());
      coveredRanges[QuantizeDouble(bestNoiseParameter)] = {minInRange, maxInRange};

      if (Verbose()) {
        std::cout << "\tReference Noise Parameter: " << bestNoiseParameter << "\n";
        std::cout << "\tBest Covered Range:\n\t\t";
        for (const auto& coveredNoiseParameter : bestCoveredRange) {
          std::cout << std::scientific << coveredNoiseParameter << " ";
        }
        std::cout << "\n\tCovered Range [" << noise.GetPhysicalMetric() << "]: " << minInRange << " " << maxInRange << "\n";
      }

      noiseParameters.erase(std::remove_if(noiseParameters.begin(), noiseParameters.end(), [&](double val) { return coveredValueLanes.count(QuantizeDouble(val)); }), noiseParameters.end());
    }
  }

  std::sort(sparseNoiseParameters.begin(), sparseNoiseParameters.end());

  for (std::size_t i = 0; i < sparseNoiseParameters.size(); i++) {
    auto [minCovered, maxCovered] = coveredRanges.at(QuantizeDouble(sparseNoiseParameters[i]));

    if (i != 0) {
      auto [preMinCovered, preMaxCovered] = coveredRanges.at(QuantizeDouble(sparseNoiseParameters[i - 1]));
      minCovered = (minCovered + preMaxCovered) / 2.0;
    }
    if (i != sparseNoiseParameters.size() - 1) {
      auto [nextMinCovered, nextMaxCovered] = coveredRanges.at(QuantizeDouble(sparseNoiseParameters[i + 1]));
      maxCovered = (maxCovered + nextMinCovered) / 2.0;
    }
    coveredRanges[QuantizeDouble(sparseNoiseParameters[i])] = {minCovered, maxCovered};
  }

  return sparseNoiseParameters;
}

std::vector<double> LocalizationBase::GetNoiseParameters(
    const Noise& noise) const {
  const auto& channel = noise.GetChannel(noise.GetDefaultChannelIndex());
  // Construct the directory path for caching
  std::filesystem::path dir = GetLocalizationDir() / GetLocalizationIdentifier(true) / noise.GetNoiseIdentifier(true) /
      noise.GetPhysicalMetric(true);
  std::filesystem::create_directories(dir);
  if (ShouldInvalidateCache() ||
      ShouldInvalidateDataCache("Localization", GetLocalizationIdentifier(false))) {
    ClearCachePath(dir);
    std::filesystem::create_directories(dir);
  }

  // Construct the filename for cached noise parameters
  std::string filename = (dir / "NoiseParameters.bin").string();

  std::vector<double> noiseParameters;

  // Check if cached noise parameters exist
  if (std::filesystem::exists(filename)) {
    // Load and return noise parameters from file
    noiseParameters = LoadNoiseParameters(filename);
  } else {
    // If not cached, compute noise parameters
    noiseParameters = CalculateNoiseParameters(noise);

    // Save computed noise parameters for future use
    SaveNoiseParameters(filename, noiseParameters);

    if (Verbose()) {
      std::cout << "\nNoise Parameters Saved!\n";
      std::this_thread::sleep_for(std::chrono::seconds(10));
    }
  }

  const auto [minRange, maxRange, resolution] = channel().GetChannelInfidelityRange();
  std::vector<double> configuredNoiseParameters = GenerateRange(minRange, maxRange, resolution);

  std::erase_if(noiseParameters, [&](double noiseParameter) {
    const auto& [minCovered, maxCovered] = coveredRanges.at(QuantizeDouble(noiseParameter));
    bool covered = false;
    for (const auto& candidateNoiseParameter : configuredNoiseParameters) {
      if (minCovered * 0.999 <= candidateNoiseParameter &&
          maxCovered * 1.001 >= candidateNoiseParameter) {
        covered = true;
      }
    }
    return !covered;
  });

  return noiseParameters;
}

std::tuple<double, std::size_t> LocalizationBase::GetNoiseParameter() const {
  return {noiseParameter, faultCount};
}

std::size_t LocalizationBase::GetFaultLocationCount() const {
  return encodedLocalizedInfo.size();
}

void LocalizationBase::UpdateNoiseParameter(
    double noiseParameter,
    std::size_t faultCount) {
  this->noiseParameter = noiseParameter;
  this->faultCount = faultCount;
}

std::tuple<double, double> LocalizationBase::GetCoveredRange(
    double noiseParameter) const {
  const std::int64_t lane = QuantizeDouble(noiseParameter);
  if (coveredRanges.contains(lane)) {
    return coveredRanges.at(lane);
  }
  return {noiseParameter, noiseParameter};
}

double LocalizationBase::GetAllIdentityLogProbability(
    const Noise& noise,
    const double& noiseParameter) const {
  const std::string physicalMetric = noise.GetPhysicalMetric();
  double allIdentityLogProbability = 0.0;

  for (std::size_t scheduleIndex = 0; scheduleIndex < encodedLocalizedInfo.size(); ++scheduleIndex) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[scheduleIndex];
    const double configuredInfidelity = encodedLocalizedWeights[scheduleIndex];
    const double effectiveNoiseParameter = relativeChannelInfidelity ? (configuredInfidelity * noiseParameter) : configuredInfidelity;

    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }

    const auto& channel = noise.GetChannel(channelIndex);
    const auto& channelBase = channel();
    const std::size_t channelQubitArity = numQubits;
    const double channelInfidelity =
        channelBase.ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, physicalMetric);
    const auto& distribution = channelBase.GetSamplingDistribution(channelInfidelity, channelQubitArity);
    const auto identityIt = distribution.find("I");
    const double identityProbability = (identityIt != distribution.end()) ? identityIt->second : 0.0;
    if (identityProbability > 0.0) {
      allIdentityLogProbability += std::log(identityProbability);
    }
  }

  return allIdentityLogProbability;
}

double LocalizationBase::GetEventLogProbability(
    const Noise& noise,
    const double& noiseParameter,
    const TrialData& trialData,
    double allIdentityLogProbability) const {
  if (allIdentityLogProbability > 0.0) {
    allIdentityLogProbability =
        GetAllIdentityLogProbability(noise, noiseParameter);
  }

  const auto& labelTable = GetSerializedFaultOperationLabelTable();
  const std::string physicalMetric = noise.GetPhysicalMetric();
  double eventLogProbability = allIdentityLogProbability;

  const auto ApplyFaultProbability = [&](const std::size_t scheduleIndex, const std::uint16_t labelIndex) {
    if (scheduleIndex >= encodedLocalizedInfo.size()) {
      throw std::runtime_error(
          "LocalizationBase::GetEventLogProbability: faulted schedule index is out of range: " +
          std::to_string(scheduleIndex));
    }
    const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[scheduleIndex];
    const double configuredInfidelity = encodedLocalizedWeights[scheduleIndex];
    const double effectiveNoiseParameter = relativeChannelInfidelity ? (configuredInfidelity * noiseParameter) : configuredInfidelity;

    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }

    const auto& channel = noise.GetChannel(channelIndex);
    const auto& channelBase = channel();
    const std::size_t channelQubitArity = numQubits;
    const double channelInfidelity =
        channelBase.ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, physicalMetric);
    const auto& distribution = channelBase.GetSamplingDistribution(channelInfidelity, channelQubitArity);
    const auto identityIt = distribution.find("I");
    const double identityProbability = (identityIt != distribution.end()) ? identityIt->second : 0.0;

    const std::string& operationLabel = labelTable.at(labelIndex);
    const auto operationIt = distribution.find(operationLabel);
    if (operationIt == distribution.end()) {
      throw std::runtime_error(
          "LocalizationBase::GetEventLogProbability: operation label not in channel distribution: " +
          operationLabel);
    }
    const double operationProbability = operationIt->second;
    if (operationProbability <= 0.0) {
      eventLogProbability =
          -std::numeric_limits<double>::infinity();
      return;
    }
    eventLogProbability += std::log(operationProbability);
    if (identityProbability > 0.0) {
      eventLogProbability -= std::log(identityProbability);
    }
  };

  for (const auto& faultConfiguration : trialData.trialFaultConfiguration) {
    for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
      (void)(cycleIndex);
      for (std::size_t faultIndex = 0; faultIndex < cycleFaultConfiguration.first.first.size(); ++faultIndex) {
        ApplyFaultProbability(
            cycleFaultConfiguration.first.first[faultIndex],
            cycleFaultConfiguration.first.second[faultIndex]);
      }
      for (std::size_t faultIndex = 0; faultIndex < cycleFaultConfiguration.second.first.size(); ++faultIndex) {
        ApplyFaultProbability(
            cycleFaultConfiguration.second.first[faultIndex],
            cycleFaultConfiguration.second.second[faultIndex]);
      }
    }
  }

  return eventLogProbability;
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
    if (qubitCount == 2 && useTwoQubitChannels &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      qubitCount = 2;
    } else {
      qubitCount = 1;
    }

    const double configuredChannelInfidelity = encodedLocalizedWeights[index];
    const double referenceEffectiveNoiseParameter = relativeChannelInfidelity ?
        (configuredChannelInfidelity * referenceNoiseParameter) :
        configuredChannelInfidelity;
    const double targetEffectiveNoiseParameter = relativeChannelInfidelity ?
        (configuredChannelInfidelity * targetNoiseParameter) :
        configuredChannelInfidelity;
    
    const std::size_t channelQubitArity = qubitCount;
    const auto& channel = noise.GetChannel(channelIndex);
    const double referenceChannelInfidelity =
        channel().ResolveChannelInfidelity(referenceEffectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
    const double targetChannelInfidelity =
        channel().ResolveChannelInfidelity(targetEffectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
    const auto& referenceSamplingDistribution = channel().GetSamplingDistribution(referenceChannelInfidelity, channelQubitArity);
    const auto& targetSamplingDistribution = channel().GetSamplingDistribution(targetChannelInfidelity, channelQubitArity);
    const double referenceIdentityWeight = referenceSamplingDistribution.contains("I") ? referenceSamplingDistribution.at("I") : 0.0;
    const double targetIdentityWeight = targetSamplingDistribution.contains("I") ? targetSamplingDistribution.at("I") : 0.0;
    const double referenceFaultProbability = 1.0 - referenceIdentityWeight;
    const double targetFaultProbability = 1.0 - targetIdentityWeight;

    for (const auto& [operation, referenceOperationProbability] : referenceSamplingDistribution) {
      if (operation == "I") {
        continue;
      }
      if (!targetSamplingDistribution.contains(operation)) {
        return false;
      }
      const double normalizedReferenceProbability =
          referenceOperationProbability /
          referenceFaultProbability;
      const double normalizedTargetProbability =
          targetSamplingDistribution.at(operation) /
          targetFaultProbability;
      const double probabilityScale =
          std::max(
              std::abs(normalizedReferenceProbability),
              std::abs(normalizedTargetProbability));
      if (std::abs(
              normalizedReferenceProbability -
              normalizedTargetProbability) >
          relativeTolerance * probabilityScale) {
        return false;
      }
    }

    const double referenceOdds =
        referenceFaultProbability /
        referenceIdentityWeight;
    const double targetOdds =
        targetFaultProbability /
        targetIdentityWeight;
    const double oddsRatio =
        targetOdds / referenceOdds;

    if (!haveCommonOddsRatio) {
      commonOddsRatio = oddsRatio;
      haveCommonOddsRatio = true;
    } else {
      const double ratioScale =
          std::max(
              std::abs(commonOddsRatio),
              std::abs(oddsRatio));
      if (std::abs(oddsRatio - commonOddsRatio) >
          relativeTolerance * ratioScale) {
        return false;
      }
    }
  }
  return true;
}

void LocalizationBase::WarmSamplingDistributionsForNoiseParameters(
    const Noise& noise,
    const std::vector<double>& noiseParameters) const {
  for (const double noiseParameter : noiseParameters) {
    for (std::size_t index = 0; index < encodedLocalizedInfo.size(); ++index) {
      const auto& [circuitLocation, channelIndex] = encodedLocalizedInfo[index];
      std::size_t qubitCount = circuitLocation.qubits.size();
      if (qubitCount == 2 && useTwoQubitChannels &&
          TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
        qubitCount = 2;
      } else {
        qubitCount = 1;
      }
      const double configuredChannelInfidelity = encodedLocalizedWeights[index];
      const double effectiveNoiseParameter = relativeChannelInfidelity ?
          (configuredChannelInfidelity * noiseParameter) :
          configuredChannelInfidelity;
      const std::size_t channelQubitArity = qubitCount;
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity =
          channel().ResolveChannelInfidelity(effectiveNoiseParameter, channelQubitArity, noise.GetPhysicalMetric());
      (void)channel().GetSamplingDistribution(channelInfidelity, channelQubitArity);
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

bool LocalizationBase::RelativeChannelInfidelity() const {
  return relativeChannelInfidelity;
}

bool LocalizationBase::UseTwoQubitChannels() const {
  return useTwoQubitChannels;
}

bool LocalizationBase::Homogeneous() const {
  return homogeneous;
}

std::vector<std::pair<std::size_t, double>> LocalizationBase::LoadFaultDistribution(
    const std::string& filename) const {
  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file: " + filename);
  }

  std::size_t faultCounts;
  file.read(reinterpret_cast<char*>(&faultCounts), sizeof(std::size_t));
  std::vector<std::pair<std::size_t, double>> faultDistribution(faultCounts);
  for (std::size_t i = 0; i < faultCounts; i++) {
    std::size_t faultCount = 0;
    double probability;
    file.read(reinterpret_cast<char*>(&faultCount), sizeof(std::size_t));
    file.read(reinterpret_cast<char*>(&probability), sizeof(double));
    faultDistribution[i] = {faultCount, probability};
  }
  file.close();

  return faultDistribution;
}

void LocalizationBase::SaveFaultDistribution(
    const std::string& filename,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution) const {
  std::ofstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to create file: " + filename);
  }

  std::size_t faultCounts = faultDistribution.size();
  file.write(reinterpret_cast<const char*>(&faultCounts), sizeof(std::size_t));
  for (const auto& [faultCount, probability] : faultDistribution) {
    file.write(reinterpret_cast<const char*>(&faultCount), sizeof(std::size_t));
    file.write(reinterpret_cast<const char*>(&probability), sizeof(double));
  }
  file.close();
}

std::vector<double> LocalizationBase::LoadNoiseParameters(
    const std::string& filename) const {
  std::vector<double> noiseParameters;

  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file: " + filename);
  }

  std::size_t numParameters;
  file.read(reinterpret_cast<char*>(&numParameters), sizeof(std::size_t));
  for (std::size_t i = 0; i < numParameters; i++) {
    double parameter;
    file.read(reinterpret_cast<char*>(&parameter), sizeof(double));
    noiseParameters.push_back(parameter);
  }

  coveredRanges.clear();
  std::size_t rangeSize;
  file.read(reinterpret_cast<char*>(&rangeSize), sizeof(std::size_t));
  for (std::size_t i = 0; i < rangeSize; i++) {
    double infidelity, lowerBound, upperBound;
    file.read(reinterpret_cast<char*>(&infidelity), sizeof(double));
    file.read(reinterpret_cast<char*>(&lowerBound), sizeof(double));
    file.read(reinterpret_cast<char*>(&upperBound), sizeof(double));
    coveredRanges[QuantizeDouble(infidelity)] = {lowerBound, upperBound};
  }

  file.close();

  return noiseParameters;
}

void LocalizationBase::SaveNoiseParameters(
    const std::string& filename,
    const std::vector<double>& data) const {
  std::ofstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file: " + filename);
  }

  std::size_t numParameters = data.size();
  file.write(reinterpret_cast<const char*>(&numParameters), sizeof(std::size_t));
  for (std::size_t i = 0; i < data.size(); i++) {
    double parameter = data[i];
    file.write(reinterpret_cast<const char*>(&parameter), sizeof(double));
  }

  std::size_t rangeSize = coveredRanges.size();
  file.write(reinterpret_cast<const char*>(&rangeSize), sizeof(std::size_t));
  for (const auto& [lane, range] : coveredRanges) {
    const auto& [lowerBound, upperBound] = range;
    const double infidelity = RepresentativeDouble(lane);
    file.write(reinterpret_cast<const char*>(&infidelity), sizeof(double));
    file.write(reinterpret_cast<const char*>(&lowerBound), sizeof(double));
    file.write(reinterpret_cast<const char*>(&upperBound), sizeof(double));
  }

  file.close();
}
