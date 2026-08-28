////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.cpp
/// @brief Internal helper routines used by Experiment implementation.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Experiment/Experiment.hpp>

#include <algorithm>
#include <cmath>
#include <execution>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

void AccumulateExperimentStats(
    ExperimentStats& stats,
    const double trialWeight,
    const double trialExpectation,
    const double trialCountContribution,
    const double configurationAttemptContribution) {
  std::get<0>(stats) += trialWeight;
  std::get<1>(stats) += trialWeight * trialWeight;
  std::get<2>(stats) += trialWeight * trialExpectation;
  std::get<3>(stats) += trialWeight * trialWeight * trialExpectation;
  std::get<4>(stats) += trialWeight * trialWeight * trialExpectation * trialExpectation;
  std::get<5>(stats) += trialCountContribution;
  std::get<6>(stats) += trialExpectation * trialCountContribution;
  std::get<7>(stats) += configurationAttemptContribution;
}

void WriteExperimentStatsToFile(
    const std::filesystem::path& path,
    const ExperimentStats& data) {
  std::ofstream fout(path, std::ios::binary);
  if (!fout.is_open()) {
    throw std::runtime_error("WriteExperimentStatsToFile - Failed to open file: " + path.string());
  }

  fout.write(reinterpret_cast<const char*>(&std::get<0>(data)), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&std::get<1>(data)), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&std::get<2>(data)), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&std::get<3>(data)), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&std::get<4>(data)), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&std::get<5>(data)), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&std::get<6>(data)), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&std::get<7>(data)), sizeof(double));
}

ExperimentStats ReadExperimentStatsFromFile(const std::filesystem::path& path) {
  std::ifstream fin(path, std::ios::binary);
  if (!fin.is_open()) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Failed to open file: " + path.string());
  }

  constexpr std::uintmax_t legacyBatchStatsFileSize = 6 * sizeof(double);
  constexpr std::uintmax_t legacyConfigurationAttemptStatsFileSize = 7 * sizeof(double);
  constexpr std::uintmax_t currentStatsFileSize = 8 * sizeof(double);
  const std::uintmax_t statsFileSize = std::filesystem::file_size(path);
  if (statsFileSize != legacyBatchStatsFileSize &&
      statsFileSize != legacyConfigurationAttemptStatsFileSize &&
      statsFileSize != currentStatsFileSize) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Unexpected stats file size: " + path.string());
  }

  ExperimentStats data = {
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0};
  fin.read(reinterpret_cast<char*>(&std::get<0>(data)), sizeof(double));
  fin.read(reinterpret_cast<char*>(&std::get<1>(data)), sizeof(double));
  fin.read(reinterpret_cast<char*>(&std::get<2>(data)), sizeof(double));
  fin.read(reinterpret_cast<char*>(&std::get<3>(data)), sizeof(double));
  fin.read(reinterpret_cast<char*>(&std::get<4>(data)), sizeof(double));
  fin.read(reinterpret_cast<char*>(&std::get<5>(data)), sizeof(double));
  if (statsFileSize == legacyBatchStatsFileSize) {
    std::get<6>(data) = std::get<2>(data);
  } else if (statsFileSize == legacyConfigurationAttemptStatsFileSize) {
    fin.read(reinterpret_cast<char*>(&std::get<7>(data)), sizeof(double));
    std::get<6>(data) = std::get<2>(data);
  } else if (statsFileSize == currentStatsFileSize) {
    fin.read(reinterpret_cast<char*>(&std::get<6>(data)), sizeof(double));
    fin.read(reinterpret_cast<char*>(&std::get<7>(data)), sizeof(double));
  }
  return data;
}

ExperimentStats SumExperimentStats(
    const std::vector<ExperimentStats>& stats) {
  double s0 = 0.0;
  double s1 = 0.0;
  double s2 = 0.0;
  double s3 = 0.0;
  double s4 = 0.0;
  double s5 = 0.0;
  double s6 = 0.0;
  double s7 = 0.0;

  for (const auto& stat : stats) {
    s0 += std::get<0>(stat);
    s1 += std::get<1>(stat);
    s2 += std::get<2>(stat);
    s3 += std::get<3>(stat);
    s4 += std::get<4>(stat);
    s5 += std::get<5>(stat);
    s6 += std::get<6>(stat);
    s7 += std::get<7>(stat);
  }

  return {s0, s1, s2, s3, s4, s5, s6, s7};
}

void WriteStratifiedRejectionResults(
    const std::filesystem::path& filename,
    const std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>& allResults) {
  std::ofstream out(filename, std::ios::binary);
  if (!out.is_open()) {
    throw std::runtime_error("WriteStratifiedRejectionResults: Failed to open file for writing: " + filename.string());
  }

  std::size_t outerSize = allResults.size();
  out.write(reinterpret_cast<const char*>(&outerSize), sizeof(std::size_t));

  for (const auto& [lane, faultCountMap] : allResults) {
    const double targetChannelInfidelity = RepresentativeDouble(lane);
    out.write(reinterpret_cast<const char*>(&targetChannelInfidelity), sizeof(double));

    std::size_t innerSize = faultCountMap.size();
    out.write(reinterpret_cast<const char*>(&innerSize), sizeof(std::size_t));

    for (const auto& [faultCount, statsTuple] : faultCountMap) {
      out.write(reinterpret_cast<const char*>(&faultCount), sizeof(std::size_t));

      const auto& [
          totalWeightSum,
          totalSqrWeightSum,
          totalWeightExpectSum,
          totalSqrWeightExpectSum,
          totalSqrWeightSqrExpectSum,
          totalNumTrials,
          totalExpectationSum,
          totalConfigurationAttempts] = statsTuple;

      out.write(reinterpret_cast<const char*>(&totalWeightSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&totalSqrWeightSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&totalWeightExpectSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&totalSqrWeightExpectSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&totalSqrWeightSqrExpectSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&totalNumTrials), sizeof(double));
      out.write(reinterpret_cast<const char*>(&totalExpectationSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&totalConfigurationAttempts), sizeof(double));
    }
  }
}

bool StratifiedResultsFileMatchesStatsValueCount(
    const std::filesystem::path& filename,
    const std::size_t statsValueCount) {
  std::ifstream probe(filename, std::ios::binary);
  if (!probe.is_open()) {
    return false;
  }

  const auto fileSize = static_cast<std::streamoff>(std::filesystem::file_size(filename));
  std::size_t outerSize = 0;
  probe.read(reinterpret_cast<char*>(&outerSize), sizeof(std::size_t));
  if (!probe) {
    return false;
  }

  for (std::size_t i = 0; i < outerSize; ++i) {
    double targetChannelInfidelityFromFile = 0.0;
    std::size_t innerSize = 0;
    probe.read(reinterpret_cast<char*>(&targetChannelInfidelityFromFile), sizeof(double));
    probe.read(reinterpret_cast<char*>(&innerSize), sizeof(std::size_t));
    if (!probe) {
      return false;
    }
    const auto recordSize = static_cast<std::streamoff>(
        sizeof(std::size_t) + statsValueCount * sizeof(double));
    const auto skipSize = static_cast<std::streamoff>(innerSize) * recordSize;
    probe.seekg(skipSize, std::ios::cur);
    if (!probe) {
      return false;
    }
  }

  return probe.tellg() == fileSize;
}

std::size_t StratifiedResultsStatsValueCount(
    const std::filesystem::path& filename) {
  if (StratifiedResultsFileMatchesStatsValueCount(filename, 8)) {
    return 8;
  }
  if (StratifiedResultsFileMatchesStatsValueCount(filename, 7)) {
    return 7;
  }
  throw std::runtime_error("ReadStratifiedRejectionResults: Unexpected stats file size: " + filename.string());
}

std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> ReadStratifiedRejectionResults(
    const std::filesystem::path& filename) {
  std::ifstream in(filename, std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("ReadStratifiedRejectionResults: Failed to open file " + filename.string());
  }

  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> allResults;
  const std::size_t statsValueCount = StratifiedResultsStatsValueCount(filename);

  std::size_t outerSize = 0;
  in.read(reinterpret_cast<char*>(&outerSize), sizeof(std::size_t));

  for (std::size_t i = 0; i < outerSize; ++i) {
    double targetChannelInfidelityFromFile = 0.0;
    in.read(reinterpret_cast<char*>(&targetChannelInfidelityFromFile), sizeof(double));
    const std::int64_t lane = QuantizeDouble(targetChannelInfidelityFromFile);

    std::size_t innerSize = 0;
    in.read(reinterpret_cast<char*>(&innerSize), sizeof(std::size_t));

    for (std::size_t j = 0; j < innerSize; ++j) {
      std::size_t faultCount = 0;
      ExperimentStats stats = {
          0.0,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0};

      in.read(reinterpret_cast<char*>(&faultCount), sizeof(std::size_t));
      in.read(reinterpret_cast<char*>(&std::get<0>(stats)), sizeof(double));
      in.read(reinterpret_cast<char*>(&std::get<1>(stats)), sizeof(double));
      in.read(reinterpret_cast<char*>(&std::get<2>(stats)), sizeof(double));
      in.read(reinterpret_cast<char*>(&std::get<3>(stats)), sizeof(double));
      in.read(reinterpret_cast<char*>(&std::get<4>(stats)), sizeof(double));
      in.read(reinterpret_cast<char*>(&std::get<5>(stats)), sizeof(double));
      if (statsValueCount == 7) {
        in.read(reinterpret_cast<char*>(&std::get<7>(stats)), sizeof(double));
        std::get<6>(stats) = std::get<2>(stats);
      } else {
        in.read(reinterpret_cast<char*>(&std::get<6>(stats)), sizeof(double));
        in.read(reinterpret_cast<char*>(&std::get<7>(stats)), sizeof(double));
      }

      allResults[lane][faultCount] = stats;
    }
  }

  return allResults;
}

double EvaluateFixedAsymptoteLogistic(
    const double shiftedFaultCount,
    const double asymptoteTop,
    const double asymptoteBottom,
    const double shiftB,
    const double scaleC,
    const double steepnessG) {
  const double transitionedFaultCount = std::max(0.0, shiftedFaultCount - shiftB);
  const double transitionPower = std::pow(transitionedFaultCount / scaleC, steepnessG);
  const double logisticValue =
      asymptoteBottom + (asymptoteTop - asymptoteBottom) / (1.0 + transitionPower);
  return std::clamp(logisticValue, 0.0, 1.0);
}

void LogisticFixedAsymptotes(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context) {
  auto* asymptotes = static_cast<double*>(context);
  ordinate = EvaluateFixedAsymptoteLogistic(
      abscissa[0],
      asymptotes[0],
      asymptotes[1],
      coeffs[0],
      coeffs[1],
      coeffs[2]);
}

void ProjectedOrderLogisticObjective(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    void* context) {
  auto* fitContext = static_cast<ProjectedOrderFitContext*>(context);
  const double shiftB = parameters[0];
  const double scaleC = parameters[1];
  const double steepnessG = parameters[2];

  std::vector<double> logChannelInfidelities;
  std::vector<double> logLogicalInfidelities;
  std::vector<double> orderWeights;
  logChannelInfidelities.reserve(fitContext->projectedFaultDistributions.size());
  logLogicalInfidelities.reserve(fitContext->projectedFaultDistributions.size());
  orderWeights.reserve(fitContext->projectedFaultDistributions.size());

  for (const auto& [channelInfidelity, faultDistribution] : fitContext->projectedFaultDistributions) {
    if (!(channelInfidelity > 0.0)) {
      continue;
    }

    double projectedFidelity = 0.0;
    double expectedFaultCount = 0.0;
    for (const auto& [faultCount, probability] : faultDistribution) {
      const double fidelity = (faultCount <= fitContext->shiftFaultCountLeft)
          ? fitContext->asymptoteTop
          : EvaluateFixedAsymptoteLogistic(
                faultCount - fitContext->shiftFaultCountLeft,
                fitContext->asymptoteTop,
                fitContext->asymptoteBottom,
                shiftB,
                scaleC,
                steepnessG);
      projectedFidelity += probability * fidelity;
      expectedFaultCount += probability * faultCount;
    }

    const double logicalInfidelity = std::max(
        fitContext->asymptoteTop - projectedFidelity,
        std::numeric_limits<double>::epsilon());
    logChannelInfidelities.push_back(std::log(channelInfidelity));
    logLogicalInfidelities.push_back(std::log(logicalInfidelity));
    orderWeights.push_back(std::exp(-expectedFaultCount));
  }

  const double maximumOrderWeight = orderWeights.empty()
      ? 0.0
      : *std::max_element(orderWeights.begin(), orderWeights.end());
  if (maximumOrderWeight > 0.0) {
    for (double& orderWeight : orderWeights) {
      orderWeight /= maximumOrderWeight;
    }
  }

  double orderWeightSum = 0.0;
  double weightedLogChannelMean = 0.0;
  double weightedLogLogicalMean = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < logChannelInfidelities.size(); ++laneIndex) {
    orderWeightSum += orderWeights[laneIndex];
    weightedLogChannelMean += orderWeights[laneIndex] * logChannelInfidelities[laneIndex];
    weightedLogLogicalMean += orderWeights[laneIndex] * logLogicalInfidelities[laneIndex];
  }

  double projectedOrder = 0.0;
  if ((logChannelInfidelities.size() >= 2) && (orderWeightSum > 0.0)) {
    weightedLogChannelMean /= orderWeightSum;
    weightedLogLogicalMean /= orderWeightSum;
    double weightedCovariance = 0.0;
    double weightedChannelVariance = 0.0;
    for (std::size_t laneIndex = 0; laneIndex < logChannelInfidelities.size(); ++laneIndex) {
      const double centeredChannel =
          logChannelInfidelities[laneIndex] - weightedLogChannelMean;
      const double centeredLogical =
          logLogicalInfidelities[laneIndex] - weightedLogLogicalMean;
      weightedCovariance += orderWeights[laneIndex] * centeredChannel * centeredLogical;
      weightedChannelVariance += orderWeights[laneIndex] * centeredChannel * centeredChannel;
    }
    if (weightedChannelVariance > std::numeric_limits<double>::epsilon()) {
      projectedOrder = weightedCovariance / weightedChannelVariance;
    }
  }

  double dataObjective = 0.0;
  for (std::size_t rowIndex = 0; rowIndex < fitContext->faultCounts.size(); ++rowIndex) {
    const std::size_t faultCount = fitContext->faultCounts[rowIndex];
    const double fittedFidelity = (faultCount <= fitContext->shiftFaultCountLeft)
        ? fitContext->asymptoteTop
        : EvaluateFixedAsymptoteLogistic(
              faultCount - fitContext->shiftFaultCountLeft,
              fitContext->asymptoteTop,
              fitContext->asymptoteBottom,
              shiftB,
              scaleC,
              steepnessG);
    const double residual = fittedFidelity - fitContext->observedFidelities[rowIndex];
    dataObjective += fitContext->squaredResidualWeights[rowIndex] * residual * residual;
  }

  double endpointExcess = 0.0;
  const double transitionAmplitude = fitContext->asymptoteTop - fitContext->asymptoteBottom;
  if (fitContext->enforceEndpoint &&
      (std::abs(transitionAmplitude) > std::numeric_limits<double>::epsilon())) {
    const double shiftedEndpoint = (fitContext->endpointFaultCount > fitContext->shiftFaultCountLeft)
        ? fitContext->endpointFaultCount - fitContext->shiftFaultCountLeft
        : 0.0;
    const double endpointFidelity = EvaluateFixedAsymptoteLogistic(
        shiftedEndpoint,
        fitContext->asymptoteTop,
        fitContext->asymptoteBottom,
        shiftB,
        scaleC,
        steepnessG);
    endpointExcess = std::clamp(
        (endpointFidelity - fitContext->asymptoteBottom) / transitionAmplitude,
        0.0,
        1.0);
  }

  values[0] = dataObjective;
  values[1] =
      (projectedOrder - fitContext->targetOrder) / fitContext->projectedOrderTolerance;
  values[2] = endpointExcess / fitContext->endpointExcessLimit;
}

void ValidateConfidenceBandContainsMean(
    const std::string& context,
    const std::size_t faultCount,
    const double mean,
    const double lowerCI,
    const double upperCI) {
  constexpr double tolerance = 1e-12;
  if (!std::isfinite(mean) || !std::isfinite(lowerCI) || !std::isfinite(upperCI) ||
      lowerCI > upperCI + tolerance ||
      mean < lowerCI - tolerance ||
      mean > upperCI + tolerance) {
    std::ostringstream message;
    message << context
            << ": invalid confidence band at fault count " << faultCount
            << " (mean=" << mean
            << ", lowerCI=" << lowerCI
            << ", upperCI=" << upperCI << ")";
    throw std::runtime_error(message.str());
  }
}

bool InvertInformationMatrix(
    const Eigen::Matrix3d& information,
    Eigen::Matrix3d& covariance) {
  double trace = 0.0;
  for (Eigen::Index i = 0; i < 3; ++i) {
    trace += std::max(0.0, information(i, i));
  }
  const double averageDiagonal = std::max(trace / 3.0, 1.0);
  for (const double ridgeScale : {1e-10, 1e-9, 1e-8, 1e-7, 1e-6}) {
    Eigen::Matrix3d regularized = information;
    const double ridge = ridgeScale * averageDiagonal;
    for (Eigen::Index i = 0; i < 3; ++i) {
      regularized(i, i) += ridge;
    }
    const Eigen::FullPivLU<Eigen::Matrix3d> decomposition(regularized);
    if (!decomposition.isInvertible()) {
      continue;
    }
    covariance = decomposition.inverse();
    if (covariance.allFinite()) {
      return true;
    }
  }
  return false;
}

int ClassifyFaultStratum(
    const double mean,
    const double variance,
    const double idealLogicalSuccess,
    const bool canonicalEndpointOnly) {
  const double varianceTolerance = VARIANCE_GIVE_UP_CEILING;
  constexpr double pinTolerance = 1e-6;
  constexpr double idealTolerance = 1e-3;
  constexpr double highVarianceFraction = 0.25;

  const bool lowVariance = variance < varianceTolerance;
  if (canonicalEndpointOnly) {
    const bool nearZero = std::abs(mean) <= ANCHOR_MEAN_MATCH_TOLERANCE;
    const bool nearHalf = std::abs(mean - 0.5) <= ANCHOR_MEAN_MATCH_TOLERANCE;
    const bool nearOne = std::abs(mean - 1.0) <= ANCHOR_MEAN_MATCH_TOLERANCE;
    if (lowVariance && (nearZero || nearOne)) {
      return 1;
    }
    if (lowVariance && nearHalf) {
      return 2;
    }
    return 3;
  }

  const bool pinnedAtZeroOrOne = mean < pinTolerance || mean > 1.0 - pinTolerance;
  if (lowVariance && pinnedAtZeroOrOne) {
    return 1;
  }
  if (!lowVariance && pinnedAtZeroOrOne) {
    return 3;
  }

  const bool nearIdeal = std::abs(mean - idealLogicalSuccess) < idealTolerance;
  if (lowVariance && nearIdeal) {
    return 2;
  }

  const double binomialScale = mean * (1.0 - mean);
  if (!pinnedAtZeroOrOne && binomialScale > 0.0 &&
      variance > highVarianceFraction * binomialScale) {
    return 3;
  }

  if (lowVariance && !pinnedAtZeroOrOne) {
    return 2;
  }

  return 0;
}

double StratifiedMean(
    const std::function<std::tuple<double, double>(std::size_t)>& predictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution) {
  auto sortedFaultDistribution = faultDistribution;
  std::sort(sortedFaultDistribution.begin(), sortedFaultDistribution.end(),
      [](const auto& left, const auto& right) { return left.second > right.second; });

  double stratifiedMean = 0.0;
  for (const auto& [faultCount, faultProbability] : sortedFaultDistribution) {
    const auto [faultCountMean, faultCountVariance] = predictor(faultCount);
    (void)(faultCountVariance);
    stratifiedMean += faultCountMean * faultProbability;
  }
  return stratifiedMean;
}

bool MeanMatchesAnchor(
    const double mean,
    const double variance,
    const double anchorMean,
    const double anchorVariance,
    const double confidenceLevel,
    const double convergenceThreshold,
    const bool anchorAssumedHalf) {
  if (anchorAssumedHalf) {
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const double halfCI = zScore * std::sqrt(std::max(0.0, variance));
    return mean - halfCI <= 0.5 && 0.5 <= mean + halfCI;
  }

  const double absoluteChange = std::abs(mean - anchorMean);
  const double uncertaintyChange = NormalDistributionQuantile(confidenceLevel) *
      (std::sqrt(std::max(0.0, variance)) + std::sqrt(std::max(0.0, anchorVariance)));
  const double relativeScale = std::max(
      std::max(std::abs(mean), std::abs(anchorMean)),
      CONVERGENCE_RELATIVE_FLOOR);
  return absoluteChange <= ANCHOR_MEAN_MATCH_TOLERANCE ||
      absoluteChange <= uncertaintyChange ||
      absoluteChange / relativeScale <= convergenceThreshold;
}

std::pair<bool, std::size_t> LargestNonMatchingFaultCountBelowHigh(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::set<std::size_t>& sampledFaultCounts,
    const std::size_t highFaultCount,
    const double anchorMean,
    const double anchorVariance,
    const double confidenceLevel,
    const double convergenceThreshold,
    const bool anchorAssumedHalf) {
  bool found = false;
  std::size_t largestNonMatching = 0;
  for (const std::size_t faultCount : sampledFaultCounts) {
    if (faultCount >= highFaultCount) {
      continue;
    }
    const auto faultIt = faultData.find(faultCount);
    if (faultIt == faultData.end()) {
      continue;
    }
    const auto [mean, variance] = faultIt->second;
    if (!MeanMatchesAnchor(mean, variance, anchorMean, anchorVariance, confidenceLevel, convergenceThreshold, anchorAssumedHalf) &&
        (!found || faultCount > largestNonMatching)) {
      found = true;
      largestNonMatching = faultCount;
    }
  }
  return {found, largestNonMatching};
}

std::pair<bool, std::size_t> SmallestMatchingFaultCountBelowHigh(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::set<std::size_t>& sampledFaultCounts,
    const std::size_t highFaultCount,
    const double anchorMean,
    const double anchorVariance,
    const double confidenceLevel,
    const double convergenceThreshold,
    const bool anchorAssumedHalf) {
  bool found = false;
  std::size_t smallestMatching = 0;
  for (const std::size_t faultCount : sampledFaultCounts) {
    if (faultCount >= highFaultCount) {
      continue;
    }
    const auto faultIt = faultData.find(faultCount);
    if (faultIt == faultData.end()) {
      continue;
    }
    const auto [mean, variance] = faultIt->second;
    if (MeanMatchesAnchor(mean, variance, anchorMean, anchorVariance, confidenceLevel, convergenceThreshold, anchorAssumedHalf) &&
        (!found || faultCount < smallestMatching)) {
      found = true;
      smallestMatching = faultCount;
    }
  }
  return {found, smallestMatching};
}

void AccumulateTrialStats(
    ExperimentStats& stats,
    const double trialWeight,
    const double trialExpectation,
    const double trialCountContribution) {
  AccumulateExperimentStats(
      stats,
      trialWeight,
      trialExpectation,
      trialCountContribution);
}

void AppendImportTrialBatch(
    std::vector<TrialData>& trialBatch,
    const bool hasRejectTargets,
    const std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
    std::vector<double>& trialWeight,
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat) {
  if (trialBatch.empty()) {
    return;
  }
  const std::size_t baseRow = trialWeight.size();
  const std::size_t batchRows = trialBatch.size();
  trialWeight.resize(baseRow + batchRows);
  trialExpectation.resize(baseRow + batchRows);
  configurationAccepted.resize(baseRow + batchRows, 1);
  if (hasRejectTargets) {
    referenceEventLogProbabilities.resize(baseRow + batchRows);
    targetEventLogProbabilitiesFlat.resize((baseRow + batchRows) * rejectCount);
  }

  double referenceAllIdentityLogProbability = 1.0;
  std::vector<double> targetAllIdentityLogProbabilities;
  if (hasRejectTargets) {
    referenceAllIdentityLogProbability =
        localization.GetAllIdentityLogProbability(noise, referanceNoiseParameter);
    targetAllIdentityLogProbabilities.resize(rejectCount);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetAllIdentityLogProbabilities[j] =
          localization.GetAllIdentityLogProbability(noise, rejectTargets[j]);
    }
  }

  std::vector<std::size_t> rowIndex(batchRows);
  std::iota(rowIndex.begin(), rowIndex.end(), 0);
  std::for_each(std::execution::par_unseq, rowIndex.begin(), rowIndex.end(), [&](const std::size_t localRow) {
    const std::size_t row = baseRow + localRow;
    const TrialData& trial = trialBatch[localRow];
    trialWeight[row] = trial.trialWeight;
    trialExpectation[row] = trial.trialExpectation;
    if (!hasRejectTargets) {
      return;
    }
    referenceEventLogProbabilities[row] = localization.GetEventLogProbability(
        noise,
        referanceNoiseParameter,
        trial,
        referenceAllIdentityLogProbability);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetEventLogProbabilitiesFlat[row * rejectCount + j] =
          localization.GetEventLogProbability(
              noise,
              rejectTargets[j],
              trial,
              targetAllIdentityLogProbabilities[j]);
    }
  });
  trialBatch.clear();
}

void AppendImportRejectedConfigurationBatch(
    std::vector<SampledFaultConfiguration>& configurationBatch,
    const std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
    std::vector<double>& trialWeight,
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat) {
  if (configurationBatch.empty()) {
    return;
  }
  const std::size_t baseRow = trialWeight.size();
  const std::size_t batchRows = configurationBatch.size();
  trialWeight.resize(baseRow + batchRows, 0.0);
  trialExpectation.resize(baseRow + batchRows, 0.0);
  configurationAccepted.resize(baseRow + batchRows, 0);
  referenceEventLogProbabilities.resize(baseRow + batchRows);
  targetEventLogProbabilitiesFlat.resize((baseRow + batchRows) * rejectCount);

  const double referenceAllIdentityLogProbability =
      localization.GetAllIdentityLogProbability(noise, referanceNoiseParameter);
  std::vector<double> targetAllIdentityLogProbabilities(rejectCount);
  for (std::size_t j = 0; j < rejectCount; ++j) {
    targetAllIdentityLogProbabilities[j] =
        localization.GetAllIdentityLogProbability(noise, rejectTargets[j]);
  }

  std::vector<std::size_t> rowIndex(batchRows);
  std::iota(rowIndex.begin(), rowIndex.end(), 0);
  std::for_each(std::execution::par_unseq, rowIndex.begin(), rowIndex.end(), [&](const std::size_t localRow) {
    const std::size_t row = baseRow + localRow;
    const auto& configuration = configurationBatch[localRow];
    referenceEventLogProbabilities[row] = localization.GetEventLogProbability(
        noise,
        referanceNoiseParameter,
        configuration,
        referenceAllIdentityLogProbability);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetEventLogProbabilitiesFlat[row * rejectCount + j] =
          localization.GetEventLogProbability(
              noise,
              rejectTargets[j],
              configuration,
              targetAllIdentityLogProbabilities[j]);
    }
  });
  configurationBatch.clear();
}

std::vector<double> ComputeImportRejectionCutoffs(
    const std::size_t rowCount,
    const std::size_t rejectCount,
    const double massCoverage,
    const std::vector<double>& referenceEventLogProbabilities,
    const std::vector<double>& targetEventLogProbabilitiesFlat) {
  std::vector<double> logImportRejectionCutoffs(rejectCount, -std::numeric_limits<double>::infinity());
  std::vector<std::size_t> targetIndex(rejectCount);
  std::iota(targetIndex.begin(), targetIndex.end(), 0);

  std::for_each(std::execution::par_unseq, targetIndex.begin(), targetIndex.end(), [&](const std::size_t j) {
    std::vector<double> logWeights;
    logWeights.reserve(rowCount);
    double maxLogW = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < rowCount; ++i) {
      const double referenceLogProbability =
          referenceEventLogProbabilities[i];
      const double targetLogProbability =
          targetEventLogProbabilitiesFlat[i * rejectCount + j];
      if (referenceLogProbability ==
              -std::numeric_limits<double>::infinity() ||
          targetLogProbability ==
              -std::numeric_limits<double>::infinity()) {
        continue;
      }
      const double lw =
          targetLogProbability - referenceLogProbability;
      logWeights.push_back(lw);
      maxLogW = std::max(maxLogW, lw);
    }
    if (logWeights.empty()) {
      return;
    }
    std::sort(logWeights.begin(), logWeights.end());
    double sumW = 0.0;
    std::vector<double> stableW(logWeights.size());
    for (std::size_t i = 0; i < logWeights.size(); ++i) {
      stableW[i] = std::exp(logWeights[i] - maxLogW);
      sumW += stableW[i];
    }
    if (!(sumW > 0.0)) {
      return;
    }
    double cumulative = 0.0;
    for (std::size_t i = 0; i < logWeights.size(); ++i) {
      cumulative += stableW[i] / sumW;
      if (cumulative >= massCoverage) {
        logImportRejectionCutoffs[j] = logWeights[i];
        return;
      }
    }
    logImportRejectionCutoffs[j] = logWeights.back();
  });

  return logImportRejectionCutoffs;
}

std::vector<ExperimentStats> AccumulateImportRejectionStats(
    const std::size_t rowCount,
    const std::size_t rejectCount,
    const std::vector<double>& logImportRejectionCutoffs,
    const std::vector<double>& referenceEventLogProbabilities,
    const std::vector<double>& targetEventLogProbabilitiesFlat,
    const std::vector<double>& trialWeight,
    const std::vector<double>& trialExpectation,
    const std::vector<std::uint8_t>& configurationAccepted,
    const bool countConfigurationAttempts) {
  std::vector<ExperimentStats> rejectStats(rejectCount, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  std::vector<std::size_t> targetIndex(rejectCount);
  std::iota(targetIndex.begin(), targetIndex.end(), 0);

  std::for_each(std::execution::par_unseq, targetIndex.begin(), targetIndex.end(), [&](const std::size_t j) {
    if (logImportRejectionCutoffs[j] ==
        -std::numeric_limits<double>::infinity()) {
      return;
    }
    thread_local std::mt19937_64 rng([] {
      std::random_device rd;
      return std::mt19937_64(rd());
    }());
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    auto localStats = ExperimentStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < rowCount; ++i) {
      const double referenceLogProbability =
          referenceEventLogProbabilities[i];
      const double targetLogProbability =
          targetEventLogProbabilitiesFlat[i * rejectCount + j];
      if (referenceLogProbability ==
              -std::numeric_limits<double>::infinity() ||
          targetLogProbability ==
              -std::numeric_limits<double>::infinity()) {
        continue;
      }
      const double logW =
          targetLogProbability - referenceLogProbability;
      if (logW > logImportRejectionCutoffs[j]) {
        continue;
      }
      const double acceptProbability = std::exp(logW - logImportRejectionCutoffs[j]);
      if (uniform(rng) <= acceptProbability) {
        if (configurationAccepted[i] != 0) {
          AccumulateExperimentStats(
              localStats,
              trialWeight[i],
              trialExpectation[i],
              1.0,
              countConfigurationAttempts ? 1.0 : 0.0);
        } else if (countConfigurationAttempts) {
          std::get<7>(localStats) += 1.0;
        }
      }
    }
    rejectStats[j] = localStats;
  });

  return rejectStats;
}
