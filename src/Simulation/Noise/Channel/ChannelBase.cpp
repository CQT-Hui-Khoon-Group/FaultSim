////////////////////////////////////////////////////////////
/// @file ChannelBase.cpp
/// @brief Implementation of the ChannelBase class for quantum noise channel implementations.
///
/// This file contains the implementation of the ChannelBase class, which serves as the 
/// foundational abstract base class for all quantum noise channel implementations used
/// within FaultSim. ChannelBase manages caching,
/// file-based storage, infidelity computations, Kraus operator management, and 
/// optimized sampling distribution construction.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ChannelBase.hpp"

namespace {

constexpr double STABLE_DISTRIBUTION_REFERENCE_INFIDELITY = 1e-3;
constexpr double MINIMUM_STABLE_DISTRIBUTION_INFIDELITY = 1e-8;
constexpr double MAXIMUM_STABLE_DISTRIBUTION_INFIDELITY = 1e-1;
constexpr std::size_t STABLE_DISTRIBUTION_VALIDATION_RESOLUTION = 33;
constexpr double STABLE_DISTRIBUTION_SUPPORT_THRESHOLD = 1e-15;
constexpr double STABLE_DISTRIBUTION_RELATION_THRESHOLD = 1e-12;
constexpr double STABLE_DISTRIBUTION_L1_FACTOR = 1.05;
constexpr std::size_t MAXIMUM_DISTRIBUTION_LABEL_LENGTH = 1U << 20U;
constexpr std::size_t MAXIMUM_DISTRIBUTION_ENTRY_COUNT = 1U << 20U;

bool IsFiniteSerializedDouble(
    double value) {
  constexpr std::uint64_t exponentMask =
      0x7ff0000000000000ULL;
  return (std::bit_cast<std::uint64_t>(value) &
          exponentMask) !=
      exponentMask;
}

std::unordered_map<std::string, double> LoadDistributionMap(
    const std::filesystem::path& filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    throw std::runtime_error(
        "LoadDistributionMap: unable to open " +
        filePath.string() + ".");
  }

  std::size_t mapSize = 0;
  if (!file.read(
          reinterpret_cast<char*>(&mapSize),
          sizeof(std::size_t)) ||
      mapSize > MAXIMUM_DISTRIBUTION_ENTRY_COUNT) {
    throw std::runtime_error(
        "LoadDistributionMap: invalid entry count in " +
        filePath.string() + ".");
  }

  std::unordered_map<std::string, double> distribution;
  distribution.reserve(mapSize);
  for (std::size_t entryIndex = 0;
       entryIndex < mapSize;
       ++entryIndex) {
    std::size_t nameLength = 0;
    if (!file.read(
            reinterpret_cast<char*>(&nameLength),
            sizeof(std::size_t)) ||
        nameLength == 0 ||
        nameLength > MAXIMUM_DISTRIBUTION_LABEL_LENGTH) {
      throw std::runtime_error(
          "LoadDistributionMap: invalid label length in " +
          filePath.string() + ".");
    }

    std::string name(nameLength, ' ');
    if (!file.read(name.data(), nameLength)) {
      throw std::runtime_error(
          "LoadDistributionMap: truncated label in " +
          filePath.string() + ".");
    }

    double value = 0.0;
    if (!file.read(
            reinterpret_cast<char*>(&value),
            sizeof(double)) ||
        !IsFiniteSerializedDouble(value)) {
      throw std::runtime_error(
          "LoadDistributionMap: invalid value in " +
          filePath.string() + ".");
    }

    if (!distribution.emplace(std::move(name), value).second) {
      throw std::runtime_error(
          "LoadDistributionMap: duplicate label in " +
          filePath.string() + ".");
    }
  }

  char trailingByte = 0;
  if (file.read(&trailingByte, 1)) {
    throw std::runtime_error(
        "LoadDistributionMap: unexpected trailing data in " +
        filePath.string() + ".");
  }
  if (!file.eof()) {
    throw std::runtime_error(
        "LoadDistributionMap: failed while validating " +
        filePath.string() + ".");
  }

  return distribution;
}

void SaveDistributionMap(
    const std::filesystem::path& filePath,
    const std::unordered_map<std::string, double>& distribution) {
  std::filesystem::create_directories(
      filePath.parent_path());
  const std::filesystem::path temporaryPath =
      filePath.string() + ".tmp";

  {
    std::ofstream file(
        temporaryPath,
        std::ios::binary |
            std::ios::trunc);
    if (!file) {
      throw std::runtime_error(
          "SaveDistributionMap: unable to open " +
          temporaryPath.string() + ".");
    }

    const std::size_t mapSize =
        distribution.size();
    file.write(
        reinterpret_cast<const char*>(&mapSize),
        sizeof(std::size_t));
    for (const auto& [name, value] :
         distribution) {
      if (name.empty() ||
          name.size() >
              MAXIMUM_DISTRIBUTION_LABEL_LENGTH ||
          !IsFiniteSerializedDouble(value)) {
        throw std::runtime_error(
            "SaveDistributionMap: invalid distribution entry.");
      }

      const std::size_t nameLength =
          name.size();
      file.write(
          reinterpret_cast<const char*>(&nameLength),
          sizeof(std::size_t));
      file.write(
          name.data(),
          CheckedIntegerCast<std::streamsize>(
              nameLength,
              "SaveDistributionMap label length"));
      file.write(
          reinterpret_cast<const char*>(&value),
          sizeof(double));
    }
    file.flush();
    if (!file) {
      throw std::runtime_error(
          "SaveDistributionMap: failed to write " +
          temporaryPath.string() + ".");
    }
  }

  std::error_code renameError;
  std::filesystem::rename(
      temporaryPath,
      filePath,
      renameError);
  if (renameError) {
    std::error_code cleanupError;
    std::filesystem::remove(
        temporaryPath,
        cleanupError);
    throw std::runtime_error(
        "SaveDistributionMap: failed to replace " +
        filePath.string() + ": " +
        renameError.message() + ".");
  }
}

std::vector<std::string> SortedNonidentityLabels(
    const std::unordered_map<std::string, double>& distribution) {
  std::vector<std::string> labels;
  labels.reserve(distribution.size());
  for (const auto& [label, _] :
       distribution) {
    if (label != "I") {
      labels.push_back(label);
    }
  }
  std::sort(
      labels.begin(),
      labels.end());
  return labels;
}

Eigen::MatrixXd BuildAffineChannelMatrix(
    const std::vector<std::string>& labels,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  if (labels.empty()) {
    return Eigen::MatrixXd();
  }

  const Eigen::Index numPTMEntries =
      basisChannelPTMs.at(
          labels.front()).size();
  Eigen::MatrixXd affineMatrix(
      numPTMEntries + 1,
      CheckedIntegerCast<Eigen::Index>(
          labels.size(),
          "BuildAffineChannelMatrix label count"));
  for (std::size_t labelIndex = 0;
       labelIndex < labels.size();
       ++labelIndex) {
    affineMatrix.col(
        CheckedIntegerCast<Eigen::Index>(
            labelIndex,
            "BuildAffineChannelMatrix label index"))
        .head(numPTMEntries) =
        basisChannelPTMs.at(
            labels[labelIndex])
            .reshaped(
                numPTMEntries,
                1);
    affineMatrix(
        numPTMEntries,
        CheckedIntegerCast<Eigen::Index>(
            labelIndex,
            "BuildAffineChannelMatrix normalization index")) =
        1.0;
  }
  return affineMatrix;
}

std::vector<std::string> FindNonadjustableLabels(
    const std::unordered_map<std::string, double>& distribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  const std::vector<std::string> labels =
      SortedNonidentityLabels(
          distribution);
  if (labels.empty()) {
    return {};
  }

  const Eigen::MatrixXd affineMatrix =
      BuildAffineChannelMatrix(
          labels,
          basisChannelPTMs);
  Eigen::FullPivLU<Eigen::MatrixXd>
      decomposition(
          affineMatrix);
  decomposition.setThreshold(1e-10);
  const Eigen::MatrixXd kernel =
      decomposition.kernel();

  std::vector<std::string>
      nonadjustableLabels;
  for (std::size_t labelIndex = 0;
       labelIndex < labels.size();
       ++labelIndex) {
    const Eigen::Index rowIndex =
        CheckedIntegerCast<Eigen::Index>(
            labelIndex,
            "FindNonadjustableLabels row index");
    if (kernel.cols() == 0 ||
        kernel.row(rowIndex).norm() <=
            1e-10) {
      nonadjustableLabels.push_back(
          labels[labelIndex]);
    }
  }
  return nonadjustableLabels;
}

std::vector<double> SolveWeightedAffineRelation(
    const std::string& targetLabel,
    const std::vector<std::string>& candidateLabels,
    const std::vector<double>& objectiveWeights,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  if (candidateLabels.empty() ||
      candidateLabels.size() !=
          objectiveWeights.size()) {
    throw std::invalid_argument(
        "SolveWeightedAffineRelation: invalid relation candidates.");
  }

  const Eigen::MatrixXd& targetPTM =
      basisChannelPTMs.at(
          targetLabel);
  const Eigen::Index numPTMEntries =
      targetPTM.size();
  const int numCandidates =
      CheckedIntegerCast<int>(
          candidateLabels.size(),
          "SolveWeightedAffineRelation candidate count");
  const int numVariables =
      2 * numCandidates;

  CoinPackedMatrix matrix(
      false,
      0,
      0);
  matrix.setDimensions(
      0,
      numVariables);
  std::vector<double> rhs(
      CheckedIntegerCast<std::size_t>(
          numPTMEntries + 1,
          "SolveWeightedAffineRelation row count"),
      0.0);
  const Eigen::VectorXd targetVector =
      targetPTM.reshaped(
          numPTMEntries,
          1);
  for (Eigen::Index entryIndex = 0;
       entryIndex < numPTMEntries;
       ++entryIndex) {
    CoinPackedVector row;
    for (int candidateIndex = 0;
         candidateIndex < numCandidates;
         ++candidateIndex) {
      const double value =
          basisChannelPTMs.at(
              candidateLabels[
                  CheckedIntegerCast<std::size_t>(
                      candidateIndex,
                      "SolveWeightedAffineRelation candidate index")])
              .reshaped(
                  numPTMEntries,
                  1)(
                  entryIndex);
      if (value != 0.0) {
        row.insert(
            2 * candidateIndex,
            value);
        row.insert(
            2 * candidateIndex + 1,
            -value);
      }
    }
    matrix.appendRow(row);
    rhs[
        CheckedIntegerCast<std::size_t>(
            entryIndex,
            "SolveWeightedAffineRelation rhs index")] =
        targetVector(entryIndex);
  }

  CoinPackedVector normalizationRow;
  for (int candidateIndex = 0;
       candidateIndex < numCandidates;
       ++candidateIndex) {
    normalizationRow.insert(
        2 * candidateIndex,
        1.0);
    normalizationRow.insert(
        2 * candidateIndex + 1,
        -1.0);
  }
  matrix.appendRow(
      normalizationRow);
  rhs.back() = 1.0;

  std::vector<double> objective(
      CheckedIntegerCast<std::size_t>(
          numVariables,
          "SolveWeightedAffineRelation variable count"));
  std::vector<double> lowerBounds(
      objective.size(),
      0.0);
  std::vector<double> upperBounds(
      objective.size(),
      COIN_DBL_MAX);
  for (int candidateIndex = 0;
       candidateIndex < numCandidates;
       ++candidateIndex) {
    const double weight =
        objectiveWeights[
            CheckedIntegerCast<std::size_t>(
                candidateIndex,
                "SolveWeightedAffineRelation objective index")];
    objective[
        CheckedIntegerCast<std::size_t>(
            2 * candidateIndex,
            "SolveWeightedAffineRelation positive objective index")] =
        weight;
    objective[
        CheckedIntegerCast<std::size_t>(
            2 * candidateIndex + 1,
            "SolveWeightedAffineRelation negative objective index")] =
        weight;
  }

  ClpSimplex model;
  model.setLogLevel(0);
  model.setPrimalTolerance(1e-9);
  model.loadProblem(
      matrix,
      lowerBounds.data(),
      upperBounds.data(),
      objective.data(),
      rhs.data(),
      rhs.data());
  model.primal();
  if (model.status() != 0 ||
      model.problemStatus() != 0) {
    model.dual();
  }
  if (model.status() != 0 ||
      model.problemStatus() != 0 ||
      model.primalColumnSolution() ==
          nullptr) {
    throw std::runtime_error(
        "SolveWeightedAffineRelation: no exact affine relation was found for " +
        targetLabel + ".");
  }

  const double* solution =
      model.primalColumnSolution();
  std::vector<double> coefficients(
      candidateLabels.size(),
      0.0);
  for (int candidateIndex = 0;
       candidateIndex < numCandidates;
       ++candidateIndex) {
    coefficients[
        CheckedIntegerCast<std::size_t>(
            candidateIndex,
            "SolveWeightedAffineRelation result index")] =
        solution[2 * candidateIndex] -
        solution[2 * candidateIndex + 1];
  }

  const Eigen::MatrixXd affineMatrix =
      BuildAffineChannelMatrix(
          candidateLabels,
          basisChannelPTMs);
  Eigen::VectorXd affineTarget(
      numPTMEntries + 1);
  affineTarget.head(
      numPTMEntries) =
      targetVector;
  affineTarget(
      numPTMEntries) =
      1.0;
  const Eigen::Map<const Eigen::VectorXd>
      coefficientVector(
          coefficients.data(),
          CheckedIntegerCast<Eigen::Index>(
              coefficients.size(),
              "SolveWeightedAffineRelation coefficient count"));
  const double residual =
      (affineMatrix *
           coefficientVector -
       affineTarget)
          .norm();
  if (!std::isfinite(residual) ||
      residual >
          1e-10 *
              std::max(
                  1.0,
                  affineTarget.norm())) {
    throw std::runtime_error(
        "SolveWeightedAffineRelation: relation validation failed for " +
        targetLabel + ".");
  }

  return coefficients;
}

std::unordered_map<std::string, double>
FindCompactAffineRelation(
    const std::string& targetLabel,
    const std::unordered_map<std::string, double>& currentDistribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  std::vector<std::string> candidateLabels;
  candidateLabels.reserve(
      basisChannelPTMs.size());
  for (const auto& [label, _] :
       basisChannelPTMs) {
    if (label != "I" &&
        label != targetLabel) {
      candidateLabels.push_back(
          label);
    }
  }
  std::sort(
      candidateLabels.begin(),
      candidateLabels.end());

  std::vector<double> objectiveWeights(
      candidateLabels.size(),
      1.0);
  for (std::size_t candidateIndex = 0;
       candidateIndex <
           candidateLabels.size();
       ++candidateIndex) {
    if (currentDistribution.contains(
            candidateLabels[
                candidateIndex])) {
      objectiveWeights[
          candidateIndex] =
          1e-3;
    }
  }

  std::vector<double> coefficients =
      SolveWeightedAffineRelation(
          targetLabel,
          candidateLabels,
          objectiveWeights,
          basisChannelPTMs);

  std::vector<std::string>
      reducedCandidateLabels;
  for (std::size_t candidateIndex = 0;
       candidateIndex <
           candidateLabels.size();
       ++candidateIndex) {
    if (currentDistribution.contains(
            candidateLabels[
                candidateIndex]) ||
        std::abs(
            coefficients[
                candidateIndex]) >
            STABLE_DISTRIBUTION_RELATION_THRESHOLD) {
      reducedCandidateLabels.push_back(
          candidateLabels[
              candidateIndex]);
    }
  }

  std::unordered_set<std::string>
      priorNewSupport;
  for (std::size_t iteration = 0;
       iteration < 5;
       ++iteration) {
    std::vector<double> reducedWeights(
        reducedCandidateLabels.size(),
        1.0);
    for (std::size_t candidateIndex = 0;
         candidateIndex <
             reducedCandidateLabels.size();
         ++candidateIndex) {
      const std::string& label =
          reducedCandidateLabels[
              candidateIndex];
      if (currentDistribution.contains(
              label)) {
        reducedWeights[
            candidateIndex] =
            1e-3;
      } else {
        const auto fullLabelIt =
            std::lower_bound(
                candidateLabels.begin(),
                candidateLabels.end(),
                label);
        const std::size_t fullIndex =
            CheckedIntegerCast<std::size_t>(
                std::distance(
                    candidateLabels.begin(),
                    fullLabelIt),
                "FindCompactAffineRelation full index");
        reducedWeights[
            candidateIndex] =
            1.0 /
            (std::abs(
                 coefficients[
                     fullIndex]) +
             1e-9);
      }
    }

    const std::vector<double>
        reducedCoefficients =
            SolveWeightedAffineRelation(
                targetLabel,
                reducedCandidateLabels,
                reducedWeights,
                basisChannelPTMs);
    std::unordered_set<std::string>
        newSupport;
    for (std::size_t candidateIndex = 0;
         candidateIndex <
             reducedCandidateLabels.size();
         ++candidateIndex) {
      if (!currentDistribution.contains(
              reducedCandidateLabels[
                  candidateIndex]) &&
          std::abs(
              reducedCoefficients[
                  candidateIndex]) >
              STABLE_DISTRIBUTION_RELATION_THRESHOLD) {
        newSupport.insert(
            reducedCandidateLabels[
                candidateIndex]);
      }
    }

    candidateLabels =
        reducedCandidateLabels;
    coefficients =
        reducedCoefficients;
    if (newSupport ==
        priorNewSupport) {
      break;
    }
    priorNewSupport =
        std::move(newSupport);
  }

  std::unordered_map<std::string, double>
      relation;
  relation[targetLabel] = 1.0;
  for (std::size_t candidateIndex = 0;
       candidateIndex <
           candidateLabels.size();
       ++candidateIndex) {
    if (std::abs(
            coefficients[
                candidateIndex]) >
        STABLE_DISTRIBUTION_RELATION_THRESHOLD) {
      relation[
          candidateLabels[
              candidateIndex]] =
          -coefficients[
              candidateIndex];
    }
  }
  return relation;
}

void EnsureAdjustableDistributionSupport(
    std::unordered_map<std::string, double>& distribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  while (true) {
    const std::vector<std::string>
        nonadjustableLabels =
            FindNonadjustableLabels(
                distribution,
                basisChannelPTMs);
    if (nonadjustableLabels.empty()) {
      return;
    }

    const std::size_t priorSize =
        distribution.size();
    const auto relation =
        FindCompactAffineRelation(
            nonadjustableLabels.front(),
            distribution,
            basisChannelPTMs);
    for (const auto& [label, coefficient] :
         relation) {
      if (!distribution.contains(label) &&
          std::abs(coefficient) >
              STABLE_DISTRIBUTION_RELATION_THRESHOLD) {
        distribution[label] =
            STABLE_DISTRIBUTION_SUPPORT_THRESHOLD;
      }
    }
    if (distribution.size() ==
        priorSize) {
      throw std::runtime_error(
          "ChannelBase::ConstructStableChannelDistribution: unable to add an exact relation for " +
          nonadjustableLabels.front() + ".");
    }
  }
}

double CalculateDistributionProxyL1(
    const std::unordered_map<std::string, double>& distribution) {
  if (!distribution.contains("I")) {
    throw std::runtime_error(
        "CalculateDistributionProxyL1: identity is missing.");
  }
  const double gamma =
      1.0 -
      distribution.at("I");
  if (!(gamma > 0.0) ||
      !std::isfinite(gamma)) {
    throw std::runtime_error(
        "CalculateDistributionProxyL1: invalid nonidentity scale.");
  }

  double proxyL1 = 0.0;
  for (const auto& [label, weight] :
       distribution) {
    if (label != "I") {
      proxyL1 +=
          std::abs(weight) /
          gamma;
    }
  }
  return proxyL1;
}

void PruneStableDistributionSupport(
    std::unordered_map<std::string, double>& distribution) {
  for (auto distributionIt =
           distribution.begin();
       distributionIt !=
       distribution.end();) {
    if (distributionIt->first != "I" &&
        std::abs(
            distributionIt->second) <
            STABLE_DISTRIBUTION_SUPPORT_THRESHOLD) {
      distributionIt =
          distribution.erase(
              distributionIt);
    } else {
      ++distributionIt;
    }
  }
}

}

ChannelBase::ChannelBase(
    const std::string& channelIdentifier,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : channelIdentifier(channelIdentifier), channelInfidelityRange(noiseRange) {
  std::filesystem::path dir = GetChannelDir() / GetChannelIdentifier(true);
  if (!std::filesystem::exists(dir)) {
    std::filesystem::create_directories(dir);
    return;
  }
  if (ShouldInvalidateCache() ||
      ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false))) {
    RemoveCacheArtifacts(
        dir,
        {
            "kraus_cache.bin",
            "ptm_cache.bin",
            "exact_dist_cache.bin",
            "sampling_dist_cache.bin",
            "channel_strength_cache.bin"},
        {"Kraus", "PTM", "ExactDistributions", "SamplingDistributions", "StableDistributions", "PhysicalMetrics"});
  }

  auto LoadCacheFile = [](const std::filesystem::path& cacheFilePath, std::unordered_map<std::size_t, std::unordered_set<std::int64_t>>& cacheMap) {
    if (std::filesystem::exists(cacheFilePath)) {
      std::ifstream cacheFile(cacheFilePath, std::ios::binary);
      if (!cacheFile) {
        throw std::runtime_error("Failed to open cache file for reading: " + cacheFilePath.string());
      }

      std::uint64_t cachedNumQubits = 0;
      double infidelity;
      while (cacheFile.read(reinterpret_cast<char*>(&cachedNumQubits), sizeof(std::uint64_t))) {
        if (cacheFile.read(reinterpret_cast<char*>(&infidelity), sizeof(double))) {
          const std::size_t numQubits = CheckedIntegerCast<std::size_t>(
              cachedNumQubits,
              "Channel cache qubit count");
          cacheMap[numQubits].insert(QuantizeDouble(infidelity));
        }
      }
    }
  };

  LoadCacheFile(dir / "kraus_cache.bin", cachedKraus);
  LoadCacheFile(dir / "ptm_cache.bin", cachedPTM);
  LoadCacheFile(dir / "exact_dist_cache.bin", cachedExactDist);
  LoadCacheFile(dir / "sampling_dist_cache.bin", cachedSamplingDist);
  
  // Load channel strength cache
  std::filesystem::path channelStrengthCachePath = dir / "channel_strength_cache.bin";
  if (std::filesystem::exists(channelStrengthCachePath)) {
    std::ifstream cacheFile(channelStrengthCachePath, std::ios::binary);
    if (!cacheFile) {
      throw std::runtime_error("Failed to open channel strength cache file for reading: " + channelStrengthCachePath.string());
    }
    
    std::uint64_t cachedNumQubits = 0;
    double infidelity, channelStrength;
    while (cacheFile.read(reinterpret_cast<char*>(&cachedNumQubits), sizeof(std::uint64_t))) {
      cacheFile.read(reinterpret_cast<char*>(&infidelity), sizeof(double));
      cacheFile.read(reinterpret_cast<char*>(&channelStrength), sizeof(double));
      const std::size_t numQubits = CheckedIntegerCast<std::size_t>(
          cachedNumQubits,
          "Channel strength cache qubit count");
      cachedChannelStrengths[numQubits][QuantizeDouble(infidelity)] = channelStrength;
    }
  }
}

std::vector<Eigen::MatrixXcd> ChannelBase::GetKrausOperators(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& cachedOperatorsForQubitCount = cachedKrausOperators[numQubits];
  if (cachedOperatorsForQubitCount.contains(infidelityLane)) {
    return cachedOperatorsForQubitCount.at(infidelityLane);
  }

  if (cachedKraus[numQubits].contains(infidelityLane)) {
    try {
      auto krausOps = LoadKrausFromFile(channelInfidelity, numQubits);
      cachedOperatorsForQubitCount[infidelityLane] = krausOps;
      return krausOps;
    } catch (const std::runtime_error&) {
      cachedKraus[numQubits].erase(infidelityLane);
    }
  }

  const double channelStrength = GetStrength(channelInfidelity, numQubits);
  auto krausOps = GenerateKrausOperators(channelStrength, numQubits);

  SaveKrausToFile(channelInfidelity, numQubits, krausOps);
  cachedKraus[numQubits].insert(infidelityLane);
  cachedOperatorsForQubitCount[infidelityLane] = krausOps;

  return krausOps;
}

bool ChannelBase::IsUnitary() const {
  return false;
}

bool ChannelBase::HasParameterIndependentConditionalDistribution(
    std::size_t numQubits) const {
  (void)numQubits;
  return false;
}

const KrausMap& ChannelBase::GetQuestKrausMap(
    const double channelInfidelity,
    const std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& cachedMapsForQubitCount = cachedQuestKrausMaps[numQubits];
  if (cachedMapsForQubitCount.contains(infidelityLane)) {
    return *cachedMapsForQubitCount.at(infidelityLane);
  }

  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const auto krausOperators = GetKrausOperators(channelInfidelity, numQubits);
  KrausMap map = ConvertEigenKrausOperatorsToQuestKrausMap(krausOperators, numQubits);
  cachedMapsForQubitCount[infidelityLane] = std::shared_ptr<KrausMap>(
      new KrausMap(map),
      [](KrausMap* questMap) {
        if (questMap != nullptr) {
          destroyKrausMap(*questMap);
          delete questMap;
        }
      });
  return *cachedMapsForQubitCount.at(infidelityLane);
}

const CompMatr& ChannelBase::GetQuestCompMatr(
    const double channelInfidelity,
    const std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& cachedMatricesForQubitCount = cachedQuestCompMatrs[numQubits];
  if (cachedMatricesForQubitCount.contains(infidelityLane)) {
    return *cachedMatricesForQubitCount.at(infidelityLane);
  }

  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const auto krausOperators = GetKrausOperators(channelInfidelity, numQubits);
  if (krausOperators.size() != 1) {
    throw std::runtime_error("ChannelBase::GetQuestCompMatr: unitary channels must provide exactly one Kraus operator");
  }

  constexpr std::size_t maxShiftQubits = std::numeric_limits<int>::digits;
  if (numQubits == 0 || numQubits >= maxShiftQubits) {
    throw std::overflow_error("ChannelBase::GetQuestCompMatr: numQubits exceeds QuEST matrix integer range.");
  }
  const int questNumQubits = CheckedIntegerCast<int>(
      numQubits,
      "ChannelBase::GetQuestCompMatr qubit count");
  const int dimension = 1 << questNumQubits;
  const Eigen::MatrixXcd& unitary = krausOperators.front();
  if (unitary.rows() != dimension || unitary.cols() != dimension) {
    throw std::invalid_argument("ChannelBase::GetQuestCompMatr: unitary dimension mismatch for " + std::to_string(numQubits) + " qubits");
  }

  CompMatr matrix = createCompMatr(questNumQubits);
  std::vector<std::vector<qcomp>> values(
      dimension,
      std::vector<qcomp>(dimension));
  for (int row = 0; row < dimension; row++) {
    for (int col = 0; col < dimension; col++) {
      values[row][col] = qcomp(unitary(row, col).real(), unitary(row, col).imag());
    }
  }
  setCompMatr(matrix, values);

  cachedMatricesForQubitCount[infidelityLane] = std::shared_ptr<CompMatr>(
      new CompMatr(matrix),
      [](CompMatr* questMatrix) {
        if (questMatrix != nullptr) {
          destroyCompMatr(*questMatrix);
          delete questMatrix;
        }
      });
  return *cachedMatricesForQubitCount.at(infidelityLane);
}

void ChannelBase::ClearKrausCaches() const {
  cachedKrausOperators.clear();
  cachedQuestKrausMaps.clear();
  cachedQuestCompMatrs.clear();
}

Eigen::MatrixXd ChannelBase::GetPauliTransferMatrix(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  // Check if infidelity is already cached
  if (cachedPTM[numQubits].contains(infidelityLane)) {
    try {
      return LoadPTMFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      cachedPTM[numQubits].erase(infidelityLane);
    }
  }

  // Retrieve the Kraus operators for the specified infidelity
  auto krausOperators = GetKrausOperators(channelInfidelity, numQubits);
  auto channelPTM = ComputePauliTransferMatrix(krausOperators);

  // Store the results
  SavePTMToFile(channelInfidelity, numQubits, channelPTM);
  cachedPTM[numQubits].insert(infidelityLane);

  // Return the PTM matrix of the channel
  return channelPTM;
}

std::unordered_map<std::string, double> ChannelBase::GetExactDistribution(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  const std::int64_t referenceInfidelityLane =
      QuantizeDouble(
          STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
  if (infidelityLane ==
      referenceInfidelityLane) {
    return GetStableChannelDistribution(
        numQubits);
  }

  if (cachedExactDist[numQubits].contains(infidelityLane)) {
    try {
      return LoadExactDistributionFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      cachedExactDist[numQubits].erase(infidelityLane);
    }
  }

  const auto& stableDistribution =
      GetStableChannelDistribution(
          numQubits);
  const Eigen::MatrixXd channelPTM =
      GetPauliTransferMatrix(
          channelInfidelity,
          numQubits);
  const auto distribution =
      CalculateRestrictedChannelDistribution(
          channelPTM,
          channelInfidelity,
          stableDistribution);
  SaveExactDistributionToFile(channelInfidelity, numQubits, distribution);
  cachedExactDist[numQubits].insert(infidelityLane);

  return distribution;
}

const std::unordered_map<std::string, double>&
ChannelBase::GetStableChannelDistribution(
    std::size_t numQubits) const {
  const auto cachedIt =
      cachedStableChannelDistributions.find(
          numQubits);
  if (cachedIt !=
      cachedStableChannelDistributions.end()) {
    return cachedIt->second;
  }

  std::unordered_map<std::string, double>
      stableDistribution;
  try {
    stableDistribution =
        LoadStableChannelDistributionFromFile(
            numQubits);
  } catch (const std::runtime_error&) {
    stableDistribution =
        ConstructStableChannelDistribution(
            numQubits);
    SaveStableChannelDistributionToFile(
        numQubits,
        stableDistribution);
  }

  return cachedStableChannelDistributions
      .insert_or_assign(
          numQubits,
          std::move(stableDistribution))
      .first->second;
}

std::unordered_map<std::string, double>
ChannelBase::LoadStableChannelDistributionFromFile(
    std::size_t numQubits) const {
  const std::filesystem::path filePath =
      GetChannelDir() /
      GetChannelIdentifier(true) /
      "StableDistributions" /
      (std::to_string(numQubits) + "q.bin");
  const auto distribution =
      LoadDistributionMap(filePath);
  const auto& stabilizerPTMs =
      GetStabilizerChannelPTMs(
          numQubits);

  if (distribution.empty() ||
      !distribution.contains("I") ||
      distribution.size() >
          stabilizerPTMs.size()) {
    throw std::runtime_error(
        "ChannelBase::LoadStableChannelDistributionFromFile: invalid stable distribution.");
  }

  double weightSum = 0.0;
  const Eigen::Index dimension =
      stabilizerPTMs.begin()->second.rows();
  Eigen::MatrixXd reconstructedPTM =
      Eigen::MatrixXd::Zero(
          dimension,
          dimension);
  for (const auto& [label, weight] :
       distribution) {
    if (!stabilizerPTMs.contains(label) ||
        !std::isfinite(weight) ||
        (label != "I" &&
         std::abs(weight) <
             STABLE_DISTRIBUTION_SUPPORT_THRESHOLD)) {
      throw std::runtime_error(
          "ChannelBase::LoadStableChannelDistributionFromFile: invalid stable distribution entry.");
    }
    weightSum += weight;
    reconstructedPTM +=
        weight *
        stabilizerPTMs.at(label);
  }

  if (std::abs(weightSum - 1.0) >
      1e-8) {
    throw std::runtime_error(
        "ChannelBase::LoadStableChannelDistributionFromFile: stable distribution is not normalized.");
  }

  const Eigen::MatrixXd referencePTM =
      GetPauliTransferMatrix(
          STABLE_DISTRIBUTION_REFERENCE_INFIDELITY,
          numQubits);
  if (!reconstructedPTM.isApprox(
          referencePTM,
          1e-8)) {
    throw std::runtime_error(
        "ChannelBase::LoadStableChannelDistributionFromFile: stable distribution does not reconstruct the reference PTM.");
  }

  return distribution;
}

void ChannelBase::SaveStableChannelDistributionToFile(
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  const std::filesystem::path filePath =
      GetChannelDir() /
      GetChannelIdentifier(true) /
      "StableDistributions" /
      (std::to_string(numQubits) + "q.bin");
  SaveDistributionMap(
      filePath,
      distribution);
}

std::unordered_map<std::string, double>
ChannelBase::ConstructStableChannelDistribution(
    std::size_t numQubits) const {
  std::unordered_map<
      std::int64_t,
      Eigen::MatrixXd>
      channelPTMs;
  const auto GetChannelPTM =
      [&](double infidelity)
      -> const Eigen::MatrixXd& {
    const std::int64_t infidelityLane =
        QuantizeDouble(infidelity);
    const auto cachedIt =
        channelPTMs.find(
            infidelityLane);
    if (cachedIt !=
        channelPTMs.end()) {
      return cachedIt->second;
    }

    const auto [
        krausOperators,
        channelStrength] =
        ComputeKrausOperators(
            infidelity,
            numQubits);
    (void)(channelStrength);
    return channelPTMs
        .emplace(
            infidelityLane,
            ComputePauliTransferMatrix(
                krausOperators))
        .first->second;
  };

  const Eigen::MatrixXd referencePTM =
      GetChannelPTM(
          STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
  if (numQubits > 2) {
    return CalculateSparseChannelDistribution(
        referencePTM,
        STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
  }

  const auto& stabilizerPTMs =
      GetStabilizerChannelPTMs(
          numQubits);
  std::unordered_map<std::string, double>
      stableDistribution =
          numQubits == 1
              ? CalculateSparseChannelDistribution(
                    referencePTM,
                    STABLE_DISTRIBUTION_REFERENCE_INFIDELITY,
                    stabilizerPTMs)
              : CalculateChannelDistribution(
                    referencePTM,
                    STABLE_DISTRIBUTION_REFERENCE_INFIDELITY,
                    stabilizerPTMs);
  PruneStableDistributionSupport(
      stableDistribution);

  std::vector<double> validationInfidelities =
      GenerateRange(
          MINIMUM_STABLE_DISTRIBUTION_INFIDELITY,
          MAXIMUM_STABLE_DISTRIBUTION_INFIDELITY,
          STABLE_DISTRIBUTION_VALIDATION_RESOLUTION,
          true);
  const std::int64_t referenceLane =
      QuantizeDouble(
          STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
  bool containsReference = false;
  for (const double infidelity :
       validationInfidelities) {
    if (QuantizeDouble(infidelity) ==
        referenceLane) {
      containsReference = true;
      break;
    }
  }
  if (!containsReference) {
    validationInfidelities.push_back(
        STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
    std::sort(
        validationInfidelities.begin(),
        validationInfidelities.end());
  }

  while (true) {
    EnsureAdjustableDistributionSupport(
        stableDistribution,
        stabilizerPTMs);

    std::unordered_map<std::string, Eigen::MatrixXd>
        restrictedBasis;
    restrictedBasis.reserve(
        stableDistribution.size());
    for (const auto& [label, _] :
         stableDistribution) {
      restrictedBasis.emplace(
          label,
          stabilizerPTMs.at(label));
    }

    bool supportChanged = false;
    for (std::size_t validationIndex = 0;
         validationIndex <
             validationInfidelities.size();
         ++validationIndex) {
      const double targetInfidelity =
          validationInfidelities[
              validationIndex];
      const Eigen::MatrixXd targetPTM =
          QuantizeDouble(targetInfidelity) ==
                  referenceLane
              ? referencePTM
              : GetChannelPTM(
                    targetInfidelity);

      bool requiresWitness =
          !CheckChannelsSpanChannel(
              targetPTM,
              restrictedBasis,
              1e-10);
      std::string witnessReason =
          requiresWitness
              ? "restricted basis does not span the target"
              : "";
      std::unordered_map<std::string, double>
          restrictedDistribution;
      if (!requiresWitness) {
        try {
          restrictedDistribution =
              CalculateRestrictedChannelDistribution(
                  targetPTM,
                  targetInfidelity,
                  stableDistribution,
                  stabilizerPTMs);
        } catch (const std::runtime_error& error) {
          requiresWitness = true;
          witnessReason =
              error.what();
        }
      }

      const bool compareUnrestricted =
          validationIndex % 4 == 0 ||
          validationIndex + 1 ==
              validationInfidelities.size();
      std::unordered_map<std::string, double>
          unrestrictedDistribution;
      if (compareUnrestricted ||
          requiresWitness) {
        unrestrictedDistribution =
            numQubits == 1
                ? CalculateSparseChannelDistribution(
                      targetPTM,
                      targetInfidelity,
                      stabilizerPTMs)
                : CalculateChannelDistribution(
                      targetPTM,
                      targetInfidelity,
                      stabilizerPTMs);
      }

      if (!requiresWitness &&
          compareUnrestricted) {
        const double restrictedProxyL1 =
            CalculateDistributionProxyL1(
                restrictedDistribution);
        const double unrestrictedProxyL1 =
            CalculateDistributionProxyL1(
                unrestrictedDistribution);
        requiresWitness =
            restrictedProxyL1 >
            STABLE_DISTRIBUTION_L1_FACTOR *
                    unrestrictedProxyL1 +
                1e-10;
        if (requiresWitness) {
          witnessReason =
              "restricted proxy L1 exceeds the allowed full-basis ratio";
        }
      }

      if (!requiresWitness) {
        continue;
      }

      const std::size_t priorSize =
          stableDistribution.size();
      for (const auto& [label, weight] :
           unrestrictedDistribution) {
        if (!stableDistribution.contains(label) &&
            std::abs(weight) >=
                STABLE_DISTRIBUTION_SUPPORT_THRESHOLD) {
          stableDistribution[label] =
              weight;
        }
      }
      if (stableDistribution.size() ==
          priorSize) {
        throw std::runtime_error(
            "ChannelBase::ConstructStableChannelDistribution: the restricted basis failed without providing a new witness label at infidelity " +
            ToScientificString(targetInfidelity) +
            ": " +
            witnessReason +
            ".");
      }
      supportChanged = true;
      break;
    }

    if (!supportChanged) {
      break;
    }
    if (stableDistribution.size() >=
        stabilizerPTMs.size()) {
      throw std::runtime_error(
          "ChannelBase::ConstructStableChannelDistribution: the complete stabilizer basis failed stable-support validation.");
    }
  }

  EnsureAdjustableDistributionSupport(
      stableDistribution,
      stabilizerPTMs);
  const auto referenceDistribution =
      CalculateRestrictedChannelDistribution(
          referencePTM,
          STABLE_DISTRIBUTION_REFERENCE_INFIDELITY,
          stableDistribution,
          stabilizerPTMs);
  if (referenceDistribution.size() !=
      stableDistribution.size()) {
    throw std::runtime_error(
        "ChannelBase::ConstructStableChannelDistribution: final reference support is incomplete.");
  }
  return referenceDistribution;
}

const std::unordered_map<std::string, double>& ChannelBase::GetSamplingDistribution(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  const auto cachedQubitIt = cachedSamplingDistributions.find(numQubits);
  if (cachedQubitIt != cachedSamplingDistributions.end()) {
    const auto cachedDistributionIt = cachedQubitIt->second.find(infidelityLane);
    if (cachedDistributionIt != cachedQubitIt->second.end()) {
      return cachedDistributionIt->second;
    }
  }

  auto& cachedDistributionsForQubitCount = cachedSamplingDistributions[numQubits];
  if (cachedSamplingDist[numQubits].contains(infidelityLane)) {
    try {
      auto samplingDistribution = LoadSamplingDistributionFromFile(channelInfidelity, numQubits);
      auto cachedIt = cachedDistributionsForQubitCount.insert_or_assign(
          infidelityLane,
          std::move(samplingDistribution)).first;
      return cachedIt->second;
    } catch (const std::runtime_error&) {
      cachedSamplingDist[numQubits].erase(infidelityLane);
    }
  }

  const auto& exactDistribution = GetExactDistribution(channelInfidelity, numQubits);

  auto samplingDistribution = CalculateSamplingDistribution(exactDistribution);
  SaveSamplingDistributionToFile(channelInfidelity, numQubits, samplingDistribution);
  auto cachedIt = cachedDistributionsForQubitCount.insert_or_assign(
      infidelityLane,
      std::move(samplingDistribution)).first;
  cachedSamplingDist[numQubits].insert(infidelityLane);

  return cachedIt->second;
}

std::tuple<double, double, std::size_t> ChannelBase::GetChannelInfidelityRange() const {
  return channelInfidelityRange;
}

std::string ChannelBase::GetChannelIdentifier(
    bool filesystemSafe) const {
  if (!filesystemSafe) {
    return channelIdentifier;
  }
  return FilesystemPathSanitizer(channelIdentifier);
}

std::tuple<std::vector<Eigen::MatrixXcd>, double> ChannelBase::ComputeKrausOperators(
    double targetInfidelity,
    std::size_t numQubits) const {
  const double channelStrength = ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, numQubits);
  return {GenerateKrausOperators(channelStrength, numQubits), channelStrength};
}

double ChannelBase::ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument("ChannelBase::ComputeChannelStrengthAtTargetInfidelity: target infidelity must be in [0, 1].");
  }

  if (IsUnitary() && targetInfidelity == 1.0) {
    return M_PI;
  }

  std::vector<nlopt::algorithm> solvers = {
      nlopt::LN_COBYLA,
      nlopt::LN_BOBYQA,
      nlopt::LD_LBFGS,
      nlopt::LD_SLSQP,
      nlopt::GN_DIRECT_L,
      nlopt::GN_ISRES,
      nlopt::GN_CRS2_LM,
      nlopt::GN_ESCH,
      nlopt::GN_ORIG_DIRECT_L};

  const double upperBound = IsUnitary() ? M_PI : 1.0;
  double initialChannelStrength = targetInfidelity;
  if (initialChannelStrength <= 0.0) {
    initialChannelStrength = 1e-12;
  } else if (initialChannelStrength > upperBound) {
    initialChannelStrength = upperBound;
  }
  std::tuple<double, std::size_t, const ChannelBase*> data = std::make_tuple(targetInfidelity, numQubits, this);

  std::vector<double> lowerBounds(1, 0.0);
  std::vector<double> upperBounds(1, upperBound);

  double minf = std::numeric_limits<double>::infinity();
  double bestNoiseStrength = initialChannelStrength;
  const double allowedError = std::max(1e-10, targetInfidelity * 1e-3);

  for (const auto& solver : solvers) {
    try {
      std::vector<double> channelStrength = {initialChannelStrength};
      nlopt::opt optimizer(solver, channelStrength.size());
      optimizer.set_min_objective(InfidelityObjective, &data);
      optimizer.set_lower_bounds(lowerBounds);
      optimizer.set_upper_bounds(upperBounds);

      optimizer.set_xtol_rel(std::min(targetInfidelity * 1e-3, 1e-12));
      optimizer.set_maxeval(1000);

      double ming;
      nlopt::result result = optimizer.optimize(channelStrength, ming);
      (void)(result);

      auto krausOperators = GenerateKrausOperators(channelStrength[0], numQubits);
      double achievedInfidelity = CalculateChannelInfidelity(krausOperators);
      const double absoluteError = std::abs(achievedInfidelity - targetInfidelity);

      if (absoluteError <= allowedError) {
        return channelStrength[0];
      }

      if (absoluteError < minf) {
        minf = absoluteError;
        bestNoiseStrength = channelStrength[0];
      }
    } catch (const std::exception& e) {
      continue;
    }
  }

  const auto bestKrausOperators = GenerateKrausOperators(bestNoiseStrength, numQubits);
  const double achievedInfidelity = CalculateChannelInfidelity(bestKrausOperators);
  const double absoluteError = std::abs(achievedInfidelity - targetInfidelity);

  if (absoluteError > allowedError) {
    throw std::runtime_error(
        "ChannelBase::ComputeChannelStrengthAtTargetInfidelity: failed to resolve target " +
        std::to_string(targetInfidelity) + "; best achieved " +
        std::to_string(achievedInfidelity) + " at strength " +
        std::to_string(bestNoiseStrength) + ".");
  }

  return bestNoiseStrength;
}

double ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    std::size_t numQubits) const {
  if (targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument("ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity must be in [0, 1].");
  }

  std::vector<nlopt::algorithm> solvers = {
      nlopt::LN_COBYLA,
      nlopt::LN_BOBYQA,
      nlopt::LD_LBFGS,
      nlopt::LD_SLSQP,
      nlopt::GN_DIRECT_L,
      nlopt::GN_ISRES,
      nlopt::GN_CRS2_LM,
      nlopt::GN_ESCH,
      nlopt::GN_ORIG_DIRECT_L};

  const double upperBound = IsUnitary() ? M_PI : 1.0;
  const double initialChannelStrength = std::clamp(targetInfidelity, 1e-12, upperBound);
  const double allowedError = std::max(1e-10, targetInfidelity * 1e-3);
  std::tuple<double, std::size_t, const ChannelBase*> data = std::make_tuple(targetInfidelity, numQubits, this);
  std::vector<double> lowerBounds(1, 0.0);
  std::vector<double> upperBounds(1, upperBound);

  double bestError = std::numeric_limits<double>::infinity();
  double bestChannelStrength = initialChannelStrength;

  for (const auto& solver : solvers) {
    try {
      std::vector<double> channelStrength = {initialChannelStrength};
      nlopt::opt optimizer(solver, channelStrength.size());
      optimizer.set_min_objective(AverageInfidelityObjective, &data);
      optimizer.set_lower_bounds(lowerBounds);
      optimizer.set_upper_bounds(upperBounds);

      optimizer.set_xtol_rel(std::min(targetInfidelity * 1e-3, 1e-12));
      optimizer.set_maxeval(1000);

      double ming;
      nlopt::result result = optimizer.optimize(channelStrength, ming);
      (void)(result);

      const auto krausOperators = GenerateKrausOperators(channelStrength[0], numQubits);
      const double achievedInfidelity = CalculateAverageChannelInfidelity(krausOperators);
      const double absoluteError = std::abs(achievedInfidelity - targetInfidelity);

      if (absoluteError <= allowedError) {
        return channelStrength[0];
      }

      if (absoluteError < bestError) {
        bestError = absoluteError;
        bestChannelStrength = channelStrength[0];
      }
    } catch (const std::exception&) {
      continue;
    }
  }

  const auto bestKrausOperators = GenerateKrausOperators(bestChannelStrength, numQubits);
  const double achievedInfidelity = CalculateAverageChannelInfidelity(bestKrausOperators);

  if (std::abs(achievedInfidelity - targetInfidelity) > allowedError) {
    throw std::runtime_error(
        "ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity: failed to resolve target " +
        std::to_string(targetInfidelity) + "; best achieved " +
        std::to_string(achievedInfidelity) + " at strength " +
        std::to_string(bestChannelStrength) + " for " +
        std::to_string(numQubits) + " qubits.");
  }

  return bestChannelStrength;
}

double ChannelBase::ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  if (physicalMetric == "ChannelInfidelity" ||
      physicalMetric == "ChannelInfidelity(WRST)") {
    return noiseParameter;
  }

  if (physicalMetric != "ChannelInfidelity(AVG)") {
    throw std::invalid_argument("ResolveChannelInfidelity: unsupported physicalMetric: " + physicalMetric);
  }

  const std::int64_t noiseParameterLane = QuantizeDouble(noiseParameter);
  const auto cachedMetricIt = cachedResolvedChannelInfidelities.find(physicalMetric);
  if (cachedMetricIt != cachedResolvedChannelInfidelities.end()) {
    const auto cachedQubitIt = cachedMetricIt->second.find(numQubits);
    if (cachedQubitIt != cachedMetricIt->second.end()) {
      const auto cachedInfidelityIt = cachedQubitIt->second.find(noiseParameterLane);
      if (cachedInfidelityIt != cachedQubitIt->second.end()) {
        return cachedInfidelityIt->second;
      }
    }
  }

  const std::filesystem::path cacheFilePath =
      GetChannelDir() / GetChannelIdentifier(true) /
      "PhysicalMetrics" /
      FilesystemPathSanitizer(physicalMetric) /
      "resolved_worst_channel_infidelity.bin";

  if (!cachedResolvedChannelInfidelities.contains(physicalMetric)) {
    cachedResolvedChannelInfidelities[physicalMetric] = {};
    if (std::filesystem::exists(cacheFilePath)) {
      LoadResolvedChannelInfidelityCacheFromFile(cacheFilePath, physicalMetric);
    }
  }

  auto& resolvedByQubit = cachedResolvedChannelInfidelities[physicalMetric][numQubits];
  if (resolvedByQubit.contains(noiseParameterLane)) {
    return resolvedByQubit.at(noiseParameterLane);
  }

  const double channelStrength = ComputeChannelStrengthAtTargetAverageInfidelity(noiseParameter, numQubits);
  const auto krausOperators = GenerateKrausOperators(channelStrength, numQubits);
  double resolvedWrstInfidelity = CalculateChannelInfidelity(krausOperators);
  if (resolvedWrstInfidelity < 0.0 && std::abs(resolvedWrstInfidelity) < 1e-12) {
    resolvedWrstInfidelity = 0.0;
  }

  resolvedByQubit[noiseParameterLane] = resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits][QuantizeDouble(resolvedWrstInfidelity)] =
      channelStrength;
  SaveResolvedChannelInfidelityCacheEntryToFile(
      cacheFilePath,
      numQubits,
      noiseParameter,
      resolvedWrstInfidelity);

  return resolvedWrstInfidelity;
}

double ChannelBase::GetStrength(
    double infidelity,
    std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(infidelity);
  // Check if this infidelity is already cached
  if (cachedChannelStrengths[numQubits].contains(infidelityLane)) {
    return cachedChannelStrengths[numQubits].at(infidelityLane);
  } 

  // Compute the channel strength for this infidelity
  double channelStrength = ComputeChannelStrengthAtTargetInfidelity(infidelity, numQubits);
  
  // Cache the result
  cachedChannelStrengths[numQubits][infidelityLane] = channelStrength;
  
  // Append to the cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "channel_strength_cache.bin";
  std::filesystem::create_directories(cacheFilePath.parent_path());
  
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open channel strength cache file for writing: " + cacheFilePath.string());
  }
  
  // Write numQubits, infidelity, and channel strength
  const std::uint64_t cachedNumQubits = numQubits;
  cacheFile.write(reinterpret_cast<const char*>(&cachedNumQubits), sizeof(std::uint64_t));
  cacheFile.write(reinterpret_cast<const char*>(&infidelity), sizeof(double));
  cacheFile.write(reinterpret_cast<const char*>(&channelStrength), sizeof(double));
  
  return channelStrength;
}

std::vector<Eigen::MatrixXcd> ChannelBase::LoadKrausFromFile(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::filesystem::path krausDir = GetChannelDir() / GetChannelIdentifier(true) / "Kraus";
  std::filesystem::path filePath =
      krausDir / (std::to_string(numQubits) + "q_" +
                  std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");

  std::vector<Eigen::MatrixXcd> krausOps;
  std::ifstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Unable to open Kraus operator file.");
  }

  // Read dimension first
  std::uint64_t serializedDimension = 0;
  file.read(reinterpret_cast<char*>(&serializedDimension), sizeof(std::uint64_t));
  const Eigen::Index dimension = CheckedIntegerCast<Eigen::Index>(
      serializedDimension,
      "ChannelBase::LoadKrausFromFile matrix dimension");

  Eigen::MatrixXcd matrix(dimension, dimension);
  while (file.read(reinterpret_cast<char*>(matrix.data()), sizeof(std::complex<double>) * serializedDimension * serializedDimension)) {
    krausOps.push_back(matrix);
  }
  return krausOps;
}

void ChannelBase::SaveKrausToFile(
    double channelInfidelity,
    std::size_t numQubits,
    const std::vector<Eigen::MatrixXcd>& krausOps) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "Kraus" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  if (!krausOps.empty()) {
    const std::uint64_t dimension = CheckedIntegerCast<std::uint64_t>(
        krausOps[0].rows(),
        "ChannelBase::SaveKrausToFile matrix dimension");
    file.write(reinterpret_cast<const char*>(&dimension), sizeof(std::uint64_t));
    for (const auto& matrix : krausOps) {
      file.write(reinterpret_cast<const char*>(matrix.data()), sizeof(std::complex<double>) * dimension * dimension);
    }
  }

  // Append numQubits and infidelity to the Kraus cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "kraus_cache.bin";
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open Kraus cache file for writing: " + cacheFilePath.string());
  }
  const std::uint64_t cachedNumQubits = numQubits;
  cacheFile.write(reinterpret_cast<const char*>(&cachedNumQubits), sizeof(std::uint64_t));
  cacheFile.write(reinterpret_cast<const char*>(&channelInfidelity), sizeof(double));
  cachedKraus[numQubits].insert(QuantizeDouble(channelInfidelity));
}

Eigen::MatrixXd ChannelBase::LoadPTMFromFile(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::filesystem::path ptmDir = GetChannelDir() / GetChannelIdentifier(true) / "PTM";
  std::filesystem::path filePath =
      ptmDir / (std::to_string(numQubits) + "q_" +
                std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");

  std::ifstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Unable to open PTM file.");
  }
  
  // Read dimension first
  std::uint64_t serializedDimension = 0;
  file.read(reinterpret_cast<char*>(&serializedDimension), sizeof(std::uint64_t));
  const Eigen::Index dimension = CheckedIntegerCast<Eigen::Index>(
      serializedDimension,
      "ChannelBase::LoadPTMFromFile matrix dimension");

  Eigen::MatrixXd channelPTM(dimension, dimension);
  file.read(reinterpret_cast<char*>(channelPTM.data()), sizeof(double) * serializedDimension * serializedDimension);
  return channelPTM;
}

void ChannelBase::SavePTMToFile(
    double channelInfidelity,
    std::size_t numQubits,
    const Eigen::MatrixXd& channelPTM) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "PTM" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  const std::uint64_t dimension = CheckedIntegerCast<std::uint64_t>(
      channelPTM.rows(),
      "ChannelBase::SavePTMToFile matrix dimension");
  file.write(reinterpret_cast<const char*>(&dimension), sizeof(std::uint64_t));
  file.write(reinterpret_cast<const char*>(channelPTM.data()), sizeof(double) * dimension * dimension);

  // Append numQubits and infidelity to the PTM cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "ptm_cache.bin";
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open PTM cache file for writing: " + cacheFilePath.string());
  }
  const std::uint64_t cachedNumQubits = numQubits;
  cacheFile.write(reinterpret_cast<const char*>(&cachedNumQubits), sizeof(std::uint64_t));
  cacheFile.write(reinterpret_cast<const char*>(&channelInfidelity), sizeof(double));
  cachedPTM[numQubits].insert(QuantizeDouble(channelInfidelity));
}

std::unordered_map<std::string, double> ChannelBase::LoadExactDistributionFromFile(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::filesystem::path distDir = GetChannelDir() / GetChannelIdentifier(true) / "ExactDistributions";
  const std::filesystem::path filePath =
      distDir / (std::to_string(numQubits) + "q_" +
                 std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  return LoadDistributionMap(filePath);
}

void ChannelBase::SaveExactDistributionToFile(
    double channelInfidelity,
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "ExactDistributions" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  SaveDistributionMap(filePath, distribution);

  // Append numQubits and infidelity to the exact distribution cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "exact_dist_cache.bin";
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open exact distribution cache file for writing: " + cacheFilePath.string());
  }
  const std::uint64_t cachedNumQubits = numQubits;
  cacheFile.write(reinterpret_cast<const char*>(&cachedNumQubits), sizeof(std::uint64_t));
  cacheFile.write(reinterpret_cast<const char*>(&channelInfidelity), sizeof(double));
  cachedExactDist[numQubits].insert(QuantizeDouble(channelInfidelity));
}

std::unordered_map<std::string, double> ChannelBase::LoadSamplingDistributionFromFile(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::filesystem::path sampDir = GetChannelDir() / GetChannelIdentifier(true) / "SamplingDistributions";
  const std::filesystem::path filePath =
      sampDir / (std::to_string(numQubits) + "q_" +
                 std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  return LoadDistributionMap(filePath);
}

void ChannelBase::SaveSamplingDistributionToFile(
    double channelInfidelity,
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "SamplingDistributions" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  SaveDistributionMap(filePath, distribution);

  // Append numQubits and infidelity to the sampling distribution cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "sampling_dist_cache.bin";
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open sampling distribution cache file for writing: " + cacheFilePath.string());
  }
  const std::uint64_t cachedNumQubits = numQubits;
  cacheFile.write(reinterpret_cast<const char*>(&cachedNumQubits), sizeof(std::uint64_t));
  cacheFile.write(reinterpret_cast<const char*>(&channelInfidelity), sizeof(double));
  cachedSamplingDist[numQubits].insert(QuantizeDouble(channelInfidelity));
}

void ChannelBase::LoadResolvedChannelInfidelityCacheFromFile(
    const std::filesystem::path& cacheFilePath,
    const std::string& physicalMetric) const {
  std::ifstream cacheFile(cacheFilePath, std::ios::binary);
  if (!cacheFile) {
    throw std::runtime_error(
        "Failed to open resolved channel infidelity cache file for reading: " +
        cacheFilePath.string());
  }

  std::uint64_t cachedNumQubits = 0;
  double cachedNoiseParameter;
  double cachedResolvedWrstInfidelity;
  while (cacheFile.read(reinterpret_cast<char*>(&cachedNumQubits), sizeof(std::uint64_t))) {
    cacheFile.read(reinterpret_cast<char*>(&cachedNoiseParameter), sizeof(double));
    cacheFile.read(reinterpret_cast<char*>(&cachedResolvedWrstInfidelity), sizeof(double));

    const std::size_t numQubits = CheckedIntegerCast<std::size_t>(
        cachedNumQubits,
        "Resolved channel infidelity cache qubit count");
    cachedResolvedChannelInfidelities[physicalMetric][numQubits]
        [QuantizeDouble(cachedNoiseParameter)] = cachedResolvedWrstInfidelity;
  }
}

void ChannelBase::SaveResolvedChannelInfidelityCacheEntryToFile(
    const std::filesystem::path& cacheFilePath,
    std::size_t numQubits,
    double noiseParameter,
    double resolvedWrstInfidelity) const {
  std::filesystem::create_directories(cacheFilePath.parent_path());

  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error(
        "Failed to open resolved channel infidelity cache file for writing: " +
        cacheFilePath.string());
  }

  const std::uint64_t cachedNumQubits = numQubits;
  cacheFile.write(reinterpret_cast<const char*>(&cachedNumQubits), sizeof(std::uint64_t));
  cacheFile.write(reinterpret_cast<const char*>(&noiseParameter), sizeof(double));
  cacheFile.write(reinterpret_cast<const char*>(&resolvedWrstInfidelity), sizeof(double));
}
