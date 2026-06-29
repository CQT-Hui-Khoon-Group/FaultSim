////////////////////////////////////////////////////////////
/// @file ChannelBase.cpp
/// @brief Implementation of the ChannelBase class for quantum noise channel implementations.
///
/// This file contains the implementation of the ChannelBase class, which serves as the 
/// foundational abstract base class for all quantum noise channel implementations used 
/// within FaultSim. ChannelBase provides comprehensive infrastructure for caching, 
/// file-based storage, infidelity computations, Kraus operator management, and 
/// optimized sampling distribution construction.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ChannelBase.hpp"

ChannelBase::ChannelBase(
    const std::string& channelIdentifier,
    const std::tuple<double, double, int>& noiseRange)
    : channelIdentifier(channelIdentifier), channelInfidelityRange(noiseRange) {
  scaling = -1.0;
  std::filesystem::path dir = GetChannelDir() / GetChannelIdentifier(true);
  if (!std::filesystem::exists(dir)) {
    std::filesystem::create_directories(dir);
    return;
  }
  if (ShouldInvalidateCache()) {
    RemoveCacheArtifacts(
        dir,
        {"kraus_cache.bin", "ptm_cache.bin", "exact_dist_cache.bin", "sampling_dist_cache.bin", "channel_strength_cache.bin"},
        {"Kraus", "PTM", "ExactDistributions", "SamplingDistributions", "PhysicalMetrics"});
  }

  auto LoadCacheFile = [](const std::filesystem::path& cacheFilePath, std::unordered_map<int, std::unordered_set<std::int64_t>>& cacheMap) {
    if (std::filesystem::exists(cacheFilePath)) {
      std::ifstream cacheFile(cacheFilePath, std::ios::binary);
      if (!cacheFile) {
        throw std::runtime_error("Failed to open cache file for reading: " + cacheFilePath.string());
      }

      int numQubits;
      double infidelity;
      while (cacheFile.read(reinterpret_cast<char*>(&numQubits), sizeof(int))) {
        if (cacheFile.read(reinterpret_cast<char*>(&infidelity), sizeof(double))) {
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
    
    int numQubits;
    double infidelity, channelStrength;
    while (cacheFile.read(reinterpret_cast<char*>(&numQubits), sizeof(int))) {
      cacheFile.read(reinterpret_cast<char*>(&infidelity), sizeof(double));
      cacheFile.read(reinterpret_cast<char*>(&channelStrength), sizeof(double));
      cachedChannelStrengths[numQubits][QuantizeDouble(infidelity)] = channelStrength;
    }
  }
  auto scalingFilePath = dir / ("scaling.bin");
  if (std::filesystem::exists(scalingFilePath)) {
    std::ifstream cacheFile(scalingFilePath, std::ios::binary);
    if (!cacheFile) {
      throw std::runtime_error("Failed to open cache file for reading: " + scalingFilePath.string());
    }
    cacheFile.read(reinterpret_cast<char*>(&scaling), sizeof(double));
  }
}

std::vector<Eigen::MatrixXcd> ChannelBase::GetKrausOperators(
    double channelInfidelity,
    int numQubits) const {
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

  auto [krausOps, channelStrength] = ComputeKrausOperators(channelInfidelity, numQubits);
  (void)(channelStrength);

  SaveKrausToFile(channelInfidelity, numQubits, krausOps);
  cachedKraus[numQubits].insert(infidelityLane);
  cachedOperatorsForQubitCount[infidelityLane] = krausOps;

  return krausOps;
}

bool ChannelBase::IsUnitary() const {
  return false;
}

const KrausMap& ChannelBase::GetQuestKrausMap(
    const double channelInfidelity,
    const int numQubits) const {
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
    const int numQubits) const {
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

  const int dimension = 1 << numQubits;
  const Eigen::MatrixXcd& unitary = krausOperators.front();
  if (unitary.rows() != dimension || unitary.cols() != dimension) {
    throw std::invalid_argument("ChannelBase::GetQuestCompMatr: unitary dimension mismatch for " + std::to_string(numQubits) + " qubits");
  }

  CompMatr matrix = createCompMatr(numQubits);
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
    int numQubits) const {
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
    int numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  if (cachedExactDist[numQubits].contains(infidelityLane)) {
    try {
      return LoadExactDistributionFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      cachedExactDist[numQubits].erase(infidelityLane);
    }
  }

  const double referenceInfidelity = 1e-3;
  const std::int64_t referenceInfidelityLane = QuantizeDouble(referenceInfidelity);
  std::unordered_map<std::string, double> distribution;
  if (infidelityLane == referenceInfidelityLane) {
    auto [baseKrausOperators, channelStrength] = ComputeKrausOperators(referenceInfidelity, numQubits);
    (void)(channelStrength);
    auto baseChannelPTM = ComputePauliTransferMatrix(baseKrausOperators);
    if (numQubits == 2) {
      distribution = CalculateChannelDistribution(baseChannelPTM, referenceInfidelity);
    } else {
      distribution = CalculateSparseChannelDistribution(baseChannelPTM, referenceInfidelity);
    }
  } else {
    const auto baseDistribution = GetExactDistribution(referenceInfidelity, numQubits);
    Eigen::MatrixXd channelPTM = GetPauliTransferMatrix(channelInfidelity, numQubits);
    distribution = CalculateRestrictedChannelDistribution(channelPTM, channelInfidelity, baseDistribution);
  }
  SaveExactDistributionToFile(channelInfidelity, numQubits, distribution);
  cachedExactDist[numQubits].insert(infidelityLane);

  return distribution;
}

const std::unordered_map<std::string, double>& ChannelBase::GetSamplingDistribution(
    double channelInfidelity,
    int numQubits) const {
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

double ChannelBase::ScalesProportionally() const {
  if (scaling < 0) {
    scaling = CheckProportionalScaling();
    SaveProportionallyScalingToFile();
  }

  if (Verbose()) {
    std::cout << "\nScales Proportionally : " << scaling << "\n\n";
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }

  return scaling;
}

std::tuple<double, double, int> ChannelBase::GetChannelInfidelityRange() const {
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
    int numQubits) const {
  const double channelStrength = ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, numQubits);
  return {GenerateKrausOperators(channelStrength, numQubits), channelStrength};
}

double ChannelBase::ComputeChannelStrengthAtTargetInfidelity(
    double targetInfidelity,
    int numQubits) const {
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

  const double upperBound = IsUnitary() ? 2.0 * M_PI : 1.0;
  double initialChannelStrength = targetInfidelity;
  if (initialChannelStrength <= 0.0) {
    initialChannelStrength = 1e-12;
  } else if (initialChannelStrength > upperBound) {
    initialChannelStrength = upperBound;
  }
  std::tuple<double, int, const ChannelBase*> data = std::make_tuple(targetInfidelity, numQubits, this);

  std::vector<double> lowerBounds(1, 0.0);
  std::vector<double> upperBounds(1, upperBound);

  double minf = std::numeric_limits<double>::infinity();
  double bestNoiseStrength = initialChannelStrength;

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

      const double relativeError =
          (targetInfidelity > 0.0)
              ? (std::abs(achievedInfidelity - targetInfidelity) / targetInfidelity)
              : std::abs(achievedInfidelity - targetInfidelity);
      if (relativeError < 1e-3) {
        return channelStrength[0];
      }

      if (std::abs(achievedInfidelity - targetInfidelity) < minf) {
        minf = std::abs(achievedInfidelity - targetInfidelity);
        bestNoiseStrength = channelStrength[0];
      }
    } catch (const std::exception& e) {
      continue;
    }
  }

  return bestNoiseStrength;
}

double ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(
    double targetInfidelity,
    int numQubits) const {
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

  std::vector<double> channelStrength = {0.5};
  std::tuple<double, int, const ChannelBase*> data = std::make_tuple(targetInfidelity, numQubits, this);

  std::vector<double> lowerBounds(channelStrength.size(), 0.0);
  std::vector<double> upperBounds(channelStrength.size(), IsUnitary() ? 2.0 * M_PI : 1.0);

  double minf = std::numeric_limits<double>::infinity();
  double bestNoiseStrength = 0.5;

  for (const auto& solver : solvers) {
    try {
      nlopt::opt optimizer(solver, channelStrength.size());
      optimizer.set_min_objective(AverageInfidelityObjective, &data);
      optimizer.set_lower_bounds(lowerBounds);
      optimizer.set_upper_bounds(upperBounds);

      optimizer.set_xtol_rel(std::min(targetInfidelity * 1e-3, 1e-12));
      optimizer.set_maxeval(1000);

      double ming;
      nlopt::result result = optimizer.optimize(channelStrength, ming);
      (void)(result);

      auto krausOperators = GenerateKrausOperators(channelStrength[0], numQubits);
      double achievedInfidelity = CalculateAverageChannelInfidelity(krausOperators);

      const double relativeError =
          (targetInfidelity > 0.0)
              ? (std::abs(achievedInfidelity - targetInfidelity) / targetInfidelity)
              : std::abs(achievedInfidelity - targetInfidelity);
      if (relativeError < 1e-3) {
        return channelStrength[0];
      }

      if (std::abs(achievedInfidelity - targetInfidelity) < minf) {
        minf = std::abs(achievedInfidelity - targetInfidelity);
        bestNoiseStrength = channelStrength[0];
      }
    } catch (const std::exception& e) {
      continue;
    }
  }

  return bestNoiseStrength;
}

double ChannelBase::ResolveChannelInfidelity(
    double noiseParameter,
    int numQubits,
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
  SaveResolvedChannelInfidelityCacheEntryToFile(
      cacheFilePath,
      numQubits,
      noiseParameter,
      resolvedWrstInfidelity);

  return resolvedWrstInfidelity;
}

double ChannelBase::CheckProportionalScaling() const {
  // Define the range of infidelities to check
  const double tolerance = 1e-1;
  int resolution = 2;
  double upperBound = 1e-1;
  double lowerBound = 1e-9;
  auto infidelities = GenerateRange(lowerBound, upperBound, resolution);

  if (Verbose()) {
    std::cout << "\nChannel Distributions:\n";
  }

  // Check subsequent distributions to see if they match the initial ratios
  std::vector<double> weightMagnitudes(infidelities.size());
  for (size_t i = 0; i < infidelities.size(); i++) {
    // Get the distribution at the current infidelity
    const auto& exactDistribution = GetExactDistribution(infidelities[i], 1); // Default to 1 qubit for now
    const auto& samplingDistribution = GetSamplingDistribution(infidelities[i], 1); // Default to 1 qubit for now

    // Calculate the non-identity sum and ratios
    double nonIdentitySum = 0.0;
    std::unordered_map<std::string, double> currentRatios;
    int numNonIdentityOps = 0;
    double identityWeight = 0;
    for (const auto& [operation, probability] : samplingDistribution) {
      if (operation != "I") {
        double weight = exactDistribution.at(operation) / probability;
        currentRatios[operation] = weight;
        nonIdentitySum += std::abs(weight);
        weightMagnitudes[i] = std::abs(weight);
        numNonIdentityOps++;
      } else {
        identityWeight = probability;
      }
    }
    for (auto& [operation, ratio] : currentRatios) {
      ratio /= nonIdentitySum;
      ratio *= numNonIdentityOps;
    }

    std::unordered_map<std::string, double> nonidentitySamplingDist;
    for (const auto& [operation, probability] : samplingDistribution) {
      if (operation != "I") {
        nonidentitySamplingDist[operation] = probability / (1 - identityWeight);
      }
    }

    if (Verbose()) {
      std::cout << "\tWorst-Case Channel Infidelity: " << std::scientific << std::setprecision(2)
                << infidelities[i] << " :\n";
      double negativity = 0;
      double exSum = 0;
      double probSum = 0;
      for (const auto& operation : SINGLE_QUBIT_STABILIZER_CHANNELS) {
        if (exactDistribution.contains(operation) && samplingDistribution.contains(operation)) {
          std::cout << "\t\t" << operation << " : ";
          if (operation == "I") {
            std::cout << std::fixed << std::setprecision(9);
          } else {
            std::cout << std::scientific << std::setprecision(2);
          }
          std::cout << exactDistribution.at(operation) << " | "
                    << samplingDistribution.at(operation) << " | ";
          if (operation != "I") {
            std::cout << nonidentitySamplingDist.at(operation) << " | ";
          }
          std::cout << std::fixed << std::setprecision(1)
                    << exactDistribution.at(operation) / samplingDistribution.at(operation)
                    << " | ";
          if (operation != "I") {
            std::cout << currentRatios[operation];
          }
          std::cout << "\n";
          if (exactDistribution.at(operation) < 0) {
            negativity += std::abs(exactDistribution.at(operation));
          }
          exSum += exactDistribution.at(operation);
          probSum += samplingDistribution.at(operation);
        }
      }
      std::cout << "\t\tNegativity : " << std::scientific << negativity << "\n"
                << "\t\tExact Distribution Sum : " << std::fixed << exSum << "\n"
                << "\t\tExact Distribution Precision : " << std::scientific << std::abs(1.0 - exSum) << "\n"
                << "\t\tSampling Distribution Sum : " << std::fixed << probSum << "\n"
                << "\t\tSampling Distribution Precision : " << std::scientific << std::abs(1.0 - probSum) << std::fixed << "\n";
    }

    // Check that the non-identity weight ratios are 1:1:...:1, if not return 0, non-proportional scaling
    for (const auto& [operation, currentRatio] : currentRatios) {
      if (std::abs(currentRatio) - 1.0 > tolerance) {
        return 0;  // Ratios not 1
      }
    }
  }

  // Check that the magnitudes of the weights don't change with channel infidelity.
  // if not, return 1, indicating proportiaonlity between weight ratios (1:...:1) at each infidleity,
  // but the weights chagne with differeing infidlity values.
  for (size_t i = 1; i < weightMagnitudes.size(); i++) {
    if (std::abs((weightMagnitudes[i - 1] - weightMagnitudes[i]) / weightMagnitudes[i - 1]) > tolerance) {
      return 1;
    }
  }

  // If all ratios are 1:...:1 across infidelities, and the weight magnitdue is also unchanged across infidelities.
  return 2;
}

double ChannelBase::GetStrength(
    double infidelity,
    int numQubits) const {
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
  cacheFile.write(reinterpret_cast<const char*>(&numQubits), sizeof(int));
  cacheFile.write(reinterpret_cast<const char*>(&infidelity), sizeof(double));
  cacheFile.write(reinterpret_cast<const char*>(&channelStrength), sizeof(double));
  
  return channelStrength;
}

std::vector<Eigen::MatrixXcd> ChannelBase::LoadKrausFromFile(
    double channelInfidelity,
    int numQubits) const {
  const std::filesystem::path krausDir = GetChannelDir() / GetChannelIdentifier(true) / "Kraus";
  std::filesystem::path filePath =
      krausDir / (std::to_string(numQubits) + "q_" +
                  ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");

  std::vector<Eigen::MatrixXcd> krausOps;
  std::ifstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    filePath = krausDir / (std::to_string(numQubits) + "q_" + ToScientificString(channelInfidelity) + ".bin");
    file.open(filePath, std::ios::binary);
  }
  if (!file.is_open()) {
    throw std::runtime_error("Unable to open Kraus operator file.");
  }

  // Read dimension first
  int dimension;
  file.read(reinterpret_cast<char*>(&dimension), sizeof(int));
  
  Eigen::MatrixXcd matrix(dimension, dimension);
  while (file.read(reinterpret_cast<char*>(matrix.data()), sizeof(std::complex<double>) * dimension * dimension)) {
    krausOps.push_back(matrix);
  }
  return krausOps;
}

void ChannelBase::SaveKrausToFile(
    double channelInfidelity,
    int numQubits,
    const std::vector<Eigen::MatrixXcd>& krausOps) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "Kraus" /
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  if (!krausOps.empty()) {
    int dimension = krausOps[0].rows();
    file.write(reinterpret_cast<const char*>(&dimension), sizeof(int));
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
  cacheFile.write(reinterpret_cast<const char*>(&numQubits), sizeof(int));
  cacheFile.write(reinterpret_cast<const char*>(&channelInfidelity), sizeof(double));
  cachedKraus[numQubits].insert(QuantizeDouble(channelInfidelity));
}

Eigen::MatrixXd ChannelBase::LoadPTMFromFile(
    double channelInfidelity,
    int numQubits) const {
  const std::filesystem::path ptmDir = GetChannelDir() / GetChannelIdentifier(true) / "PTM";
  std::filesystem::path filePath =
      ptmDir / (std::to_string(numQubits) + "q_" +
                ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");

  std::ifstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    filePath = ptmDir / (std::to_string(numQubits) + "q_" + ToScientificString(channelInfidelity) + ".bin");
    file.open(filePath, std::ios::binary);
  }
  if (!file.is_open()) {
    throw std::runtime_error("Unable to open PTM file.");
  }
  
  // Read dimension first
  int dimension;
  file.read(reinterpret_cast<char*>(&dimension), sizeof(int));
  
  Eigen::MatrixXd channelPTM(dimension, dimension);
  file.read(reinterpret_cast<char*>(channelPTM.data()), sizeof(double) * dimension * dimension);
  return channelPTM;
}

void ChannelBase::SavePTMToFile(
    double channelInfidelity,
    int numQubits,
    const Eigen::MatrixXd& channelPTM) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "PTM" /
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  int dimension = channelPTM.rows();
  file.write(reinterpret_cast<const char*>(&dimension), sizeof(int));
  file.write(reinterpret_cast<const char*>(channelPTM.data()), sizeof(double) * dimension * dimension);

  // Append numQubits and infidelity to the PTM cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "ptm_cache.bin";
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open PTM cache file for writing: " + cacheFilePath.string());
  }
  cacheFile.write(reinterpret_cast<const char*>(&numQubits), sizeof(int));
  cacheFile.write(reinterpret_cast<const char*>(&channelInfidelity), sizeof(double));
  cachedPTM[numQubits].insert(QuantizeDouble(channelInfidelity));
}

std::unordered_map<std::string, double> ChannelBase::LoadExactDistributionFromFile(
    double channelInfidelity,
    int numQubits) const {
  const std::filesystem::path distDir = GetChannelDir() / GetChannelIdentifier(true) / "ExactDistributions";
  std::filesystem::path filePath =
      distDir / (std::to_string(numQubits) + "q_" +
                 ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");

  std::unordered_map<std::string, double> distribution;
  std::ifstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    filePath = distDir / (std::to_string(numQubits) + "q_" + ToScientificString(channelInfidelity) + ".bin");
    file.open(filePath, std::ios::binary);
  }
  if (!file.is_open()) {
    throw std::runtime_error("Unable to open exact distribution file.");
  }

  size_t mapSize;
  file.read(reinterpret_cast<char*>(&mapSize), sizeof(size_t));
  for (size_t i = 0; i < mapSize; ++i) {
    size_t nameLength;
    file.read(reinterpret_cast<char*>(&nameLength), sizeof(size_t));
    std::string name(nameLength, ' ');
    file.read(&name[0], nameLength);
    double probability;
    file.read(reinterpret_cast<char*>(&probability), sizeof(double));
    distribution[name] = probability;
  }
  return distribution;
}

void ChannelBase::SaveExactDistributionToFile(
    double channelInfidelity,
    int numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "ExactDistributions" /
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  size_t mapSize = distribution.size();
  file.write(reinterpret_cast<const char*>(&mapSize), sizeof(size_t));
  for (const auto& [name, probability] : distribution) {
    size_t nameLength = name.size();
    file.write(reinterpret_cast<const char*>(&nameLength), sizeof(size_t));
    file.write(name.data(), nameLength);
    file.write(reinterpret_cast<const char*>(&probability), sizeof(double));
  }

  // Append numQubits and infidelity to the exact distribution cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "exact_dist_cache.bin";
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open exact distribution cache file for writing: " + cacheFilePath.string());
  }
  cacheFile.write(reinterpret_cast<const char*>(&numQubits), sizeof(int));
  cacheFile.write(reinterpret_cast<const char*>(&channelInfidelity), sizeof(double));
  cachedExactDist[numQubits].insert(QuantizeDouble(channelInfidelity));
}

std::unordered_map<std::string, double> ChannelBase::LoadSamplingDistributionFromFile(
    double channelInfidelity,
    int numQubits) const {
  const std::filesystem::path sampDir = GetChannelDir() / GetChannelIdentifier(true) / "SamplingDistributions";
  std::filesystem::path filePath =
      sampDir / (std::to_string(numQubits) + "q_" +
                 ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");

  std::unordered_map<std::string, double> distribution;
  std::ifstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    filePath = sampDir / (std::to_string(numQubits) + "q_" + ToScientificString(channelInfidelity) + ".bin");
    file.open(filePath, std::ios::binary);
  }
  if (!file.is_open()) {
    throw std::runtime_error("Unable to open sampling distribution file.");
  }

  size_t mapSize;
  file.read(reinterpret_cast<char*>(&mapSize), sizeof(size_t));
  for (size_t i = 0; i < mapSize; ++i) {
    size_t nameLength;
    file.read(reinterpret_cast<char*>(&nameLength), sizeof(size_t));
    std::string name(nameLength, ' ');
    file.read(&name[0], nameLength);
    double probability;
    file.read(reinterpret_cast<char*>(&probability), sizeof(double));
    distribution[name] = probability;
  }
  return distribution;
}

void ChannelBase::SaveSamplingDistributionToFile(
    double channelInfidelity,
    int numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "SamplingDistributions" /
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  size_t mapSize = distribution.size();
  file.write(reinterpret_cast<const char*>(&mapSize), sizeof(size_t));
  for (const auto& [name, probability] : distribution) {
    size_t nameLength = name.size();
    file.write(reinterpret_cast<const char*>(&nameLength), sizeof(size_t));
    file.write(name.data(), nameLength);
    file.write(reinterpret_cast<const char*>(&probability), sizeof(double));
  }

  // Append numQubits and infidelity to the sampling distribution cache file
  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "sampling_dist_cache.bin";
  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error("Failed to open sampling distribution cache file for writing: " + cacheFilePath.string());
  }
  cacheFile.write(reinterpret_cast<const char*>(&numQubits), sizeof(int));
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

  int cachedNumQubits;
  double cachedNoiseParameter;
  double cachedResolvedWrstInfidelity;
  while (cacheFile.read(reinterpret_cast<char*>(&cachedNumQubits), sizeof(int))) {
    cacheFile.read(reinterpret_cast<char*>(&cachedNoiseParameter), sizeof(double));
    cacheFile.read(reinterpret_cast<char*>(&cachedResolvedWrstInfidelity), sizeof(double));

    cachedResolvedChannelInfidelities[physicalMetric][cachedNumQubits]
        [QuantizeDouble(cachedNoiseParameter)] = cachedResolvedWrstInfidelity;
  }
}

void ChannelBase::SaveResolvedChannelInfidelityCacheEntryToFile(
    const std::filesystem::path& cacheFilePath,
    int numQubits,
    double noiseParameter,
    double resolvedWrstInfidelity) const {
  std::filesystem::create_directories(cacheFilePath.parent_path());

  std::ofstream cacheFile(cacheFilePath, std::ios::binary | std::ios::app);
  if (!cacheFile) {
    throw std::runtime_error(
        "Failed to open resolved channel infidelity cache file for writing: " +
        cacheFilePath.string());
  }

  cacheFile.write(reinterpret_cast<const char*>(&numQubits), sizeof(int));
  cacheFile.write(reinterpret_cast<const char*>(&noiseParameter), sizeof(double));
  cacheFile.write(reinterpret_cast<const char*>(&resolvedWrstInfidelity), sizeof(double));
}

void ChannelBase::SaveProportionallyScalingToFile() const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / ("scaling.bin");
  std::ofstream file(filePath, std::ios::binary);
  file.write(reinterpret_cast<const char*>(&scaling), sizeof(double));
}
