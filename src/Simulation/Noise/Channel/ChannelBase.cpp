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
        {"Kraus", "PTM", "ExactDistributions", "SamplingDistributions", "PhysicalMetrics"});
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
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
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
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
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

  std::size_t mapSize;
  file.read(reinterpret_cast<char*>(&mapSize), sizeof(std::size_t));
  for (std::size_t i = 0; i < mapSize; ++i) {
    std::size_t nameLength;
    file.read(reinterpret_cast<char*>(&nameLength), sizeof(std::size_t));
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
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "ExactDistributions" /
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  std::size_t mapSize = distribution.size();
  file.write(reinterpret_cast<const char*>(&mapSize), sizeof(std::size_t));
  for (const auto& [name, probability] : distribution) {
    std::size_t nameLength = name.size();
    file.write(reinterpret_cast<const char*>(&nameLength), sizeof(std::size_t));
    file.write(name.data(), nameLength);
    file.write(reinterpret_cast<const char*>(&probability), sizeof(double));
  }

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

  std::size_t mapSize;
  file.read(reinterpret_cast<char*>(&mapSize), sizeof(std::size_t));
  for (std::size_t i = 0; i < mapSize; ++i) {
    std::size_t nameLength;
    file.read(reinterpret_cast<char*>(&nameLength), sizeof(std::size_t));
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
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "SamplingDistributions" /
      (std::to_string(numQubits) + "q_" + ToScientificString(RepresentativeDouble(QuantizeDouble(channelInfidelity))) + ".bin");
  std::filesystem::create_directories(filePath.parent_path());

  std::ofstream file(filePath, std::ios::binary);
  std::size_t mapSize = distribution.size();
  file.write(reinterpret_cast<const char*>(&mapSize), sizeof(std::size_t));
  for (const auto& [name, probability] : distribution) {
    std::size_t nameLength = name.size();
    file.write(reinterpret_cast<const char*>(&nameLength), sizeof(std::size_t));
    file.write(name.data(), nameLength);
    file.write(reinterpret_cast<const char*>(&probability), sizeof(double));
  }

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
