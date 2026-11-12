////////////////////////////////////////////////////////////
/// @file Statistics.cpp
/// @brief Statistical estimators, probability distributions, and sampling implementations.
///
/// This file contains the implementation of statistical functions for quantum error correction analysis
/// including weighted means, probability distributions, confidence intervals, and
/// importance-sampling estimators. Selected reductions use standard-library parallel execution policies;
/// iterative probability and fitting calculations are sequential.
/// Tail-adapted interval sampling supplies truncated-normal draws.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Statistics.hpp"

#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <nlopt.hpp>
#include <set>

////////////////////////////////////////////////////////////
/// @brief Rejection attempts SampleTruncatedNormal() makes before it reports numerical exhaustion.
////////////////////////////////////////////////////////////
static constexpr std::size_t TRUNCATED_NORMAL_MAXIMUM_ATTEMPTS = 100000;

////////////////////////////////////////////////////////////
/// @brief Variance difference, relative to the larger second-moment term, at which the direct and complemented
///        importance-sampling (IS) estimates tie.
////////////////////////////////////////////////////////////
static constexpr double VARIANCE_TIE_RELATIVE_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Multiple of machine epsilon, times the weight second-moment scale, at or below which the centered weight
///        variance counts as zero and the regression estimator falls back.
////////////////////////////////////////////////////////////
static constexpr double REGRESSION_WEIGHT_VARIANCE_EPSILON_MULTIPLE = 64.0;

////////////////////////////////////////////////////////////
/// @brief Distance from zero and one at which a stretched-acceptance probability is clamped inside the likelihood.
////////////////////////////////////////////////////////////
static constexpr double ACCEPTANCE_PROBABILITY_CLAMP = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Divisor of the smallest positive observed rate that gives the lowest data-based starting floor.
////////////////////////////////////////////////////////////
static constexpr double STRETCHED_ACCEPTANCE_START_FLOOR_DIVISOR = 10.0;

////////////////////////////////////////////////////////////
/// @brief Starting natural-log scales, relative to the largest observed fault count, of the stretched-acceptance fit.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 3> STRETCHED_ACCEPTANCE_START_LOG_SCALES = {-3.0, -1.0, 0.0};

////////////////////////////////////////////////////////////
/// @brief Starting stretch exponents of the stretched-acceptance fit.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 3> STRETCHED_ACCEPTANCE_START_SHAPES = {0.5, 1.0, 2.0};

////////////////////////////////////////////////////////////
/// @brief Bound on the magnitude of the fitted natural-log scale of the stretched-acceptance fit.
////////////////////////////////////////////////////////////
static constexpr double STRETCHED_ACCEPTANCE_LOG_SCALE_BOUND = 12.0;

////////////////////////////////////////////////////////////
/// @brief Smallest stretch exponent of the stretched-acceptance fit.
////////////////////////////////////////////////////////////
static constexpr double STRETCHED_ACCEPTANCE_MINIMUM_SHAPE = 0.1;

////////////////////////////////////////////////////////////
/// @brief Largest stretch exponent of the stretched-acceptance fit.
////////////////////////////////////////////////////////////
static constexpr double STRETCHED_ACCEPTANCE_MAXIMUM_SHAPE = 5.0;

////////////////////////////////////////////////////////////
/// @brief Relative parameter tolerance of each Nelder-Mead stretched-acceptance fit.
////////////////////////////////////////////////////////////
static constexpr double STRETCHED_ACCEPTANCE_RELATIVE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Objective evaluations allowed for each Nelder-Mead stretched-acceptance fit.
////////////////////////////////////////////////////////////
static constexpr int STRETCHED_ACCEPTANCE_MAXIMUM_EVALUATIONS = 4000;

double SampleTruncatedNormal(double mean, double deviation, double lower, double upper, std::mt19937_64& rng) {
  if (!std::isfinite(mean) || !std::isfinite(deviation) || !(deviation > 0.0) || !(lower < upper)) {
    throw std::runtime_error("SampleTruncatedNormal: invalid or collapsed interval");
  }
  double a = (lower - mean) / deviation;
  double b = (upper - mean) / deviation;
  const bool reflect = (b < 0.0);
  if (reflect) {
    const double oldA = a;
    a = -b;
    b = -oldA;
  }
  // Only correctly rounded operations and the portable draws are used, so a seed gives the same value everywhere.
  // 1 - DrawUnitInterval() lies in (0, 1], so PortableLog() of it is finite and nonpositive.
  for (std::size_t attempt = 0; attempt < TRUNCATED_NORMAL_MAXIMUM_ATTEMPTS; ++attempt) {
    double z;
    double logAcceptance = 0.0;
    if (std::isfinite(b - a) && (b - a) < 1.0 / std::max(1.0, std::abs(a))) {
      z = a + (b - a) * DrawUnitInterval(rng);
      const double mode = std::clamp(0.0, a, b);
      logAcceptance = -0.5 * (z - mode) * (z + mode);
    } else if (a > 0.0) {
      // hypot(a, 2) scaled by the larger argument so that neither overflow nor std::hypot's rounding enters.
      const double larger = std::max(a, 2.0);
      const double ratio = std::min(a, 2.0) / larger;
      const double rate = 0.5 * a + 0.5 * (larger * std::sqrt(1.0 + ratio * ratio));
      z = a - PortableLog(1.0 - DrawUnitInterval(rng)) / rate;
      logAcceptance = -0.5 * (z - rate) * (z - rate);
    } else {
      z = DrawStandardNormal(rng);
    }
    if (z < a || z > b || PortableLog(1.0 - DrawUnitInterval(rng)) > logAcceptance) {
      continue;
    }
    const double value = mean + deviation * (reflect ? -z : z);
    if (std::isfinite(value) && value >= lower && value <= upper) {
      return value;
    }
  }
  throw std::runtime_error("SampleTruncatedNormal: numerical sampling exhaustion");
}

double Mean(const std::vector<double>& data, const std::vector<double>& weights) {
  if (data.empty()) {
    throw std::invalid_argument("Data cannot be empty.");
  }

  if (weights.empty()) {
    return std::reduce(std::execution::par_unseq, data.begin(), data.end(), 0.0) / data.size();
  } else {
    if (weights.size() != data.size()) {
      throw std::invalid_argument("Weights size must match the data size.");
    }
    double weightedSum =
        std::transform_reduce(std::execution::par_unseq, data.begin(), data.end(), weights.begin(), 0.0);
    double weightSum = std::reduce(std::execution::par_unseq, weights.begin(), weights.end(), 0.0);
    return weightedSum / weightSum;
  }
}

double Median(std::vector<double> values) {
  if (values.empty()) {
    throw std::invalid_argument("Median: values cannot be empty.");
  }
  const std::size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  const double upper = values[middle];
  if (values.size() % 2 == 1) {
    return upper;
  }
  return 0.5 * (*std::max_element(values.begin(), values.begin() + middle) + upper);
}

std::vector<double> GenerateRange(double minValue, double maxValue, std::size_t resolution, bool logScale) {
  std::vector<double> values;
  if (resolution == 0) {
    return values;
  }
  if (resolution == 1 || minValue == maxValue) {
    values.push_back(minValue);
    return values;
  }

  if (logScale) {
    double logMin = std::log10(minValue);
    double logMax = std::log10(maxValue);
    double step = (logMax - logMin) / (resolution - 1);
    for (std::size_t i = 0; i < resolution; i++) {
      values.push_back(std::pow(10.0, logMin + i * step));
    }
  } else {
    double step = (maxValue - minValue) / (resolution - 1);
    for (std::size_t i = 0; i < resolution; i++) {
      values.push_back(minValue + i * step);
    }
  }

  std::sort(values.begin(), values.end());
  return values;
}

double NormalDistributionQuantile(double confidenceLevel) {
  if (confidenceLevel <= 0.0 || confidenceLevel >= 100.0) {
    throw std::invalid_argument("Confidence level must be between 0 and 100.");
  }

  confidenceLevel /= 100.0;
  confidenceLevel = 1 - ((1 - confidenceLevel) / 2);

  constexpr std::size_t maxIterations = 1000;
  double tolerance = 1e-10;
  double erfInv = (2 * confidenceLevel - 1) * 0.7071067811865476;  // sqrt(2) / 2 for a good initial guess
  for (std::size_t i = 0; i < maxIterations; ++i) {
    double error = std::erf(erfInv) - (2 * confidenceLevel - 1);
    if (std::fabs(error) < tolerance) {
      break;
    }
    double deltaErfInv = error / (2.0 / std::sqrt(M_PI) * std::exp(-erfInv * erfInv));
    erfInv -= deltaErfInv;
  }

  return std::sqrt(2.0) * erfInv;
}

std::vector<double> BinomialPMF(std::size_t numTrials, double successProbability) {
  std::vector<double> pmf(numTrials + 1);
  if (numTrials == 0 || successProbability == 0.0 || successProbability == 1.0) {
    pmf[(successProbability == 1.0) ? numTrials : 0] = 1.0;
    return pmf;
  }
  const double logP = std::log(successProbability);
  const double log1mP = std::log(1.0 - successProbability);

  for (std::size_t k = 0; k <= numTrials; ++k) {
    const double logChoose = std::lgamma(numTrials + 1) - std::lgamma(k + 1) - std::lgamma(numTrials - k + 1);
    const double logProb = logChoose + k * logP + (numTrials - k) * log1mP;
    pmf[k] = std::exp(logProb);
  }

  return pmf;
}

std::vector<double> PoissonBinomialPMF(const std::vector<double>& probabilities) {
  const std::size_t N = probabilities.size();

  std::vector<double> dp(N + 1, 0.0);
  dp[0] = 1.0;

  for (std::size_t k = 0; k < probabilities.size(); k++) {
    double p_k = probabilities[k];
    for (std::size_t n = k + 1; n > 0; --n) {
      dp[n] = dp[n] * (1 - p_k) + dp[n - 1] * p_k;
    }
    dp[0] *= (1 - p_k);
  }

  return dp;
}

std::tuple<double, double, double, double> ComputeNISEstimators(
    double totalWeightSum,
    double totalWeightExpectSum,
    double totalSqrWeightExpectSum,
    double totalSqrWeightSqrExpectSum,
    double totalSqrWeightSum,
    double confidenceLevel) {
  if (totalWeightSum == 0.0) {
    throw std::runtime_error("ComputeNISEstimators: totalWeightSum is zero.");
  }

  double zScore = NormalDistributionQuantile(confidenceLevel);
  double mean = totalWeightExpectSum / totalWeightSum;
  double variance = totalSqrWeightSqrExpectSum;
  variance -= 2.0 * mean * totalSqrWeightExpectSum;
  variance += (mean * mean) * totalSqrWeightSum;
  variance /= (totalWeightSum * totalWeightSum);
  double halfCI = zScore * std::sqrt(std::fabs(variance));
  double lowerCI = mean - halfCI;
  double upperCI = mean + halfCI;

  return {mean, variance, lowerCI, upperCI};
}

std::tuple<double, double, double, double> ComputeISEstimators(
    double weightMagnitude,
    double totalWeightExpectSum,
    double totalSqrWeightSqrExpectSum,
    double totalNumTrials,
    double confidenceLevel) {
  if (totalNumTrials <= 0) {
    throw std::runtime_error("ComputeISEstimators: totalNumTrials must be > 0.");
  }

  double zScore = NormalDistributionQuantile(confidenceLevel);
  double mean = weightMagnitude * totalWeightExpectSum / totalNumTrials;
  double variance = ((weightMagnitude * weightMagnitude) * totalSqrWeightSqrExpectSum / totalNumTrials) - (mean * mean);
  variance /= totalNumTrials;
  double halfCI = zScore * std::sqrt(std::fabs(variance));
  double lowerCI = mean - halfCI;
  double upperCI = mean + halfCI;

  return {mean, variance, lowerCI, upperCI};
}

std::tuple<double, double, double, double> ComputeISComplementEstimators(
    const double weightMagnitude,
    const double totalWeightSum,
    const double totalSqrWeightSum,
    const double totalWeightExpectSum,
    const double totalSqrWeightExpectSum,
    const double totalSqrWeightSqrExpectSum,
    const double totalNumTrials,
    const double confidenceLevel) {
  const double totalWeightComplementSum = totalWeightSum - totalWeightExpectSum;
  const double totalSqrWeightSqrComplementSum =
      totalSqrWeightSum - 2.0 * totalSqrWeightExpectSum + totalSqrWeightSqrExpectSum;
  return ComputeISEstimators(
      weightMagnitude,
      totalWeightComplementSum,
      std::max(0.0, totalSqrWeightSqrComplementSum),
      totalNumTrials,
      confidenceLevel);
}

std::tuple<double, double, double, double> ComputeMinimumVarianceISEstimators(
    const double weightMagnitude,
    const double totalWeightSum,
    const double totalSqrWeightSum,
    const double totalWeightExpectSum,
    const double totalSqrWeightExpectSum,
    const double totalSqrWeightSqrExpectSum,
    const double totalNumTrials,
    const double confidenceLevel) {
  const auto direct = ComputeISEstimators(
      weightMagnitude, totalWeightExpectSum, totalSqrWeightSqrExpectSum, totalNumTrials, confidenceLevel);
  const auto complement = ComputeISComplementEstimators(
      weightMagnitude,
      totalWeightSum,
      totalSqrWeightSum,
      totalWeightExpectSum,
      totalSqrWeightExpectSum,
      totalSqrWeightSqrExpectSum,
      totalNumTrials,
      confidenceLevel);

  const auto [directMean, directVariance, directLowerCI, directUpperCI] = direct;
  const auto [complementMean, complementVariance, complementLowerCI, complementUpperCI] = complement;
  const double complementSecondMoment = totalSqrWeightSum - 2.0 * totalSqrWeightExpectSum + totalSqrWeightSqrExpectSum;
  const double roundingScale = weightMagnitude * weightMagnitude *
      std::max(std::fabs(totalSqrWeightSqrExpectSum), std::fabs(complementSecondMoment)) /
      (totalNumTrials * totalNumTrials);
  const bool tied = (std::fabs(complementVariance - directVariance) <= VARIANCE_TIE_RELATIVE_TOLERANCE * roundingScale);
  const bool useComplement =
      (std::isfinite(complementVariance) &&
       (!std::isfinite(directVariance) || (!tied && std::fabs(complementVariance) < std::fabs(directVariance))));
  if (!useComplement) {
    return direct;
  }
  return {1.0 - complementMean, complementVariance, 1.0 - complementUpperCI, 1.0 - complementLowerCI};
}

std::tuple<double, double, double, double> ComputeRegressionISEstimators(
    const double weightMagnitude,
    const double totalWeightSum,
    const double totalSqrWeightSum,
    const double totalWeightExpectSum,
    const double totalSqrWeightExpectSum,
    const double totalSqrWeightSqrExpectSum,
    const double totalNumTrials,
    const double confidenceLevel) {
  const auto Fallback = [&]() {
    return ComputeMinimumVarianceISEstimators(
        weightMagnitude,
        totalWeightSum,
        totalSqrWeightSum,
        totalWeightExpectSum,
        totalSqrWeightExpectSum,
        totalSqrWeightSqrExpectSum,
        totalNumTrials,
        confidenceLevel);
  };
  if (totalNumTrials < 2.0) {
    return Fallback();
  }

  const double centeredWeightSqrSum = totalSqrWeightSum - (totalWeightSum * totalWeightSum / totalNumTrials);
  const double denominatorScale =
      std::max({1.0, std::fabs(totalSqrWeightSum), std::fabs(totalWeightSum * totalWeightSum / totalNumTrials)});
  if (!std::isfinite(centeredWeightSqrSum) ||
      centeredWeightSqrSum <=
          REGRESSION_WEIGHT_VARIANCE_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon() * denominatorScale) {
    return Fallback();
  }

  const double centeredWeightExpectationSum =
      totalSqrWeightExpectSum - (totalWeightSum * totalWeightExpectSum / totalNumTrials);
  const double beta = centeredWeightExpectationSum / centeredWeightSqrSum;
  if (!std::isfinite(beta)) {
    return Fallback();
  }

  const double meanWeightedExpectation = weightMagnitude * totalWeightExpectSum / totalNumTrials;
  const double meanWeightControl = weightMagnitude * totalWeightSum / totalNumTrials - 1.0;
  const double mean = meanWeightedExpectation - beta * meanWeightControl;

  const double weightMagnitudeSqr = weightMagnitude * weightMagnitude;
  const double totalAdjustedSqrSum = weightMagnitudeSqr * totalSqrWeightSqrExpectSum -
      2.0 * beta * (weightMagnitudeSqr * totalSqrWeightExpectSum - weightMagnitude * totalWeightExpectSum) +
      beta * beta * (weightMagnitudeSqr * totalSqrWeightSum - 2.0 * weightMagnitude * totalWeightSum + totalNumTrials);
  double variance = totalAdjustedSqrSum / totalNumTrials - mean * mean;
  variance /= totalNumTrials;
  if (!std::isfinite(mean) || !std::isfinite(variance)) {
    return Fallback();
  }

  const double halfCI = NormalDistributionQuantile(confidenceLevel) * std::sqrt(std::fabs(variance));
  return {mean, variance, mean - halfCI, mean + halfCI};
}

double RelativeConfidenceIntervalWidth(double mean, double lowerCI, double upperCI, double meanMagnitudeFloor) {
  const double meanDenominator = std::max(std::fabs(mean), meanMagnitudeFloor);
  const double relativeLower = std::fabs(lowerCI - mean) / meanDenominator;
  const double relativeUpper = std::fabs(upperCI - mean) / meanDenominator;
  return std::max(relativeLower, relativeUpper);
}

std::function<double(std::size_t)> FitBinomialIsotonic(
    const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount) {
  std::map<std::size_t, std::pair<double, double>> aggregated;
  for (const auto& [faultCount, successes] : successesByFaultCount) {
    aggregated[faultCount].first += successes;
  }
  for (const auto& [faultCount, trials] : trialsByFaultCount) {
    aggregated[faultCount].second += trials;
  }

  ////////////////////////////////////////////////////////////
  /// @struct IsotonicBlock
  /// @brief Pooled binomial observations with a common fitted acceptance rate.
  ////////////////////////////////////////////////////////////
  struct IsotonicBlock {
      ////////////////////////////////////////////////////////////
      /// @brief First fault count in this pooled block.
      ////////////////////////////////////////////////////////////
      std::size_t kMin = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Last fault count in this pooled block.
      ////////////////////////////////////////////////////////////
      std::size_t kMax = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Sum of accepted counts in the block.
      ////////////////////////////////////////////////////////////
      double successes = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Sum of attempted counts in the block.
      ////////////////////////////////////////////////////////////
      double trials = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Returns successes/trials, or zero when trials is not positive.
      ///
      /// @return Pooled acceptance rate; zero for a nonpositive attempt count.
      ////////////////////////////////////////////////////////////
      double Rate() const {
        if (!(trials > 0.0)) {
          return 0.0;
        }
        return successes / trials;
      }
  };

  std::vector<IsotonicBlock> blocks;
  blocks.reserve(aggregated.size() + 1);
  blocks.push_back({0, 0, 1.0, 1.0});

  for (const auto& [faultCount, mass] : aggregated) {
    if (faultCount == 0 || !(mass.second > 0.0)) {
      continue;
    }
    blocks.push_back({faultCount, faultCount, mass.first, mass.second});
  }

  std::sort(
      blocks.begin() + 1, blocks.end(), [](const IsotonicBlock& a, const IsotonicBlock& b) { return a.kMin < b.kMin; });

  bool merged = true;
  while (merged && blocks.size() > 1) {
    merged = false;
    for (std::size_t index = 0; index + 1 < blocks.size(); ++index) {
      if (blocks[index].Rate() >= blocks[index + 1].Rate()) {
        continue;
      }
      IsotonicBlock pooled;
      pooled.kMin = blocks[index].kMin;
      pooled.kMax = blocks[index + 1].kMax;
      pooled.successes = blocks[index].successes + blocks[index + 1].successes;
      pooled.trials = blocks[index].trials + blocks[index + 1].trials;
      blocks[index] = pooled;
      blocks.erase(blocks.begin() + static_cast<std::ptrdiff_t>(index + 1));
      merged = true;
      break;
    }
  }

  if (!blocks.empty()) {
    blocks.front().successes = 1.0;
    blocks.front().trials = 1.0;
    blocks.front().kMin = 0;
    blocks.front().kMax = 0;
  }

  const std::vector<IsotonicBlock> fittedBlocks = blocks;
  return [fittedBlocks](std::size_t faultCount) -> double {
    for (auto blockIt = fittedBlocks.rbegin(); blockIt != fittedBlocks.rend(); ++blockIt) {
      if (blockIt->kMin <= faultCount) {
        return std::clamp(blockIt->Rate(), 0.0, 1.0);
      }
    }
    return std::clamp(fittedBlocks.front().Rate(), 0.0, 1.0);
  };
}

std::function<double(std::size_t)> FitStretchedAcceptance(const std::vector<std::array<double, 3>>& observations) {
  if (observations.empty()) {
    throw std::invalid_argument("FitStretchedAcceptance: no observations");
  }
  double total = 0.0;
  double accepted = 0.0;
  double maximum = 1.0;
  double smallestRate = 1.0;
  for (const auto& [k, successes, attempts] : observations) {
    if (!(k >= 1.0) || !(attempts > 0.0) || successes < 0.0 || successes > attempts) {
      throw std::invalid_argument("FitStretchedAcceptance: invalid observation");
    }
    maximum = std::max(maximum, k);
    total += attempts;
    accepted += successes;
    if (successes > 0.0) {
      smallestRate = std::min(smallestRate, successes / attempts);
    }
  }
  if (accepted == 0.0 || accepted == total) {
    throw std::invalid_argument("FitStretchedAcceptance: counts must mix accepted and rejected attempts");
  }
  std::vector<std::array<double, 3>> rows = observations;
  for (auto& row : rows) {
    row[0] /= maximum;
    row[1] /= total;
    row[2] /= total;
  }
  constexpr double minimumFloor = 1e-12;
  const auto NegativeLogLikelihood = [](const std::vector<double>& p, std::vector<double>&, void* context) {
    const auto& data = *static_cast<const std::vector<std::array<double, 3>>*>(context);
    const double floor = std::exp(p[0]);
    double loss = 0.0;
    for (const auto& [k, successes, attempts] : data) {
      const double q = std::clamp(
          floor + (1.0 - floor) * std::exp(-std::pow(k / std::exp(p[1]), p[2])),
          ACCEPTANCE_PROBABILITY_CLAMP,
          1.0 - ACCEPTANCE_PROBABILITY_CLAMP);
      loss -= successes * std::log(q) + (attempts - successes) * std::log1p(-q);
    }
    return loss;
  };
  std::vector<double> best;
  double bestLoss = std::numeric_limits<double>::infinity();
  for (const double floor :
       {minimumFloor,
        smallestRate / STRETCHED_ACCEPTANCE_START_FLOOR_DIVISOR,
        smallestRate / 2.0,
        0.5 * accepted / total}) {
    for (const double logScale : STRETCHED_ACCEPTANCE_START_LOG_SCALES) {
      for (const double shape : STRETCHED_ACCEPTANCE_START_SHAPES) {
        std::vector<double> parameters{std::log(std::max(floor, minimumFloor)), logScale, shape};
        nlopt::opt optimizer(nlopt::LN_NELDERMEAD, 3);
        optimizer.set_lower_bounds(
            {std::log(minimumFloor), -STRETCHED_ACCEPTANCE_LOG_SCALE_BOUND, STRETCHED_ACCEPTANCE_MINIMUM_SHAPE});
        optimizer.set_upper_bounds({0.0, STRETCHED_ACCEPTANCE_LOG_SCALE_BOUND, STRETCHED_ACCEPTANCE_MAXIMUM_SHAPE});
        optimizer.set_min_objective(NegativeLogLikelihood, &rows);
        optimizer.set_xtol_rel(STRETCHED_ACCEPTANCE_RELATIVE_TOLERANCE);
        optimizer.set_maxeval(STRETCHED_ACCEPTANCE_MAXIMUM_EVALUATIONS);
        double loss;
        try {
          optimizer.optimize(parameters, loss);
        } catch (const nlopt::roundoff_limited&) {
          std::vector<double> unusedGradient;
          loss = NegativeLogLikelihood(parameters, unusedGradient, &rows);
        }
        if (loss < bestLoss) {
          bestLoss = loss;
          best = parameters;
        }
      }
    }
  }
  return [floor = std::exp(best[0]), scale = maximum * std::exp(best[1]), shape = best[2]](std::size_t k) {
    return ((k == 0) ? 1.0 : floor + (1.0 - floor) * std::exp(-std::pow(static_cast<double>(k) / scale, shape)));
  };
}

std::function<double(std::size_t)> FitStretchedAcceptanceFromCounts(
    const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount,
    const std::string& encodingName) {
  std::map<std::size_t, double> successes;
  for (const auto& [k, accepted] : successesByFaultCount) {
    if (!std::isfinite(accepted) || accepted < 0.0 || !successes.emplace(k, accepted).second) {
      throw std::invalid_argument(encodingName + " acceptance: invalid or duplicate accepted counts");
    }
  }
  std::vector<std::array<double, 3>> rows;
  std::set<std::size_t> seen;
  double total = 0.0;
  double accepted = 0.0;
  for (const auto& [k, attempts] : trialsByFaultCount) {
    if (!seen.insert(k).second || !successes.contains(k) || !std::isfinite(attempts) || attempts < successes.at(k)) {
      throw std::invalid_argument(encodingName + " acceptance: inconsistent proposal counts");
    }
    if (k == 0 && successes.at(k) != attempts) {
      throw std::invalid_argument(encodingName + " acceptance: zero-fault proposals must be accepted");
    }
    if (k > 0 && attempts > 0.0) {
      rows.push_back({static_cast<double>(k), successes.at(k), attempts});
      total += attempts;
      accepted += successes.at(k);
    }
  }
  if (seen.size() != successes.size() || rows.empty()) {
    throw std::invalid_argument(encodingName + " acceptance: missing positive-fault observations");
  }
  if (accepted == total || accepted == 0.0) {
    return [allAccepted = (accepted == total)](std::size_t k) { return ((k == 0 || allAccepted) ? 1.0 : 0.0); };
  }
  return FitStretchedAcceptance(rows);
}

std::vector<std::pair<std::size_t, double>> BuildConditionalFaultDistribution(
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const std::function<double(std::size_t)>& acceptancePredictor) {
  double normalizationMass = 0.0;
  std::vector<std::pair<std::size_t, double>> conditionalDistribution;
  conditionalDistribution.reserve(faultDistribution.size());
  for (const auto& [faultCount, faultProbability] : faultDistribution) {
    const double acceptanceProbability = acceptancePredictor(faultCount);
    normalizationMass += faultProbability * acceptanceProbability;
    conditionalDistribution.emplace_back(faultCount, faultProbability * acceptanceProbability);
  }
  if (normalizationMass > 0.0) {
    for (auto& [faultCount, conditionalProbability] : conditionalDistribution) {
      (void)(faultCount);
      conditionalProbability /= normalizationMass;
    }
  }
  return conditionalDistribution;
}
