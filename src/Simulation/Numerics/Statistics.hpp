////////////////////////////////////////////////////////////
/// @file Statistics.hpp
/// @brief Statistical estimators, probability distributions, and sampling helpers.
///
/// This file defines statistical functions for quantum error correction analysis,
/// including weighted means, probability distributions, confidence intervals, importance-sampling
/// estimators, and sampling with or without replacement. Selected operations use standard-library parallel
/// execution policies.
/// SampleTruncatedNormal draws interval-conditioned normal values without clipping.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef STATISTICS_HPP
#define STATISTICS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <execution>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <valarray>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Denominator floor for relative estimator precision and convergence checks.
///
/// Shared by experiment stopping and fit-endpoint resolution. This protects
/// division near zero; it does not replace an observed variance or uncertainty.
////////////////////////////////////////////////////////////
inline constexpr double CONVERGENCE_RELATIVE_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @struct EstimatorStats
/// @brief Mean, variance, and potentially asymmetric confidence bounds for an estimator.
////////////////////////////////////////////////////////////
struct EstimatorStats {
    ////////////////////////////////////////////////////////////
    /// @brief Estimated mean.
    ////////////////////////////////////////////////////////////
    double mean = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Estimated variance of the mean.
    ////////////////////////////////////////////////////////////
    double variance = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Lower confidence bound.
    ////////////////////////////////////////////////////////////
    double lowerCI = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Upper confidence bound.
    ////////////////////////////////////////////////////////////
    double upperCI = 0.0;
};

////////////////////////////////////////////////////////////
/// @brief Number of parameter draws taken from the protected-fidelity quadrature for uncertainty propagation.
////////////////////////////////////////////////////////////
inline constexpr std::size_t ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT = 2000;

////////////////////////////////////////////////////////////
/// @brief Fraction of the population above which Sample() without replacement ranks or shuffles every element
///        instead of drawing and rejecting repeats.
////////////////////////////////////////////////////////////
inline constexpr double SAMPLE_SELECTION_SORT_FRACTION = 0.2;

////////////////////////////////////////////////////////////
/// @brief Draws a normal variate conditioned on an interval without clipping.
///
/// Uses tail-adapted exponential rejection or a narrow-interval uniform envelope to avoid subtracting nearly equal
/// normal cumulative distribution function (CDF) values. Draws come from DrawUnitInterval() and
/// DrawStandardNormal(), logarithms from PortableLog(), and the remaining arithmetic is correctly rounded, so a seed
/// gives the same values on every platform.
///
/// @param mean Unrestricted normal mean.
/// @param deviation Strictly positive finite standard deviation.
/// @param lower Lower interval endpoint, possibly negative infinity.
/// @param upper Upper interval endpoint, possibly positive infinity.
/// @param rng Caller-owned engine; advanced by every attempt's draws.
/// @return One finite draw inside the specified interval.
/// @throws std::runtime_error If @p mean or @p deviation is nonfinite, @p deviation is not positive, @p lower is not
///         below @p upper, or no draw is accepted within the attempt limit.
////////////////////////////////////////////////////////////
double SampleTruncatedNormal(double mean, double deviation, double lower, double upper, std::mt19937_64& rng);

////////////////////////////////////////////////////////////
/// @brief Computes the arithmetic mean (expected value) of a dataset.
///
/// This function calculates the mean value of the provided data, optionally using
/// weights. If no weights are provided, it returns the standard unweighted average.
/// Weighted means divide by the sum of weights; the weight sum must be nonzero.
///
/// @param data Input dataset.
/// @param weights Optional vector of weights for weighted mean.
/// @return The computed mean value.
/// @throws std::invalid_argument If data is empty or nonempty weights have a different size.
////////////////////////////////////////////////////////////
double Mean(const std::vector<double>& data, const std::vector<double>& weights = {});

////////////////////////////////////////////////////////////
/// @brief Median of a dataset; the mean of the two middle values for an even count.
///
/// @param values Input dataset.
/// @return The median.
/// @throws std::invalid_argument If values is empty.
////////////////////////////////////////////////////////////
double Median(std::vector<double> values);

////////////////////////////////////////////////////////////
/// @brief Generates an evenly-spaced range on a linear or log-10 scale.
///
/// Uses log-spacing when @p logScale is true, otherwise linear spacing.
/// For distinct bounds and resolution greater than one, generates exactly
/// @p resolution points, including both bounds up to floating-point roundoff.
/// Logarithmic bounds must be positive; this helper does not validate them.
///
/// * resolution == 0 returns an empty vector
/// * resolution == 1 or equal bounds returns { minValue }
///
/// @param minValue Range lower bound.
/// @param maxValue Range upper bound.
/// @param resolution Requested number of points; zero returns no points.
/// @param logScale true: logarithmic spacing (default); false: linear.
/// @return Sorted vector of generated values.
////////////////////////////////////////////////////////////
std::vector<double> GenerateRange(double minValue, double maxValue, std::size_t resolution, bool logScale = true);

////////////////////////////////////////////////////////////
/// @brief Computes the z-score corresponding to a two-sided confidence level under the normal distribution.
///
/// This function uses Newton-Raphson iteration on the inverse error function (erf^-1)
/// with an error-function residual tolerance of 1e-10 and at most 1000 iterations.
/// Reaching the iteration limit returns the last iterate without a convergence error.
///
/// @param confidenceLevel Confidence level as percentage (e.g., 95.0 for 95% confidence).
/// @return z-value corresponding to the provided confidence level.
/// @throws std::invalid_argument If the confidence level is at or outside (0, 100).
////////////////////////////////////////////////////////////
double NormalDistributionQuantile(double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Fits non-increasing binomial isotonic P(A|k) with P(A|0)=1.
///
/// Uses weighted pool-adjacent-violators on raw rates successes/trials with weights trials.
/// The returned predictor is piecewise-constant in k (right-continuous extension).
/// It selects the last pooled block whose starting fault count is at most k: gaps retain
/// the preceding rate and the final rate extends through the tail. Before the first retained
/// positive fault count the rate is one; an empty usable dataset returns one for every k.
/// Duplicate fault counts are summed. Recorded k=0 observations and nonpositive trial totals
/// are ignored. Counts must be finite with successes between zero and trials; this is not checked.
///
/// @param successesByFaultCount Pairs (k, accepted trial count) for sampled strata.
/// @param trialsByFaultCount Pairs of fault count and recorded configuration-attempt count.
/// @return Callable mapping fault count k to fitted P(A|k) in [0,1].
////////////////////////////////////////////////////////////
std::function<double(std::size_t)> FitBinomialIsotonic(
    const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount);

////////////////////////////////////////////////////////////
/// @brief Fits P(A|k) = a + (1 - a) exp(-(k/scale)^shape) with P(A|0) = 1.
///
/// Maximizes the binomial likelihood of the counts. The floor a is fitted on a log scale in [1e-12, 1] and the shape
/// in [0.1, 5]. Starting floors are 1e-12, one tenth and one half of the smallest positive observed rate, and half
/// the pooled rate, because acceptance can fall by orders of magnitude within a few faults and a floor started
/// above the tail traps the fit.
///
/// @param observations Rows {k, accepted, attempts} with k >= 1 and 0 <= accepted <= attempts.
/// @return Callable mapping fault count k to fitted P(A|k).
/// @throws std::invalid_argument If @p observations is empty or invalid, or every attempt was accepted or rejected.
////////////////////////////////////////////////////////////
std::function<double(std::size_t)> FitStretchedAcceptance(const std::vector<std::array<double, 3>>& observations);

////////////////////////////////////////////////////////////
/// @brief Builds an acceptance predictor P(A|k) from accepted and attempted proposal counts per fault count.
///
/// Every accepted count must be finite, nonnegative and listed once; every attempt count must be finite, at least
/// its accepted count, and listed once for exactly the fault counts of @p successesByFaultCount. All zero-fault
/// proposals must be accepted. Fault counts above zero with positive attempts are the observations. When every
/// observed proposal was accepted the predictor returns one; when none was, it returns zero for k > 0. Otherwise
/// the observations are fitted with FitStretchedAcceptance(). The predictor returns one at k = 0 in every case.
///
/// @param successesByFaultCount Pairs (k, accepted proposal count).
/// @param trialsByFaultCount Pairs (k, attempted proposal count, including rejections).
/// @param encodingName Encoding name that starts every error message, such as CliNR or FourTwoTwo.
/// @return Callable mapping fault count k to P(A|k) in [0, 1].
/// @throws std::invalid_argument If counts are nonfinite, negative, duplicated, inconsistent, reject a zero-fault
///         proposal, or contain no positive-fault observation with positive attempts.
////////////////////////////////////////////////////////////
std::function<double(std::size_t)> FitStretchedAcceptanceFromCounts(
    const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount,
    const std::string& encodingName);

////////////////////////////////////////////////////////////
/// @brief Builds P(k|A) from P(k) and a fitted per-stratum acceptance predictor.
///
/// @param faultDistribution Fault-count distribution P(k).
/// @param acceptancePredictor Fitted P(A|k) evaluated at integer fault counts.
/// @return Pairs normalized over the input support when the total acceptance mass is positive;
/// otherwise returns the unnormalized products. Inputs are not validated.
////////////////////////////////////////////////////////////
std::vector<std::pair<std::size_t, double>> BuildConditionalFaultDistribution(
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const std::function<double(std::size_t)>& acceptancePredictor);

////////////////////////////////////////////////////////////
/// @brief Computes the Binomial Probability Mass Function (PMF).
///
/// Uses log-factorials (lgamma) for numerical stability at large N.
///
/// @param numTrials The number of Bernoulli trials (N).
/// @param successProbability Success probability in [0, 1]; 0 and 1 return point masses at k = 0 and k = N.
///        The range is not validated.
/// @return A vector containing binomial PMF values from k = 0 to N.
////////////////////////////////////////////////////////////
std::vector<double> BinomialPMF(std::size_t numTrials, double successProbability);

////////////////////////////////////////////////////////////
/// @brief Computes the Poisson-Binomial Probability Mass Function (PMF) for a set of independent probabilities.
///
/// Uses an O(N) dynamic-programming array.
///
/// @param probabilities A vector of doubles representing the individual success probabilities.
///        Entries must lie in [0,1]; this condition is not checked.
/// @return A vector of doubles representing the probability for each value from [0, N].
////////////////////////////////////////////////////////////
std::vector<double> PoissonBinomialPMF(const std::vector<double>& probabilities);

////////////////////////////////////////////////////////////
/// @brief Computes the mean and variance of the Normalized Importance Sampling (NIS) estimator.
///
/// This function uses the following sufficient statistics:
/// - totalWeightSum: \f$\sum_i w_i\f$
/// - totalWeightExpectSum: \f$\sum_i w_i f_i\f$
/// - totalSqrWeightExpectSum: \f$\sum_i w_i^2 f_i\f$
/// - totalSqrWeightSqrExpectSum: \f$\sum_i w_i^2 f_i^2\f$
/// - totalSqrWeightSum: \f$\sum_i w_i^2\f$
///
/// Returns a plug-in variance of the ratio estimate and a symmetric normal interval using
/// the absolute value of that variance. Neither the returned variance nor the confidence interval (CI) is clamped.
///
/// @param totalWeightSum Sum of weights, \f$\sum_i w_i\f$.
/// @param totalWeightExpectSum Sum of weighted expectations, \f$\sum_i w_i f_i\f$.
/// @param totalSqrWeightExpectSum Sum \f$\sum_i w_i^2 f_i\f$.
/// @param totalSqrWeightSqrExpectSum Sum \f$\sum_i w_i^2 f_i^2\f$.
/// @param totalSqrWeightSum Sum \f$\sum_i w_i^2\f$.
/// @param confidenceLevel Confidence level used for lower/upper confidence bounds.
/// @return A tuple: {mean_NIS, variance_NIS, lowerCI, upperCI}
/// @throws std::runtime_error If totalWeightSum is zero.
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeNISEstimators(
    double totalWeightSum,
    double totalWeightExpectSum,
    double totalSqrWeightExpectSum,
    double totalSqrWeightSqrExpectSum,
    double totalSqrWeightSum,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes the mean and variance of the standard Importance Sampling (IS) estimator.
///
/// This function uses the following sufficient statistics:
/// - weightMagnitude: A scalar factor applied to all weights (optional normalization)
/// - totalWeightExpectSum: \f$\sum_i w_i f_i\f$
/// - totalSqrWeightSqrExpectSum: \f$\sum_i w_i^2 f_i^2\f$
/// - totalNumTrials: N
///
/// Uses the population second central moment divided by N, without a Bessel correction.
/// The symmetric normal interval uses the absolute variance; output bounds are not clamped.
///
/// @param weightMagnitude A multiplicative scaling factor for all weights.
/// @param totalWeightExpectSum Sum \f$\sum_i w_i f_i\f$.
/// @param totalSqrWeightSqrExpectSum Sum \f$\sum_i w_i^2 f_i^2\f$.
/// @param totalNumTrials Number of samples N.
/// @param confidenceLevel Confidence level used for lower/upper confidence bounds.
/// @return A tuple: {mean_IS, variance_IS, lowerCI, upperCI}
/// @throws std::runtime_error If totalNumTrials is not positive.
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeISEstimators(
    double weightMagnitude,
    double totalWeightExpectSum,
    double totalSqrWeightSqrExpectSum,
    double totalNumTrials,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes an IS estimator for the complementary observable @f$1-f@f$.
///
/// Uses the stored moments of @f$f@f$ to form
/// @f$\sum_i w_i(1-f_i)@f$ and @f$\sum_i w_i^2(1-f_i)^2@f$ without
/// subtracting a noisy fidelity estimate from one.
///
/// @param weightMagnitude Multiplicative denormalization applied to the stored importance weights.
/// @param totalWeightSum Stored sum @f$\sum_i w_i@f$.
/// @param totalSqrWeightSum Stored sum @f$\sum_i w_i^2@f$.
/// @param totalWeightExpectSum Stored sum @f$\sum_i w_i f_i@f$.
/// @param totalSqrWeightExpectSum Stored sum @f$\sum_i w_i^2 f_i@f$.
/// @param totalSqrWeightSqrExpectSum Stored sum @f$\sum_i w_i^2 f_i^2@f$.
/// @param totalNumTrials Number of sampled trials represented by the moments.
/// @param confidenceLevel Two-sided confidence level, expressed as a percentage.
/// @return A tuple: {mean complement, variance, lowerCI, upperCI}.
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeISComplementEstimators(
    double weightMagnitude,
    double totalWeightSum,
    double totalSqrWeightSum,
    double totalWeightExpectSum,
    double totalSqrWeightExpectSum,
    double totalSqrWeightSqrExpectSum,
    double totalNumTrials,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Selects the lower-variance direct or complemented IS fidelity estimate.
///
/// Evaluates both the direct estimator of @f$f@f$ and one minus the direct estimator of
/// @f$1-f@f$. Compares absolute variances, preferring a finite complementary variance over a
/// nonfinite direct variance; ties, including variances equal up to rounding (1e-12 of the second-moment terms),
/// retain the direct estimator. Both candidates use the supplied sufficient
/// statistics, so no individual trial data are required.
///
/// @param weightMagnitude Multiplicative denormalization applied to stored importance weights.
/// @param totalWeightSum Stored sum @f$\sum_i w_i@f$.
/// @param totalSqrWeightSum Stored sum @f$\sum_i w_i^2@f$.
/// @param totalWeightExpectSum Stored sum @f$\sum_i w_i f_i@f$.
/// @param totalSqrWeightExpectSum Stored sum @f$\sum_i w_i^2 f_i@f$.
/// @param totalSqrWeightSqrExpectSum Stored sum @f$\sum_i w_i^2 f_i^2@f$.
/// @param totalNumTrials Number of sampled trials represented by the moments.
/// @param confidenceLevel Two-sided confidence level, expressed as a percentage.
/// @return A tuple: {mean fidelity, variance, lowerCI, upperCI}.
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeMinimumVarianceISEstimators(
    double weightMagnitude,
    double totalWeightSum,
    double totalSqrWeightSum,
    double totalWeightExpectSum,
    double totalSqrWeightExpectSum,
    double totalSqrWeightSqrExpectSum,
    double totalNumTrials,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes a same-sample regression importance-sampling fidelity estimator.
///
/// Uses the known identity @f$E[W]=1@f$ as a control variate and estimates the regression
/// coefficient from the same samples. The returned variance is the IS plug-in variance of ComputeISEstimators()
/// applied to the adjusted observations. When the coefficient cannot be estimated reliably, the
/// function falls back to ComputeMinimumVarianceISEstimators().
/// Same-sample coefficient estimation can introduce finite-sample bias. Fewer than two samples,
/// numerically negligible weight variance, or nonfinite regression results trigger fallback;
/// fallback still requires a positive sample count. Intervals are symmetric normal approximations.
///
/// @param weightMagnitude Multiplicative denormalization applied to stored importance weights.
/// @param totalWeightSum Stored sum @f$\sum_i w_i@f$.
/// @param totalSqrWeightSum Stored sum @f$\sum_i w_i^2@f$.
/// @param totalWeightExpectSum Stored sum @f$\sum_i w_i f_i@f$.
/// @param totalSqrWeightExpectSum Stored sum @f$\sum_i w_i^2 f_i@f$.
/// @param totalSqrWeightSqrExpectSum Stored sum @f$\sum_i w_i^2 f_i^2@f$.
/// @param totalNumTrials Number of sampled trials represented by the moments.
/// @param confidenceLevel Two-sided confidence level, expressed as a percentage.
/// @return A tuple: {mean fidelity, variance, lowerCI, upperCI}.
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeRegressionISEstimators(
    double weightMagnitude,
    double totalWeightSum,
    double totalSqrWeightSum,
    double totalWeightExpectSum,
    double totalSqrWeightExpectSum,
    double totalSqrWeightSqrExpectSum,
    double totalNumTrials,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Relative half-width of a two-sided confidence interval about the mean.
///
/// Returns @f$\max(|L-\mu|, |U-\mu|) / \max(|\mu|, \mathrm{meanMagnitudeFloor})@f$.
///
/// @param mean Estimated mean.
/// @param lowerCI Lower confidence bound.
/// @param upperCI Upper confidence bound.
/// @param meanMagnitudeFloor Minimum denominator magnitude.
/// @return Relative CI width used for convergence checks.
////////////////////////////////////////////////////////////
double RelativeConfidenceIntervalWidth(
    double mean,
    double lowerCI,
    double upperCI,
    double meanMagnitudeFloor = CONVERGENCE_RELATIVE_FLOOR);

////////////////////////////////////////////////////////////
/// @brief Samples from the input data with or without replacement.
///
/// This function performs sampling on the provided data and returns
/// the sampled data. If weights are provided, they will be used
/// for weighted sampling.
///
/// @param data A vector of type T representing the input data.
/// @param numSamples Number of samples to take.
/// @param withReplacement Boolean flag for sampling with replacement (default: true).
/// @param weights Optional finite, nonnegative sampling weights. Their sum must be positive;
///        sampling without replacement requires at least numSamples positive weights.
///        Callers must satisfy these weight-value conditions; this function leaves them unchecked.
/// @param parallel An indicator of whether to run the function in parallel, if supported.
/// @return Tuple of sampled values and their original input weights (ones for unweighted sampling).
/// @throws std::invalid_argument If @p data is empty, @p numSamples exceeds its size without replacement, or nonempty
///         @p weights differ in size from @p data.
////////////////////////////////////////////////////////////
template <typename T>
std::tuple<std::vector<T>, std::vector<double>> Sample(
    const std::vector<T>& data,
    std::size_t numSamples,
    bool withReplacement = true,
    const std::vector<double>& weights = {},
    bool parallel = true) {
  // Loops drawing from this generator use std::execution::par, not par_unseq: unsequenced invocations on one thread
  // could interleave on its state, and constructing std::random_device on first use may lock or throw.
  auto MakeThreadLocalRng = []() -> std::mt19937& {
    ////////////////////////////////////////////////////////////
    /// @brief Per-thread random stream reused by sampling calls for this element type.
    ////////////////////////////////////////////////////////////
    thread_local std::mt19937 gen([] {
      std::random_device rd;
      return std::mt19937(rd());
    }());
    return gen;
  };

  if (data.empty()) {
    throw std::invalid_argument("Data cannot be empty.");
  }
  if (numSamples == 0) {
    return {{}, {}};
  }
  if (!withReplacement && numSamples > data.size()) {
    throw std::invalid_argument("Cannot sample more elements than available in the data without replacement.");
  }
  if (!weights.empty() && weights.size() != data.size()) {
    throw std::invalid_argument("The size of weights must match the size of the data.");
  }

  std::vector<T> sampledData(numSamples);
  std::vector<double> sampledWeights(numSamples);
  std::vector<std::size_t> sampledIndices(numSamples);

  if (!weights.empty()) {
    if (withReplacement) {
      std::discrete_distribution<std::size_t> dist(weights.begin(), weights.end());
      if (parallel) {
        std::for_each(std::execution::par, sampledIndices.begin(), sampledIndices.end(), [&](std::size_t& index) {
          std::mt19937& gen = MakeThreadLocalRng();
          index = dist(gen);
        });
      } else {
        std::mt19937& gen = MakeThreadLocalRng();
        for (auto& index : sampledIndices) {
          index = dist(gen);
        }
      }
    } else {
      // Algorithm branch (not parallel policy): large sample counts relative to the population use a
      // sort-based partial selection path; smaller counts use rejection sampling below.
      if (numSamples > SAMPLE_SELECTION_SORT_FRACTION * data.size()) {
        // Positive weights are ranked by random keys; non-positive weights follow them in index order.
        std::vector<double> modifiedWeights(weights.size(), 0.0);
        std::vector<std::size_t> indices;
        std::vector<std::size_t> nonPositiveIndices;
        indices.reserve(data.size());
        for (std::size_t index = 0; index < weights.size(); ++index) {
          if (weights[index] > 0.0) {
            indices.push_back(index);
          } else {
            nonPositiveIndices.push_back(index);
          }
        }

        if (parallel) {
          std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t index) {
            std::mt19937& gen = MakeThreadLocalRng();
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            double u = std::max(dist(gen), std::numeric_limits<double>::min());
            modifiedWeights[index] = std::log(u) / weights[index];
          });
          std::sort(std::execution::par_unseq, indices.begin(), indices.end(), [&](std::size_t i, std::size_t j) {
            return modifiedWeights[i] > modifiedWeights[j];
          });
        } else {
          std::mt19937& gen = MakeThreadLocalRng();
          std::uniform_real_distribution<double> dist(0.0, 1.0);
          for (const std::size_t index : indices) {
            double u = std::max(dist(gen), std::numeric_limits<double>::min());
            modifiedWeights[index] = std::log(u) / weights[index];
          }
          std::sort(std::execution::seq, indices.begin(), indices.end(), [&](std::size_t i, std::size_t j) {
            return modifiedWeights[i] > modifiedWeights[j];
          });
        }
        indices.insert(indices.end(), nonPositiveIndices.begin(), nonPositiveIndices.end());

        sampledIndices = std::vector<std::size_t>(indices.begin(), indices.begin() + numSamples);
      } else {
        std::mt19937& gen = MakeThreadLocalRng();
        std::discrete_distribution<std::size_t> dist(weights.begin(), weights.end());
        std::vector<char> selected(data.size(), 0);

        std::size_t sample = 0;
        while (sample < numSamples) {
          const std::size_t sampledIndex = dist(gen);
          if (!selected[sampledIndex]) {
            sampledIndices[sample] = sampledIndex;
            selected[sampledIndex] = 1;
            sample++;
          }
        }
      }
    }
  } else {
    if (withReplacement) {
      const std::size_t dataSize = data.size();
      std::uniform_int_distribution<std::size_t> dist(0, dataSize - 1);
      if (parallel) {
        std::for_each(std::execution::par, sampledIndices.begin(), sampledIndices.end(), [&](std::size_t& index) {
          std::mt19937& gen = MakeThreadLocalRng();
          index = dist(gen);
        });
      } else {
        std::mt19937& gen = MakeThreadLocalRng();
        for (auto& index : sampledIndices) {
          index = dist(gen);
        }
      }
    } else {
      std::mt19937& gen = MakeThreadLocalRng();
      // Uniform without weights: same threshold chooses shuffle-and-prefix vs rejection loop.
      if (numSamples > SAMPLE_SELECTION_SORT_FRACTION * data.size()) {
        std::vector<std::size_t> indices(data.size());
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        std::shuffle(indices.begin(), indices.end(), gen);
        sampledIndices = std::vector<std::size_t>(indices.begin(), indices.begin() + numSamples);
      } else {
        std::uniform_int_distribution<std::size_t> dist(0, data.size() - 1);
        std::vector<char> selected(data.size(), 0);

        std::size_t sample = 0;
        while (sample < numSamples) {
          const std::size_t sampledIndex = dist(gen);
          if (!selected[sampledIndex]) {
            sampledIndices[sample] = sampledIndex;
            selected[sampledIndex] = 1;
            sample++;
          }
        }
      }
    }
  }

  for (std::size_t s = 0; s < numSamples; s++) {
    sampledData[s] = data[sampledIndices[s]];
    if (weights.empty()) {
      sampledWeights[s] = 1.0;
    } else {
      sampledWeights[s] = weights[sampledIndices[s]];
    }
  }
  return {sampledData, sampledWeights};
}

#endif  // STATISTICS_HPP
