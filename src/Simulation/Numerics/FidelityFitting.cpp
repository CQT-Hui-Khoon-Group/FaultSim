////////////////////////////////////////////////////////////
/// @file FidelityFitting.cpp
/// @brief Shared encoding-selected fidelity fitting and paired uncertainty propagation.
///
/// Implements the bounded stretched model for None, CliNR, repetition, Steane and surface
/// codes, with likelihood-grid draws and a measured-strata fallback, a protected robust
/// decay for FourTwoTwo whose uncertainty integrates the bounded likelihood and shared
/// penalties, and a strength-dependent model for unitary noise where nothing is corrected,
/// sampled by Metropolis.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FidelityFitting.hpp"

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <alglib/optimization.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

////////////////////////////////////////////////////////////
/// @brief Exponential argument above which exp(-exp(log hazard)) underflows, so the curve equals its tail.
////////////////////////////////////////////////////////////
static constexpr double EXP_UNDERFLOW_ARGUMENT = 745.0;

////////////////////////////////////////////////////////////
/// @brief Mean fault probability at which the protected model's weak-noise suppression ends, shared across channels
///        and metrics.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_DENSITY_CROSSOVER = 0.3;

////////////////////////////////////////////////////////////
/// @brief Residual magnitude above which the protected Student-t loss uses its logarithmic form, so z * z cannot
///        overflow.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_LARGE_RESIDUAL = 1e150;

////////////////////////////////////////////////////////////
/// @brief Width of the protected model's penalty on log(lambda) about its center.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_LOG_SCALE_PENALTY_WIDTH = 1.5;

////////////////////////////////////////////////////////////
/// @brief Center of the protected model's penalty on beta.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_BETA_PENALTY_CENTER = 1.5;

////////////////////////////////////////////////////////////
/// @brief Width of the protected model's penalty on beta.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_BETA_PENALTY_WIDTH = 0.75;

////////////////////////////////////////////////////////////
/// @brief Smallest protected-quadrature resolution accepted by GetProtectedFidelityParameterSamples().
////////////////////////////////////////////////////////////
static constexpr std::size_t PROTECTED_MINIMUM_QUADRATURE_RESOLUTION = 8;

////////////////////////////////////////////////////////////
/// @brief Largest protected-quadrature resolution accepted by GetProtectedFidelityParameterSamples().
////////////////////////////////////////////////////////////
static constexpr std::size_t PROTECTED_MAXIMUM_QUADRATURE_RESOLUTION = 1024;

////////////////////////////////////////////////////////////
/// @brief Lower corner (log(lambda), beta) of the protected model's parameter box.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 2> PROTECTED_PARAMETER_LOWER = {-5.0, 0.25};

////////////////////////////////////////////////////////////
/// @brief Upper corner (log(lambda), beta) of the protected model's parameter box.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 2> PROTECTED_PARAMETER_UPPER = {10.0, 4.0};

////////////////////////////////////////////////////////////
/// @brief Smallest mode-centered cell scale of the protected quadrature.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_MINIMUM_CELL_WIDTH = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Starting beta values of the protected Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 2> PROTECTED_BETA_STARTS = {1.0, 2.5};

////////////////////////////////////////////////////////////
/// @brief Finite-difference step of the protected Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_DIFFERENCE_STEP = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Step-size stopping tolerance of the protected Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_STEP_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Iteration limit of the protected Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr int PROTECTED_MAXIMUM_ITERATIONS = 1000;

////////////////////////////////////////////////////////////
/// @brief ALGLIB (the numerical library) termination type of a Levenberg-Marquardt fit stopped by its iteration limit.
////////////////////////////////////////////////////////////
static constexpr int ALGLIB_ITERATION_LIMIT_TERMINATION = 5;

////////////////////////////////////////////////////////////
/// @brief Resolution of the first protected quadrature, refined until its summaries settle.
////////////////////////////////////////////////////////////
static constexpr std::size_t PROTECTED_INITIAL_QUADRATURE_RESOLUTION = 64;

////////////////////////////////////////////////////////////
/// @brief Successive resolutions tried while refining the protected quadrature.
////////////////////////////////////////////////////////////
static constexpr std::array<std::size_t, 4> PROTECTED_REFINED_QUADRATURE_RESOLUTIONS = {128, 256, 512, 1024};

////////////////////////////////////////////////////////////
/// @brief Largest change of any summarized protected fidelity at which a quadrature refinement is accepted.
////////////////////////////////////////////////////////////
static constexpr double PROTECTED_QUADRATURE_REFINEMENT_TOLERANCE = 0.005;

////////////////////////////////////////////////////////////
/// @brief Tolerance on the correction order (t + 1)/alpha that keeps an order just above an integer at that integer.
////////////////////////////////////////////////////////////
static constexpr double FAULT_ORDER_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Tolerance on (t + 1)/alpha in GetBoundedProtectedRange() that keeps an exponent slightly below one at m = t.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_RANGE_ORDER_TOLERANCE = 0.05;

////////////////////////////////////////////////////////////
/// @brief Decay scale lambda at the center of the bounded model's ridge.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_RIDGE_CENTER_SCALE = 3.0;

////////////////////////////////////////////////////////////
/// @brief Smallest damping, relative to the larger Hessian diagonal, added to each free coordinate of a Newton step.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_RELATIVE_DAMPING_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Damping of the first bounded Newton step.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_INITIAL_DAMPING = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Factor by which the bounded minimizer raises damping after a rejected step.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_DAMPING_GROWTH = 10.0;

////////////////////////////////////////////////////////////
/// @brief Factor by which the bounded minimizer lowers damping after an accepted step.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_DAMPING_REDUCTION = 0.1;

////////////////////////////////////////////////////////////
/// @brief Smallest damping the bounded minimizer lowers to.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_MINIMUM_DAMPING = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Starting decay scales lambda of FitBoundedProblem().
////////////////////////////////////////////////////////////
static constexpr std::array<double, 3> BOUNDED_START_SCALES = {1.0, 4.0, 16.0};

////////////////////////////////////////////////////////////
/// @brief Starting stretch exponents beta of FitBoundedProblem().
////////////////////////////////////////////////////////////
static constexpr std::array<double, 2> BOUNDED_START_SHAPES = {1.0, 3.0};

////////////////////////////////////////////////////////////
/// @brief Largest decay scale lambda per circuit fault location N.
////////////////////////////////////////////////////////////
static constexpr double LARGEST_DECAY_SCALE_PER_LOCATION = 10.0;

////////////////////////////////////////////////////////////
/// @brief Smallest decay scale lambda of the bounded and strength-dependent fits.
////////////////////////////////////////////////////////////
static constexpr double SMALLEST_DECAY_SCALE = 0.05;

////////////////////////////////////////////////////////////
/// @brief Smallest stretch exponent beta of bounded fits without a slope cap.
////////////////////////////////////////////////////////////
static constexpr double BOUNDED_MINIMUM_SHAPE = 0.1;

////////////////////////////////////////////////////////////
/// @brief Largest stretch exponent beta of the bounded and strength-dependent fits.
////////////////////////////////////////////////////////////
static constexpr double LARGEST_DECAY_SHAPE = 16.0;

////////////////////////////////////////////////////////////
/// @brief Value mixed into the fit's draw seed for the measured-edge draws of a failing guarantee.
////////////////////////////////////////////////////////////
static constexpr std::uint32_t GUARANTEE_EDGE_SEED_SALT = 0x5bd1e995U;

////////////////////////////////////////////////////////////
/// @brief Largest distance from one of a positive-point fault distribution's total probability.
////////////////////////////////////////////////////////////
static constexpr double FAULT_DISTRIBUTION_SUM_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Smallest log c, the log of the strength-dependent model's real-error fraction per fault probability.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_MINIMUM_LOG_REAL_FRACTION_SCALE = -7.0;

////////////////////////////////////////////////////////////
/// @brief Smallest stretch exponent beta of the strength-dependent fit.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_MINIMUM_SHAPE = 0.5;

////////////////////////////////////////////////////////////
/// @brief Starting (log c, log lambda, log beta) of the strength-dependent Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr std::array<std::array<double, 3>, 4> STRENGTH_DEPENDENT_STARTS = {
    {{0.0, 0.0, 0.0}, {1.0, 1.0, 0.5}, {-1.0, 0.5, 1.0}, {2.0, 2.0, 0.0}}};

////////////////////////////////////////////////////////////
/// @brief Distance inside the parameter box at which strength-dependent starts are clipped.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_START_MARGIN = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Finite-difference step of the strength-dependent Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_DIFFERENCE_STEP = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Step-size stopping tolerance of the strength-dependent Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_STEP_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Iteration limit of the strength-dependent Levenberg-Marquardt fit.
////////////////////////////////////////////////////////////
static constexpr int STRENGTH_DEPENDENT_MAXIMUM_ITERATIONS = 2000;

////////////////////////////////////////////////////////////
/// @brief Initial random-walk Metropolis step of each strength-dependent parameter.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_INITIAL_STEP = 0.1;

////////////////////////////////////////////////////////////
/// @brief Metropolis steps per step-size update during the strength-dependent burn-in.
////////////////////////////////////////////////////////////
static constexpr std::size_t STRENGTH_DEPENDENT_TUNING_WINDOW = 100;

////////////////////////////////////////////////////////////
/// @brief Acceptance rate the strength-dependent burn-in steers the Metropolis step toward.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_TARGET_ACCEPTANCE = 0.3;

////////////////////////////////////////////////////////////
/// @brief Numerator of the random-walk Metropolis proposal scale 2.4/sqrt(d) for d parameters.
////////////////////////////////////////////////////////////
static constexpr double METROPOLIS_OPTIMAL_SCALE = 2.4;

////////////////////////////////////////////////////////////
/// @brief Smallest tuned strength-dependent Metropolis step.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_MINIMUM_STEP = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Largest tuned strength-dependent Metropolis step.
////////////////////////////////////////////////////////////
static constexpr double STRENGTH_DEPENDENT_MAXIMUM_STEP = 2.0;

double EvaluateProtectedFidelity(double k, double logScale, double beta, const ProtectedFidelityFitContext& context) {
  if (!std::isfinite(k) || k < 0.0 || !std::isfinite(logScale) || !std::isfinite(beta) || beta <= 0.0 ||
      !std::isfinite(context.idealFidelity) || context.idealFidelity < 0.0 || context.idealFidelity > 1.0 ||
      !std::isfinite(context.asymptote) || context.asymptote < 0.0 || context.asymptote > context.idealFidelity ||
      !std::isfinite(context.meanFaultProbability) || context.meanFaultProbability < 0.0 ||
      context.meanFaultProbability > 1.0 || !std::isfinite(context.scalingExponent) || context.scalingExponent < 0.0 ||
      (context.meanFaultProbability > 0.0 && context.scalingExponent == 0.0)) {
    throw std::invalid_argument("EvaluateProtectedFidelity: invalid metadata or parameters");
  }
  if (k <= context.protectedFaultCount || context.meanFaultProbability == 0.0) {
    return context.idealFidelity;
  }
  const double deficit = std::max(0.0, (context.protectedFaultCount + 1.0) / context.scalingExponent - k);
  // One density crossover is shared across channels and the average (AVG) and worst-case (WRST) metrics.
  const double logSuppression =
      deficit * std::log(std::min(1.0, context.meanFaultProbability / PROTECTED_DENSITY_CROSSOVER));
  const double excess = k - static_cast<double>(context.protectedFaultCount);
  const double logHazard =
      -beta * logScale + std::lgamma(excess + beta) - std::lgamma(excess) - std::lgamma(beta + 1.0) + logSuppression;
  if (logHazard > std::log(EXP_UNDERFLOW_ARGUMENT)) {
    return context.asymptote;
  }
  return context.asymptote + (context.idealFidelity - context.asymptote) * std::exp(-std::exp(logHazard));
}

void ProtectedFidelityCallback(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& residuals,
    void* context) {
  const auto& fit = *static_cast<const ProtectedFidelityFitContext*>(context);
  std::size_t i = 0;
  for (const auto& [k, mean, error] : fit.observations) {
    const double z = (EvaluateProtectedFidelity(k, parameters[0], parameters[1], fit) - mean) / error;
    // log1p retains small residuals; the large branch avoids overflowing z*z.
    const double loss =
        ((std::abs(z) < PROTECTED_LARGE_RESIDUAL) ? 5.0 * std::log1p(z * z / 4.0)
                                                  : 10.0 * (std::log(std::abs(z)) - std::log(2.0)));
    residuals[i++] = std::copysign(std::sqrt(loss), z);
  }
  residuals[i++] = (parameters[0] - fit.logScaleCenter) / PROTECTED_LOG_SCALE_PENALTY_WIDTH;
  residuals[i] = (parameters[1] - PROTECTED_BETA_PENALTY_CENTER) / PROTECTED_BETA_PENALTY_WIDTH;
}

std::vector<Eigen::Vector2d> GetProtectedFidelityParameterSamples(
    const ProtectedFidelityFitContext& context,
    const Eigen::Vector2d& mode,
    std::size_t resolution) {
  if (resolution < PROTECTED_MINIMUM_QUADRATURE_RESOLUTION || resolution > PROTECTED_MAXIMUM_QUADRATURE_RESOLUTION) {
    throw std::invalid_argument("Protected fidelity quadrature: resolution outside [8,1024]");
  }
  alglib::real_1d_array parameters;
  alglib::real_1d_array residuals;
  parameters.setlength(2);
  residuals.setlength(context.observations.size() + 2);
  const auto Objective = [&](double a, double b) {
    parameters[0] = a;
    parameters[1] = b;
    ProtectedFidelityCallback(parameters, residuals, const_cast<ProtectedFidelityFitContext*>(&context));
    double value = 0.0;
    for (alglib::ae_int_t i = 0; i < residuals.length(); ++i) {
      value += residuals[i] * residuals[i];
    }
    return value;
  };
  const double baseline = Objective(mode[0], mode[1]);
  constexpr double step = 1e-5;
  Eigen::Matrix2d curvature;
  for (int axis = 0; axis < 2; ++axis) {
    auto left = mode;
    auto right = mode;
    left[axis] -= step;
    right[axis] += step;
    curvature(axis, axis) =
        (Objective(left[0], left[1]) + Objective(right[0], right[1]) - 2 * baseline) / (2 * step * step);
  }
  curvature(0, 1) = curvature(1, 0) =
      (Objective(mode[0] + step, mode[1] + step) - Objective(mode[0] + step, mode[1] - step) -
       Objective(mode[0] - step, mode[1] + step) + Objective(mode[0] - step, mode[1] - step)) /
      (8 * step * step);
  // Curvature only places integration cells; it is not the uncertainty distribution.
  const double determinant = curvature(0, 0) * curvature(1, 1) - curvature(0, 1) * curvature(1, 0);
  std::array<double, 2> widths = {PROTECTED_LOG_SCALE_PENALTY_WIDTH, PROTECTED_BETA_PENALTY_WIDTH};
  if (curvature(0, 0) > 0 && curvature(1, 1) > 0 && determinant > 0) {
    widths = {std::sqrt(curvature(1, 1) / determinant), std::sqrt(curvature(0, 0) / determinant)};
  }
  const std::array<double, 2> lower = PROTECTED_PARAMETER_LOWER, upper = PROTECTED_PARAMETER_UPPER;
  std::array<std::vector<double>, 2> edges;
  for (int axis = 0; axis < 2; ++axis) {
    const double width = std::clamp(widths[axis], PROTECTED_MINIMUM_CELL_WIDTH, upper[axis] - lower[axis]);
    const double left = std::asinh((lower[axis] - mode[axis]) / width);
    const double right = std::asinh((upper[axis] - mode[axis]) / width);
    for (std::size_t i = 0; i <= resolution; ++i) {
      const double fraction = static_cast<double>(i) / resolution;
      edges[axis].push_back(lower[axis] + fraction * (upper[axis] - lower[axis]));
      edges[axis].push_back(
          std::clamp(mode[axis] + width * std::sinh(left + fraction * (right - left)), lower[axis], upper[axis]));
    }
    std::sort(edges[axis].begin(), edges[axis].end());
    edges[axis].erase(std::unique(edges[axis].begin(), edges[axis].end()), edges[axis].end());
  }
  std::vector<Eigen::Vector2d> nodes;
  std::vector<Eigen::Vector2d> cellWidths;
  std::vector<double> logMasses;
  std::vector<std::size_t> rowEnds;
  for (std::size_t i = 1; i < edges[0].size(); ++i) {
    for (std::size_t j = 1; j < edges[1].size(); ++j) {
      const double x = std::midpoint(edges[0][i - 1], edges[0][i]);
      const double y = std::midpoint(edges[1][j - 1], edges[1][j]);
      const double area = (edges[0][i] - edges[0][i - 1]) * (edges[1][j] - edges[1][j - 1]);
      if (!(area > 0.0)) {
        continue;
      }
      nodes.emplace_back(x, y);
      cellWidths.emplace_back(edges[0][i] - edges[0][i - 1], edges[1][j] - edges[1][j - 1]);
      logMasses.push_back(-0.5 * (Objective(x, y) - baseline) + std::log(area));
    }
    if (!nodes.empty() && (rowEnds.empty() || rowEnds.back() != nodes.size())) {
      rowEnds.push_back(nodes.size());
    }
  }
  const double maximum = *std::max_element(logMasses.begin(), logMasses.end());
  double total = 0.0;
  for (double& mass : logMasses) {
    total += std::exp(mass - maximum);
    mass = total;
  }
  if (!std::isfinite(total) || !(total > 0.0)) {
    throw std::runtime_error("Protected fidelity quadrature: invalid integrated mass");
  }
  std::vector<Eigen::Vector2d> samples;
  samples.reserve(ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT);
  std::size_t row = 0;
  for (std::size_t i = 0; i < ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT; ++i) {
    const double xTarget = total * (i + 0.5) / ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT;
    while (row + 1 < rowEnds.size() && logMasses[rowEnds[row] - 1] <= xTarget) {
      ++row;
    }
    const std::size_t begin = ((row == 0) ? 0 : rowEnds[row - 1]);
    const double before = ((begin == 0) ? 0.0 : logMasses[begin - 1]);
    // Invert the marginal and conditional cumulative distribution functions (CDFs) separately so the draws do not
    // alias the y grid.
    double fraction = 0.0;
    double place = 0.5;
    for (std::size_t bits = i + 1; bits != 0; bits >>= 1, place *= 0.5) {
      fraction += (bits & 1) * place;
    }
    const double rowMassEnd = logMasses[rowEnds[row] - 1];
    const double yTarget = std::min(before + fraction * (rowMassEnd - before), std::nextafter(rowMassEnd, before));
    const auto position = std::upper_bound(logMasses.begin() + begin, logMasses.begin() + rowEnds[row], yTarget);
    const std::size_t node = std::distance(logMasses.begin(), position);
    const double cellBefore = ((node == 0) ? 0.0 : logMasses[node - 1]);
    const double xFraction = (xTarget - before) / (logMasses[rowEnds[row] - 1] - before);
    const double yFraction = (yTarget - cellBefore) / (logMasses[node] - cellBefore);
    // The quadrature approximates density as constant within a cell, avoiding a point
    // mass at its center. Inverting within that cell avoids stair-stepped tail quantiles.
    samples.push_back(nodes[node] + cellWidths[node].cwiseProduct(Eigen::Vector2d(xFraction - 0.5, yFraction - 0.5)));
  }
  return samples;
}

FidelityPredictor GetProtectedFidelityPredictor(const FidelityFitRequest& request, std::size_t protectedFaultCount) {
  if (!request.meanFaultProbability) {
    throw std::invalid_argument("Protected fidelity fit requires unconditional fault density: " + request.description);
  }
  if (!std::isfinite(request.confidenceLevel) || request.confidenceLevel <= 0.0 || request.confidenceLevel > 100.0 ||
      !std::isfinite(request.convergenceThreshold) || request.convergenceThreshold < 0.0 ||
      (request.assumeEndpoint && !request.explicitEndpointFaultCount.second)) {
    throw std::invalid_argument("Protected fidelity fit: invalid confidence or endpoint metadata");
  }
  ProtectedFidelityFitContext context;
  context.protectedFaultCount = protectedFaultCount;
  context.meanFaultProbability = *request.meanFaultProbability;
  context.scalingExponent = request.faultScalingExponent;
  context.idealFidelity = request.idealFidelity;
  context.asymptote = std::min(0.5, context.idealFidelity);
  (void)EvaluateProtectedFidelity(0, 0, 1, context);
  if (context.meanFaultProbability == 0.0 || context.idealFidelity == 0.0) {
    FidelityPredictor result;
    result.mean = [ideal = context.idealFidelity](std::size_t) { return ideal; };
    return result;
  }
  const auto endpoint =
      (request.explicitEndpointFaultCount.second
           ? request.faultData.find(request.explicitEndpointFaultCount.first)
           : (request.faultData.empty() ? request.faultData.end() : std::prev(request.faultData.end())));
  if (!request.assumeEndpoint && endpoint != request.faultData.end() && std::get<0>(endpoint->second) == 0.0 &&
      IsResolvedFidelityEndpoint(
          0.0, std::get<1>(endpoint->second), request.confidenceLevel, request.convergenceThreshold)) {
    context.asymptote = 0.0;
  }
  const double scaledOrder = (protectedFaultCount + 1.0) / context.scalingExponent;
  if (!std::isfinite(scaledOrder)) {
    throw std::invalid_argument("Protected fidelity fit: scaling exponent is numerically unresolved");
  }
  // The order tolerance, as in GetMinimumFitShift, keeps an order just above an integer at that integer.
  const double scaledPrefix = std::max<double>(protectedFaultCount, std::ceil(scaledOrder - FAULT_ORDER_TOLERANCE) - 1);
  context.logScaleCenter = std::log(2.0 * (scaledPrefix + 1.0));
  for (const auto& [k, stats] : request.faultData) {
    const auto [mean, variance] = stats;
    if (k == 0 || !std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0) {
      continue;
    }
    context.observations.emplace_back(k, mean, std::sqrt(std::max(variance, FIT_VARIANCE_FLOOR)));
  }
  if (context.observations.empty()) {
    throw std::runtime_error("Protected fidelity fit: no finite observations for " + request.description);
  }
  alglib::real_1d_array lower, upper, parameters, residuals;
  lower.setcontent(2, PROTECTED_PARAMETER_LOWER.data());
  upper.setcontent(2, PROTECTED_PARAMETER_UPPER.data());
  parameters.setlength(2);
  residuals.setlength(context.observations.size() + 2);
  Eigen::Vector2d mode;
  double best = std::numeric_limits<double>::infinity();
  for (double beta : PROTECTED_BETA_STARTS) {
    parameters[0] = std::clamp(context.logScaleCenter, PROTECTED_PARAMETER_LOWER[0], PROTECTED_PARAMETER_UPPER[0]);
    parameters[1] = beta;
    alglib::minlmstate state;
    alglib::minlmreport report;
    alglib::minlmcreatev(residuals.length(), parameters, PROTECTED_DIFFERENCE_STEP, state);
    alglib::minlmsetbc(state, lower, upper);
    alglib::minlmsetcond(state, PROTECTED_STEP_TOLERANCE, PROTECTED_MAXIMUM_ITERATIONS);
    alglib::minlmoptimize(state, ProtectedFidelityCallback, nullptr, &context);
    alglib::minlmresults(state, parameters, report);
    if (report.terminationtype <= 0 || report.terminationtype == ALGLIB_ITERATION_LIMIT_TERMINATION) {
      continue;
    }
    ProtectedFidelityCallback(parameters, residuals, &context);
    double value = 0.0;
    for (alglib::ae_int_t i = 0; i < residuals.length(); ++i) {
      value += residuals[i] * residuals[i];
    }
    if (value < best) {
      best = value;
      mode = {parameters[0], parameters[1]};
    }
  }
  if (!std::isfinite(best)) {
    throw std::runtime_error("Protected fidelity optimization failed: " + request.description);
  }
  FidelityPredictor result;
  result.mean = [context, mode](std::size_t k) { return EvaluateProtectedFidelity(k, mode[0], mode[1], context); };
  result.parameterCIs = {{mode[0], 0.0}, {mode[1], 0.0}};
  if (request.faultCounts.empty()) {
    return result;
  }
  auto samples = GetProtectedFidelityParameterSamples(context, mode, PROTECTED_INITIAL_QUADRATURE_RESOLUTION);
  const double tail = std::clamp((100.0 - request.confidenceLevel) / 200.0, 0.0, 0.5);
  const auto Summary = [&](const auto& draws, std::size_t k) {
    std::vector<double> values;
    for (const auto& draw : draws) {
      values.push_back(EvaluateProtectedFidelity(k, draw[0], draw[1], context));
    }
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    std::sort(values.begin(), values.end());
    return Eigen::Vector3d(
        mean, values[std::floor(tail * (values.size() - 1))], values[std::ceil((1 - tail) * (values.size() - 1))]);
  };
  bool converged = false;
  for (std::size_t resolution : PROTECTED_REFINED_QUADRATURE_RESOLUTIONS) {
    auto refined = GetProtectedFidelityParameterSamples(context, mode, resolution);
    double difference = 0.0;
    for (std::size_t k : request.faultCounts) {
      difference = std::max(difference, (Summary(samples, k) - Summary(refined, k)).cwiseAbs().maxCoeff());
    }
    samples = std::move(refined);
    if (difference < PROTECTED_QUADRATURE_REFINEMENT_TOLERANCE) {
      converged = true;
      break;
    }
  }
  if (!converged) {
    throw std::runtime_error("Protected fidelity quadrature did not refine: " + request.description);
  }
  for (std::size_t axis = 0; axis < 2; ++axis) {
    std::vector<double> values;
    for (const auto& draw : samples) {
      values.push_back(draw[axis]);
    }
    std::sort(values.begin(), values.end());
    std::get<1>(result.parameterCIs[axis]) = std::max(
        std::abs(mode[axis] - values[std::floor(tail * (values.size() - 1))]),
        std::abs(mode[axis] - values[std::ceil((1 - tail) * (values.size() - 1))]));
  }
  result.sampleCount = samples.size();
  result.sample = [context, samples = std::move(samples)](std::size_t k, std::size_t draw) {
    const auto& parameters = samples.at(draw);
    return EvaluateProtectedFidelity(k, parameters[0], parameters[1], context);
  };
  return result;
}

std::size_t GetBoundedProtectedRange(std::size_t correctableFaultCount, double scalingExponent) {
  if (!std::isfinite(scalingExponent) || !(scalingExponent > 0.0)) {
    return correctableFaultCount;
  }
  const double range =
      std::ceil((static_cast<double>(correctableFaultCount) + 1.0) / scalingExponent - BOUNDED_RANGE_ORDER_TOLERANCE) -
      1.0;
  return std::max(correctableFaultCount, static_cast<std::size_t>(std::max(range, 0.0)));
}

bool GetStretchedHazard(
    double x,
    const Eigen::Vector2d& natural,
    double& hazard,
    Eigen::Vector2d& gradient,
    Eigen::Matrix2d& hessian) {
  const double beta = std::exp(natural[1]);
  const double logHazard = beta * (std::log(x) - natural[0]);
  if (logHazard > std::log(EXP_UNDERFLOW_ARGUMENT)) {
    return false;
  }
  hazard = std::exp(logHazard);
  gradient = Eigen::Vector2d(-beta * hazard, logHazard * hazard);
  hessian(0, 0) = beta * beta * hazard;
  hessian(0, 1) = -beta * hazard * (1.0 + logHazard);
  hessian(1, 0) = hessian(0, 1);
  hessian(1, 1) = logHazard * hazard * (1.0 + logHazard);
  return true;
}

BoundedCoordinates GetBoundedCoordinates(double capWidth, const Eigen::Vector2d& coordinates) {
  BoundedCoordinates result{
      coordinates, Eigen::Matrix2d::Identity(), {Eigen::Matrix2d::Zero(), Eigen::Matrix2d::Zero()}};
  if (!(capWidth > 0.0)) {
    return result;
  }
  const double rate = coordinates[0];
  const double shape = coordinates[1];
  const double logSigmoid = -std::log1p(std::exp(-shape));
  const double sigmoid = std::exp(logSigmoid);
  const double logBeta = ((shape > 0.0) ? shape + std::log1p(std::exp(-shape)) : std::log1p(std::exp(shape)));
  const double logPeakSlope = logBeta + sigmoid * logSigmoid - sigmoid;
  const double firstDerivative = sigmoid + sigmoid * (1.0 - sigmoid) * logSigmoid;
  const double secondDerivative = sigmoid * (1.0 - sigmoid) * (2.0 - sigmoid + (1.0 - 2.0 * sigmoid) * logSigmoid);
  result.natural = Eigen::Vector2d(std::log(capWidth) + rate + logPeakSlope, logBeta);
  result.jacobian << 1.0, firstDerivative, 0.0, sigmoid;
  result.curvature[0](1, 1) = secondDerivative;
  result.curvature[1](1, 1) = sigmoid * (1.0 - sigmoid);
  return result;
}

double BoundedCurve::operator()(std::size_t k) const {
  if (k <= held || ideal == tail) {
    return ideal;
  }
  double hazard;
  Eigen::Vector2d gradient;
  Eigen::Matrix2d hessian;
  const double decayCount = static_cast<double>(k - origin);
  const double value =
      (GetStretchedHazard(decayCount, natural, hazard, gradient, hessian) ? tail + (ideal - tail) * std::exp(-hazard)
                                                                          : tail);
  return std::clamp(value, 0.0, 1.0);
}

double EvaluateBoundedObjective(
    const BoundedFitProblem& problem,
    const Eigen::Vector2d& parameters,
    Eigen::Vector2d& gradient,
    Eigen::Matrix2d& hessian) {
  gradient.setZero();
  hessian.setZero();
  const double amplitude = problem.ideal - problem.tail;
  const BoundedCoordinates coordinates = GetBoundedCoordinates(problem.capWidth, parameters);
  const bool capped = (problem.capWidth > 0.0);
  double objective = 0.0;
  double hazard;
  Eigen::Vector2d hazardGradient;
  Eigen::Matrix2d hazardHessian;
  for (const auto& [decayCount, mean, coefficient] : problem.rows) {
    if (!GetStretchedHazard(decayCount, coordinates.natural, hazard, hazardGradient, hazardHessian)) {
      objective += coefficient * (problem.tail - mean) * (problem.tail - mean);
      continue;
    }
    if (capped) {
      hazardHessian = (coordinates.jacobian.transpose() * hazardHessian * coordinates.jacobian +
                       hazardGradient[0] * coordinates.curvature[0] + hazardGradient[1] * coordinates.curvature[1])
                          .eval();
      hazardGradient = (coordinates.jacobian.transpose() * hazardGradient).eval();
    }
    const double survival = std::exp(-hazard);
    const double residual = problem.tail + amplitude * survival - mean;
    const Eigen::Vector2d fidelityGradient = -amplitude * survival * hazardGradient;
    const Eigen::Matrix2d fidelityHessian =
        amplitude * survival * (hazardGradient * hazardGradient.transpose() - hazardHessian);
    objective += coefficient * residual * residual;
    gradient.noalias() += 2.0 * coefficient * residual * fidelityGradient;
    hessian.noalias() +=
        2.0 * coefficient * (fidelityGradient * fidelityGradient.transpose() + residual * fidelityHessian);
  }
  const double scale = std::log(10.0) * std::log(10.0);
  Eigen::Vector2d offset = coordinates.natural - Eigen::Vector2d(std::log(BOUNDED_RIDGE_CENTER_SCALE), 0.0);
  if (problem.rateFixed) {
    offset[0] = 0.0;
  }
  objective += BOUNDED_RIDGE * offset.squaredNorm() / scale;
  const Eigen::Vector2d ridgeGradient = 2.0 * BOUNDED_RIDGE * offset / scale;
  gradient.noalias() += coordinates.jacobian.transpose() * ridgeGradient;
  hessian.noalias() += (2.0 * BOUNDED_RIDGE / scale) * coordinates.jacobian.transpose() * coordinates.jacobian +
      ridgeGradient[0] * coordinates.curvature[0] + ridgeGradient[1] * coordinates.curvature[1];
  return objective;
}

Eigen::Matrix2d EvaluateBoundedInformation(const BoundedFitProblem& problem, const Eigen::Vector2d& parameters) {
  Eigen::Matrix2d information = Eigen::Matrix2d::Zero();
  const double amplitude = problem.ideal - problem.tail;
  const BoundedCoordinates coordinates = GetBoundedCoordinates(problem.capWidth, parameters);
  double hazard;
  Eigen::Vector2d hazardGradient;
  Eigen::Matrix2d hazardHessian;
  for (const auto& [decayCount, mean, coefficient] : problem.rows) {
    if (!GetStretchedHazard(decayCount, coordinates.natural, hazard, hazardGradient, hazardHessian)) {
      continue;
    }
    if (problem.capWidth > 0.0) {
      hazardGradient = (coordinates.jacobian.transpose() * hazardGradient).eval();
    }
    const Eigen::Vector2d fidelityGradient = -amplitude * std::exp(-hazard) * hazardGradient;
    information.noalias() += coefficient * fidelityGradient * fidelityGradient.transpose();
  }
  return information;
}

double GetBoundedProjectedGradient(
    const Eigen::Vector2d& parameters,
    const Eigen::Vector2d& gradient,
    const Eigen::Vector2d& lower,
    const Eigen::Vector2d& upper) {
  double norm = 0.0;
  for (int coordinate = 0; coordinate < 2; ++coordinate) {
    const bool held =
        (lower[coordinate] >= upper[coordinate] ||
         (parameters[coordinate] <= lower[coordinate] && gradient[coordinate] > 0.0) ||
         (parameters[coordinate] >= upper[coordinate] && gradient[coordinate] < 0.0));
    if (!held) {
      norm = std::max(norm, std::abs(gradient[coordinate]));
    }
  }
  return norm;
}

std::tuple<Eigen::Vector2d, double, bool> MinimizeBoundedObjective(
    const BoundedFitProblem& problem,
    const Eigen::Vector2d& start) {
  constexpr std::size_t maximumIterations = 2000;
  constexpr std::size_t maximumPolishIterations = 50;
  constexpr double maximumDamping = 1e16;
  constexpr double polishObjectiveTolerance = 1e-8;
  constexpr double gradientTolerance = 1e-6;
  constexpr double decreaseTolerance = 1e-12;
  const Eigen::Vector2d& lower = problem.lower;
  const Eigen::Vector2d& upper = problem.upper;
  Eigen::Vector2d parameters = start.cwiseMax(lower).cwiseMin(upper);
  Eigen::Vector2d gradient;
  Eigen::Vector2d candidateGradient;
  Eigen::Matrix2d hessian;
  Eigen::Matrix2d candidateHessian;
  double objective = EvaluateBoundedObjective(problem, parameters, gradient, hessian);
  double lastDecrease = std::numeric_limits<double>::infinity();
  const auto Converged = [&]() {
    return (
        GetBoundedProjectedGradient(parameters, gradient, lower, upper) <=
            gradientTolerance * std::max(1.0, objective) &&
        lastDecrease <= decreaseTolerance * std::max(1.0, objective));
  };
  const auto Held = [&](int coordinate) {
    return (
        lower[coordinate] >= upper[coordinate] ||
        (parameters[coordinate] <= lower[coordinate] && gradient[coordinate] > 0.0) ||
        (parameters[coordinate] >= upper[coordinate] && gradient[coordinate] < 0.0));
  };
  const auto Step = [&](double damping) -> std::optional<Eigen::Vector2d> {
    const double hessianScale = std::max(std::abs(hessian(0, 0)), std::abs(hessian(1, 1)));
    Eigen::Matrix2d system = hessian;
    Eigen::Vector2d rightHandSide = -gradient;
    for (int coordinate = 0; coordinate < 2; ++coordinate) {
      if (Held(coordinate)) {
        system.row(coordinate).setZero();
        system.col(coordinate).setZero();
        system(coordinate, coordinate) = 1.0;
        rightHandSide[coordinate] = 0.0;
      } else {
        system(coordinate, coordinate) += damping *
            std::max(
                                              {std::abs(hessian(coordinate, coordinate)),
                                               BOUNDED_RELATIVE_DAMPING_FLOOR * hessianScale,
                                               std::numeric_limits<double>::min()});
      }
    }
    const Eigen::LLT<Eigen::Matrix2d> decomposition(system);
    if (decomposition.info() != Eigen::Success) {
      return std::nullopt;
    }
    return Eigen::Vector2d((parameters + decomposition.solve(rightHandSide)).cwiseMax(lower).cwiseMin(upper));
  };
  double damping = BOUNDED_INITIAL_DAMPING;
  for (std::size_t iteration = 0; iteration < maximumIterations && !Converged(); ++iteration) {
    bool accepted = false;
    while (!accepted && damping <= maximumDamping) {
      const auto candidate = Step(damping);
      if (!candidate) {
        damping *= BOUNDED_DAMPING_GROWTH;
        continue;
      }
      if (*candidate == parameters) {
        break;
      }
      const double candidateObjective =
          EvaluateBoundedObjective(problem, *candidate, candidateGradient, candidateHessian);
      if (candidateObjective < objective) {
        lastDecrease = objective - candidateObjective;
        parameters = *candidate;
        objective = candidateObjective;
        gradient = candidateGradient;
        hessian = candidateHessian;
        damping = std::max(BOUNDED_DAMPING_REDUCTION * damping, BOUNDED_MINIMUM_DAMPING);
        accepted = true;
      } else {
        damping *= BOUNDED_DAMPING_GROWTH;
      }
    }
    if (!accepted) {
      lastDecrease = 0.0;
      break;
    }
  }
  for (std::size_t iteration = 0; iteration < maximumPolishIterations && !Converged(); ++iteration) {
    const auto candidate = Step(0.0);
    if (!candidate || *candidate == parameters) {
      break;
    }
    const double projectedGradient = GetBoundedProjectedGradient(parameters, gradient, lower, upper);
    const double candidateObjective =
        EvaluateBoundedObjective(problem, *candidate, candidateGradient, candidateHessian);
    if (!(candidateObjective <= objective + polishObjectiveTolerance * std::max(1.0, objective)) ||
        !(GetBoundedProjectedGradient(*candidate, candidateGradient, lower, upper) < projectedGradient)) {
      break;
    }
    lastDecrease = std::max(0.0, objective - candidateObjective);
    parameters = *candidate;
    objective = candidateObjective;
    gradient = candidateGradient;
    hessian = candidateHessian;
  }
  return {parameters, objective, Converged()};
}

BoundedFit FitBoundedProblem(const BoundedFitProblem& problem) {
  BoundedFit best{
      problem,
      Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN()),
      std::numeric_limits<double>::infinity(),
      false};
  for (const double scale : BOUNDED_START_SCALES) {
    for (const double shape : BOUNDED_START_SHAPES) {
      Eigen::Vector2d start(std::log(scale), std::log(shape));
      if (problem.capWidth > 0.0) {
        const double beta = std::clamp(shape, 1.0 + std::exp(problem.lower[1]), 1.0 + std::exp(problem.upper[1]));
        const double ratio = (beta - 1.0) / beta;
        const double peakSlope = beta * std::pow(ratio, ratio) * std::exp(-ratio);
        start = Eigen::Vector2d(std::log(scale) - std::log(problem.capWidth * peakSlope), std::log(beta - 1.0));
      }
      const auto [candidate, candidateObjective, candidateConverged] =
          MinimizeBoundedObjective(problem, start.cwiseMax(problem.lower).cwiseMin(problem.upper));
      if (!std::isfinite(candidateObjective)) {
        continue;
      }
      if ((candidateConverged && !best.converged) ||
          (candidateConverged == best.converged && candidateObjective < best.objective)) {
        best.coordinates = candidate;
        best.objective = candidateObjective;
        best.converged = candidateConverged;
      }
    }
  }
  return best;
}

BoundedCellGrid EvaluateBoundedCellGrid(
    const BoundedFitProblem& problem,
    const Eigen::Vector2d& lower,
    const Eigen::Vector2d& upper,
    std::size_t cells,
    double likelihoodScale) {
  BoundedCellGrid grid{lower, Eigen::Vector2d::Zero(), {cells, cells}, {}, {}};
  for (int axis = 0; axis < 2; ++axis) {
    if (!(upper[axis] > lower[axis])) {
      grid.cells[axis] = 1;
    }
    grid.width[axis] = (upper[axis] - lower[axis]) / static_cast<double>(grid.cells[axis]);
  }
  const bool rateFree = (grid.width[0] > 0.0);
  const bool shapeFree = (grid.width[1] > 0.0);
  Eigen::Vector2d gradient;
  Eigen::Matrix2d hessian;
  for (std::size_t i = 0; i < grid.cells[0]; ++i) {
    for (std::size_t j = 0; j < grid.cells[1]; ++j) {
      const Eigen::Vector2d centre = grid.lower + Eigen::Vector2d((i + 0.5) * grid.width[0], (j + 0.5) * grid.width[1]);
      grid.logLikelihood.push_back(
          -0.5 * likelihoodScale * EvaluateBoundedObjective(problem, centre, gradient, hessian));
      const Eigen::Matrix2d information = EvaluateBoundedInformation(problem, centre);
      const double determinant =
          ((rateFree && shapeFree) ? information.determinant()
               : rateFree          ? information(0, 0)
               : shapeFree         ? information(1, 1)
                                   : 1.0);
      grid.logPrior.push_back(
          (determinant > 0.0) ? 0.5 * std::log(determinant) : -std::numeric_limits<double>::infinity());
    }
  }
  return grid;
}

std::vector<Eigen::Vector2d> SampleBoundedCoordinates(
    const BoundedFit& fit,
    double capWidth,
    double likelihoodScale,
    std::size_t drawCount,
    std::uint64_t seed) {
  BoundedFitProblem problem = fit.problem;
  const double capSpread = std::log(BOUNDED_CAP_SPREAD);
  if (capWidth > 0.0) {
    problem.lower[0] = -capSpread;
    if (problem.rateFixed) {
      problem.upper[0] = capSpread;
    }
  }
  const auto LogCapWeight = [&](double rate) {
    if (!(capWidth > 0.0) || problem.rateFixed) {
      return 0.0;
    }
    const double weight = std::clamp((rate + capSpread) / (2.0 * capSpread), 0.0, 1.0);
    return ((weight > 0.0) ? std::log(weight) : -std::numeric_limits<double>::infinity());
  };
  const auto CellCentre = [](const BoundedCellGrid& grid, std::size_t index) {
    return Eigen::Vector2d(
        grid.lower[0] + (static_cast<double>(index / grid.cells[1]) + 0.5) * grid.width[0],
        grid.lower[1] + (static_cast<double>(index % grid.cells[1]) + 0.5) * grid.width[1]);
  };
  const auto CellArea = [](const BoundedCellGrid& grid) {
    return ((grid.width[0] > 0.0) ? grid.width[0] : 1.0) * ((grid.width[1] > 0.0) ? grid.width[1] : 1.0);
  };

  const BoundedCellGrid coarse =
      EvaluateBoundedCellGrid(problem, problem.lower, problem.upper, BOUNDED_COARSE_CELLS, likelihoodScale);
  Eigen::Vector2d bestGradient;
  Eigen::Matrix2d bestHessian;
  const Eigen::Vector2d& best = fit.coordinates;
  const double bestLogLikelihood =
      -0.5 * likelihoodScale * EvaluateBoundedObjective(problem, best, bestGradient, bestHessian);
  const double maximum =
      std::max(bestLogLikelihood, *std::max_element(coarse.logLikelihood.begin(), coarse.logLikelihood.end()));

  Eigen::Vector2d regionLower = best;
  Eigen::Vector2d regionUpper = best;
  for (std::size_t index = 0; index < coarse.logLikelihood.size(); ++index) {
    if (coarse.logLikelihood[index] >= maximum - BOUNDED_REGION_LOG_LIKELIHOOD) {
      const Eigen::Vector2d cellLower = CellCentre(coarse, index) - 0.5 * coarse.width;
      regionLower = regionLower.cwiseMin(cellLower);
      regionUpper = regionUpper.cwiseMax(cellLower + coarse.width);
    }
  }
  Eigen::Vector2d deviation = coarse.width;
  const Eigen::Matrix2d information = 0.5 * likelihoodScale * bestHessian;
  if (information.allFinite() && information.determinant() > 0.0 && information(0, 0) > 0.0) {
    const Eigen::Matrix2d covariance = information.inverse();
    for (int axis = 0; axis < 2; ++axis) {
      if (covariance(axis, axis) > 0.0) {
        deviation[axis] = std::min(deviation[axis], std::sqrt(covariance(axis, axis)));
      }
    }
  }
  Eigen::Vector2d localLower;
  Eigen::Vector2d localUpper;
  for (int axis = 0; axis < 2; ++axis) {
    localLower[axis] = std::max(problem.lower[axis], best[axis] - BOUNDED_LOCAL_DEVIATIONS * deviation[axis]);
    localUpper[axis] = std::min(problem.upper[axis], best[axis] + BOUNDED_LOCAL_DEVIATIONS * deviation[axis]);
  }
  const BoundedCellGrid local =
      EvaluateBoundedCellGrid(problem, localLower, localUpper, BOUNDED_FINE_CELLS, likelihoodScale);
  const BoundedCellGrid region =
      EvaluateBoundedCellGrid(problem, regionLower, regionUpper, BOUNDED_FINE_CELLS, likelihoodScale);

  const auto InLocalBox = [&](const Eigen::Vector2d& centre) {
    return ((centre.array() >= localLower.array()).all() && (centre.array() <= localUpper.array()).all());
  };
  double maximumPosterior = -std::numeric_limits<double>::infinity();
  for (const BoundedCellGrid* grid : {&local, &region}) {
    for (std::size_t index = 0; index < grid->logLikelihood.size(); ++index) {
      const double logPosterior =
          grid->logLikelihood[index] + grid->logPrior[index] + LogCapWeight(CellCentre(*grid, index)[0]);
      maximumPosterior = std::max(maximumPosterior, logPosterior);
    }
  }
  const bool informative = std::isfinite(maximumPosterior);
  if (!informative) {
    maximumPosterior = maximum;
  }
  std::vector<std::pair<const BoundedCellGrid*, std::size_t>> cells;
  std::vector<double> cumulative;
  double total = 0.0;
  for (const BoundedCellGrid* grid : {&local, &region}) {
    const double area = CellArea(*grid);
    for (std::size_t index = 0; index < grid->logLikelihood.size(); ++index) {
      const Eigen::Vector2d centre = CellCentre(*grid, index);
      if (grid == &region && InLocalBox(centre)) {
        continue;
      }
      const double logPrior = (informative ? grid->logPrior[index] : 0.0) + LogCapWeight(centre[0]);
      total += area * std::exp(grid->logLikelihood[index] + logPrior - maximumPosterior);
      cells.emplace_back(grid, index);
      cumulative.push_back(total);
    }
  }

  std::mt19937_64 rng(seed);
  std::vector<Eigen::Vector2d> draws;
  draws.reserve(drawCount);
  for (std::size_t draw = 0; draw < drawCount; ++draw) {
    const std::size_t pick = std::min<std::size_t>(
        std::lower_bound(cumulative.begin(), cumulative.end(), DrawUnitInterval(rng) * total) - cumulative.begin(),
        cumulative.size() - 1);
    const auto& [grid, index] = cells[pick];
    const double rateJitter = DrawUnitInterval(rng) - 0.5;
    const double shapeJitter = DrawUnitInterval(rng) - 0.5;
    draws.push_back(CellCentre(*grid, index) + Eigen::Vector2d(rateJitter, shapeJitter).cwiseProduct(grid->width));
  }
  return draws;
}

std::uint64_t GetFitDrawSeed(const FidelityFitRequest& request) {
  std::uint64_t seed = FNV1A_64_OFFSET_BASIS;
  const auto MixCount = [&seed](std::uint64_t value) { seed = HashFnv1a64Word(value, seed); };
  const auto MixValue = [&seed](double value) { seed = HashFnv1a64Double(value, seed); };
  for (const auto& [k, stats] : request.faultData) {
    MixCount(k);
    MixValue(std::get<0>(stats));
    MixValue(std::get<1>(stats));
  }
  for (const auto& [k, weight] : request.faultCountFitWeights) {
    MixCount(k);
    MixValue(weight);
  }
  for (const auto& [k, stratum] : request.strata) {
    MixCount(k);
    MixValue(stratum.runs);
    MixCount(stratum.exactAtIdeal ? 1 : 0);
  }
  MixValue(request.idealFidelity);
  MixValue(request.tailFidelity);
  MixValue(request.faultScalingExponent);
  MixCount(request.correctableFaultCount.value_or(std::numeric_limits<std::uint64_t>::max()));
  MixCount(request.faultLocationCount.value_or(0));
  MixCount(request.bootstrapDraws);
  return seed;
}

double GetStratumStandardError(const FidelityFitRequest& request, std::size_t k, double variance) {
  const auto stratum = request.strata.find(k);
  const double runs = ((stratum == request.strata.end()) ? 0.0 : stratum->second.runs);
  return std::sqrt(std::max(variance, (runs > 0.0) ? 1.0 / (runs * runs) : FIT_VARIANCE_FLOOR));
}

std::map<std::size_t, double> GetRepresentedMass(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    std::size_t held,
    const std::map<std::size_t, double>& mass) {
  std::vector<std::size_t> strata;
  std::map<std::size_t, double> represented;
  for (const auto& [k, stats] : faultData) {
    const auto [mean, variance] = stats;
    if (k > held && std::isfinite(mean) && std::isfinite(variance) && variance >= 0.0) {
      strata.push_back(k);
      represented[k] = 0.0;
    }
  }
  if (strata.empty()) {
    return represented;
  }
  for (const auto& [k, probability] : mass) {
    if (k <= held) {
      continue;
    }
    const auto next = std::lower_bound(strata.begin(), strata.end(), k);
    std::size_t nearest = strata.back();
    if (next != strata.end()) {
      nearest = ((*next == k || next == strata.begin() || *next - k < k - *(next - 1)) ? *next : *(next - 1));
    }
    represented[nearest] += probability;
  }
  return represented;
}

bool IsBoundedCurveContradicted(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::function<double(std::size_t)>& curve,
    std::size_t held,
    const FidelityFitRequest& request,
    const std::map<std::size_t, double>& represented) {
  std::vector<double> differences;
  std::vector<double> standardErrors;
  std::vector<double> masses;
  for (const auto& [k, stats] : faultData) {
    const auto [mean, variance] = stats;
    if (k > held && std::isfinite(mean) && std::isfinite(variance) && variance >= 0.0) {
      differences.push_back(mean - curve(k));
      standardErrors.push_back(GetStratumStandardError(request, k, variance));
      masses.push_back(represented.contains(k) ? represented.at(k) : 0.0);
    }
  }
  if (differences.empty()) {
    return false;
  }
  const double z = NormalDistributionQuantile(100.0 - (100.0 - request.confidenceLevel) / differences.size());
  const auto Disagrees = [&](std::size_t test) { return (std::abs(differences[test]) > z * standardErrors[test]); };
  const bool weighted = std::any_of(masses.begin(), masses.end(), [](double mass) { return (mass > 0.0); });
  double shift = 0.0;
  double variance = 0.0;
  for (std::size_t test = 0; test < differences.size(); ++test) {
    if (!weighted && Disagrees(test)) {
      return true;
    }
    variance += masses[test] * masses[test] * standardErrors[test] * standardErrors[test];
    if (Disagrees(test)) {
      shift += masses[test] * std::abs(differences[test]);
    }
  }
  return (weighted && shift > NormalDistributionQuantile(request.confidenceLevel) * std::sqrt(variance));
}

std::vector<double> FitNonIncreasing(const std::vector<double>& values, const std::vector<double>& weights) {
  std::vector<double> blockMeans;
  std::vector<double> blockWeights;
  std::vector<std::size_t> blockSizes;
  for (std::size_t i = 0; i < values.size(); ++i) {
    blockMeans.push_back(values[i]);
    blockWeights.push_back(weights[i]);
    blockSizes.push_back(1);
    while (blockMeans.size() > 1 && blockMeans[blockMeans.size() - 2] < blockMeans.back()) {
      const std::size_t last = blockMeans.size() - 1;
      const double weight = blockWeights[last - 1] + blockWeights[last];
      blockMeans[last - 1] =
          (blockMeans[last - 1] * blockWeights[last - 1] + blockMeans[last] * blockWeights[last]) / weight;
      blockWeights[last - 1] = weight;
      blockSizes[last - 1] += blockSizes[last];
      blockMeans.pop_back();
      blockWeights.pop_back();
      blockSizes.pop_back();
    }
  }
  std::vector<double> fit;
  for (std::size_t block = 0; block < blockMeans.size(); ++block) {
    fit.insert(fit.end(), blockSizes[block], blockMeans[block]);
  }
  return fit;
}

std::function<double(std::size_t)> GetMonotoneInterpolant(std::vector<double> x, std::vector<double> y) {
  const std::size_t knotCount = x.size();
  std::vector<double> slope(knotCount, 0.0);
  if (knotCount >= 2) {
    std::vector<double> secant(knotCount - 1);
    for (std::size_t i = 0; i + 1 < knotCount; ++i) {
      secant[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
    }
    slope[0] = secant[0];
    slope[knotCount - 1] = secant[knotCount - 2];
    for (std::size_t i = 1; i + 1 < knotCount; ++i) {
      slope[i] = ((secant[i - 1] * secant[i] <= 0.0) ? 0.0 : 0.5 * (secant[i - 1] + secant[i]));
    }
    for (std::size_t i = 0; i + 1 < knotCount; ++i) {
      if (secant[i] == 0.0) {
        slope[i] = 0.0;
        slope[i + 1] = 0.0;
        continue;
      }
      const double left = slope[i] / secant[i];
      const double right = slope[i + 1] / secant[i];
      if (left * left + right * right > 9.0) {
        const double scale = 3.0 / std::hypot(left, right);
        slope[i] = scale * left * secant[i];
        slope[i + 1] = scale * right * secant[i];
      }
    }
  }
  return [x = std::move(x), y = std::move(y), slope = std::move(slope)](std::size_t k) {
    const double point = static_cast<double>(k);
    if (point >= x.back()) {
      return y.back();
    }
    if (point <= x.front()) {
      return y.front();
    }
    const std::size_t i = std::upper_bound(x.begin(), x.end(), point) - x.begin() - 1;
    const double width = x[i + 1] - x[i];
    const double t = (point - x[i]) / width;
    const double t2 = t * t;
    const double t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * y[i] + (t3 - 2.0 * t2 + t) * width * slope[i] +
        (-2.0 * t3 + 3.0 * t2) * y[i + 1] + (t3 - t2) * width * slope[i + 1];
  };
}

FidelityPredictor GetMonotoneStrataPredictor(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    double ideal,
    std::size_t held,
    const FidelityFitRequest& request,
    const std::map<std::size_t, double>& represented) {
  const bool weighted =
      std::any_of(represented.begin(), represented.end(), [](const auto& entry) { return (entry.second > 0.0); });
  std::vector<double> counts;
  std::vector<double> values;
  std::vector<double> deviations;
  std::vector<double> weights;
  for (const auto& [k, stats] : faultData) {
    const auto [mean, variance] = stats;
    if (k <= held || !std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0) {
      continue;
    }
    const double standardError = GetStratumStandardError(request, k, variance);
    const double mass = ((weighted && represented.contains(k)) ? represented.at(k) : 1.0);
    counts.push_back(static_cast<double>(k));
    values.push_back(std::clamp(mean, 0.0, ideal));
    deviations.push_back(std::sqrt(variance));
    weights.push_back(std::max(mass, std::numeric_limits<double>::min()) / (standardError * standardError));
  }
  FidelityPredictor result;
  result.measuredStrataFallback = true;
  std::vector<double> knotsX{static_cast<double>(held)};
  std::vector<double> knotsY{ideal};
  const auto fitted = FitNonIncreasing(values, weights);
  knotsX.insert(knotsX.end(), counts.begin(), counts.end());
  knotsY.insert(knotsY.end(), fitted.begin(), fitted.end());
  const auto interpolant = GetMonotoneInterpolant(knotsX, knotsY);
  result.mean = [interpolant, held, ideal](std::size_t k) { return ((k <= held) ? ideal : interpolant(k)); };
  if (request.faultCounts.empty() || request.bootstrapDraws == 0 || counts.empty()) {
    return result;
  }
  std::mt19937_64 rng(GetFitDrawSeed(request));
  auto draws = std::make_shared<std::vector<MonotoneStrataDraw>>();
  for (std::size_t draw = 0; draw < request.bootstrapDraws; ++draw) {
    std::vector<double> resampled(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      resampled[i] = std::clamp(values[i] + deviations[i] * DrawStandardNormal(rng), 0.0, ideal);
    }
    MonotoneStrataDraw sample{FitNonIncreasing(resampled, weights), std::vector<double>(counts.size() + 1)};
    for (auto& position : sample.between) {
      position = DrawUnitInterval(rng);
    }
    draws->push_back(std::move(sample));
  }
  const double tail = request.tailFidelity;
  result.sample = [draws, counts, held, ideal, tail](std::size_t k, std::size_t draw) {
    if (k <= held) {
      return ideal;
    }
    const auto& sample = draws->at(draw);
    const double point = static_cast<double>(k);
    const std::size_t next = std::lower_bound(counts.begin(), counts.end(), point) - counts.begin();
    if (next < counts.size() && counts[next] == point) {
      return sample.knots[next];
    }
    const double upper = ((next == 0) ? ideal : sample.knots[next - 1]);
    const double lower = ((next == counts.size()) ? std::min(tail, sample.knots.back()) : sample.knots[next]);
    return lower + sample.between[next] * (upper - lower);
  };
  result.sampleCount = draws->size();
  return result;
}

FidelityPredictor FitBoundedStretchedModel(const FidelityFitRequest& request) {
  if (!request.faultLocationCount || *request.faultLocationCount == 0) {
    throw std::invalid_argument(
        "GetBoundedStretchedFidelityPredictor: positive fault-location count required: " + request.description);
  }
  const double ideal = request.idealFidelity;
  const double tail = request.tailFidelity;
  if (!std::isfinite(ideal) || ideal < 0.0 || ideal > 1.0 || !std::isfinite(tail) || tail < 0.0 || tail > 1.0) {
    throw std::invalid_argument(
        "GetBoundedStretchedFidelityPredictor: ideal or tail fidelity outside [0,1]: " + request.description);
  }
  const double locations = static_cast<double>(*request.faultLocationCount);
  if (request.assumeEndpoint && !request.explicitEndpointFaultCount.second) {
    throw std::runtime_error("Experiment::ModelData: assumed endpoint requires an explicit fault count");
  }

  auto faultData = request.faultData;
  if (tail > 0.0 && request.assumeEndpoint) {
    faultData.erase(request.explicitEndpointFaultCount.first);
  }

  std::size_t exactPrefix = 0;
  for (std::size_t k = 1;; ++k) {
    const auto stratum = request.strata.find(k);
    if (stratum == request.strata.end() || stratum->second.runs < BOUNDED_EXACT_PREFIX_RUNS ||
        !stratum->second.exactAtIdeal) {
      break;
    }
    exactPrefix = k;
  }
  const std::size_t statedCorrectable = request.correctableFaultCount.value_or(0);
  std::size_t correctable = std::max(statedCorrectable, exactPrefix);
  std::size_t origin = std::max(GetBoundedProtectedRange(correctable, request.faultScalingExponent), exactPrefix);
  const bool sampledBeyondOrigin =
      std::any_of(faultData.begin(), faultData.end(), [origin](const auto& entry) { return (entry.first > origin); });
  if (!sampledBeyondOrigin) {
    correctable = statedCorrectable;
    origin = GetBoundedProtectedRange(correctable, request.faultScalingExponent);
  }
  const std::size_t held = std::max(origin, exactPrefix);
  const bool constrained = (origin > correctable && correctable >= 1);
  const double kappa = (request.faultMapDiagonal ? BOUNDED_DIAGONAL_CAP_KAPPA : BOUNDED_CAP_KAPPA);

  std::map<std::size_t, double> projectedMass;
  for (const auto& [k, weight] : request.faultCountFitWeights) {
    if (std::isfinite(weight) && weight > 0.0) {
      projectedMass[k] += weight;
    }
  }
  std::vector<std::array<double, 3>> rows;
  for (const auto& [k, stats] : faultData) {
    const auto [mean, variance] = stats;
    if (k <= origin || !std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0) {
      continue;
    }
    const double standardError = GetStratumStandardError(request, k, variance);
    rows.push_back({static_cast<double>(k - origin), mean, standardError * standardError});
  }
  const auto ExactlyIdeal = [&](const auto& entry) {
    const auto& [k, stats] = entry;
    const auto stratum = request.strata.find(k);
    const bool constant =
        (std::get<1>(stats) == 0.0 || (stratum != request.strata.end() && stratum->second.exactAtIdeal));
    return (std::get<0>(stats) == ideal && constant);
  };
  const bool idealThroughEndpoint =
      (faultData.contains(*request.faultLocationCount) &&
       std::all_of(faultData.begin(), faultData.end(), ExactlyIdeal));

  FidelityPredictor result;
  if (constrained && statedCorrectable >= 1 && request.coherentOnsetScale && ideal != tail && !idealThroughEndpoint) {
    const auto [scale, spread] = *request.coherentOnsetScale;
    if (!std::isfinite(scale) || scale <= 0.0 || !std::isfinite(spread) || spread < 1.0) {
      throw std::invalid_argument(
          "GetBoundedStretchedFidelityPredictor: coherent onset scale must be positive with spread >= 1: " +
          request.description);
    }
    const std::size_t onsetOrigin = 2 * statedCorrectable + 1;
    const std::size_t onsetHeld = std::max(onsetOrigin, exactPrefix);
    const double exponent = static_cast<double>(statedCorrectable) + 1.0;
    const auto Curve = [&](double logKappa) {
      const double logScale = std::log(COHERENT_ONSET_SATURATION) - exponent * (logKappa - std::log(locations));
      return BoundedCurve{ideal, tail, onsetOrigin, onsetHeld, Eigen::Vector2d(logScale, 0.0)};
    };
    const BoundedCurve nominal = Curve(std::log(scale));
    result.mean = [nominal](std::size_t k) { return GetCombinatorialFidelity(nominal, k); };
    result.reportsDrawMedian = true;
    result.parameterCIs = {{nominal.natural[0], exponent * std::log(spread)}, {0.0, 0.0}};
    if (!request.faultCounts.empty() && request.bootstrapDraws > 0) {
      auto curves = std::make_shared<std::vector<BoundedCurve>>();
      for (std::size_t draw = 0; draw < request.bootstrapDraws; ++draw) {
        const double position = (static_cast<double>(draw) + 0.5) / static_cast<double>(request.bootstrapDraws);
        curves->push_back(Curve(std::log(scale) + (2.0 * position - 1.0) * std::log(spread)));
      }
      result.sample = [curves](std::size_t k, std::size_t draw) {
        return GetCombinatorialFidelity(curves->at(draw), k);
      };
      result.sampleCount = curves->size();
    }
    return result;
  }
  if (rows.empty() || ideal == tail || idealThroughEndpoint) {
    result.mean = BoundedCurve{ideal, tail, origin, std::numeric_limits<std::size_t>::max(), Eigen::Vector2d::Zero()};
    return result;
  }

  const auto MakeProblem = [&](double capWidth, bool rateFixed) {
    BoundedFitProblem problem;
    problem.ideal = ideal;
    problem.tail = tail;
    problem.capWidth = capWidth;
    const double weight = 1.0 / static_cast<double>(rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row) {
      problem.rows.push_back({rows[row][0], rows[row][1], weight / rows[row][2]});
    }
    const double largestLogScale = std::log(LARGEST_DECAY_SCALE_PER_LOCATION * locations);
    if (capWidth > 0.0) {
      const double shape = static_cast<double>(correctable) + 2.0;
      const double ratio = (shape - 1.0) / shape;
      const double largestLogPeakSlope = std::log(shape) + ratio * std::log(ratio) - ratio;
      problem.rateFixed = rateFixed;
      problem.lower = Eigen::Vector2d(0.0, std::log(static_cast<double>(correctable)));
      problem.upper = Eigen::Vector2d(
          (rateFixed ? 0.0 : std::max(0.0, largestLogScale - std::log(capWidth) - largestLogPeakSlope)),
          std::log(static_cast<double>(correctable) + 1.0));
    } else {
      problem.lower = Eigen::Vector2d(std::log(SMALLEST_DECAY_SCALE), std::log(BOUNDED_MINIMUM_SHAPE));
      problem.upper = Eigen::Vector2d(largestLogScale, std::log(LARGEST_DECAY_SHAPE));
    }
    return problem;
  };
  const auto ChiSquare = [&](const BoundedFit& fit) {
    const BoundedCurve curve{ideal, tail, 0, 0, GetBoundedCoordinates(fit.problem.capWidth, fit.coordinates).natural};
    double total = 0.0;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      const double residual = curve(static_cast<std::size_t>(rows[row][0])) - rows[row][1];
      total += residual * residual / rows[row][2];
    }
    return total;
  };
  const auto Choose = [&](const BoundedFit& capRate, const std::optional<BoundedFit>& freeRate) {
    return (
        (freeRate && ChiSquare(capRate) - ChiSquare(*freeRate) > BOUNDED_RATE_LIKELIHOOD_RATIO) ? *freeRate : capRate);
  };
  const auto FitWithCap = [&](double capWidth) {
    const BoundedFit capRate = FitBoundedProblem(MakeProblem(capWidth, (capWidth > 0.0)));
    if (!(capWidth > 0.0)) {
      return capRate;
    }
    return Choose(capRate, FitBoundedProblem(MakeProblem(capWidth, false)));
  };

  const double capWidth = (constrained ? kappa * static_cast<double>(origin) : 0.0);
  const BoundedFit nominalFit = FitWithCap(capWidth);
  if (!nominalFit.converged || !std::isfinite(nominalFit.objective)) {
    std::ostringstream message;
    message << "GetBoundedStretchedFidelityPredictor: optimization did not converge for " << request.description
            << " (objective=" << nominalFit.objective << ", parameters=" << nominalFit.coordinates[0] << ", "
            << nominalFit.coordinates[1] << ')';
    throw std::runtime_error(message.str());
  }
  const Eigen::Vector2d natural = GetBoundedCoordinates(capWidth, nominalFit.coordinates).natural;
  const BoundedCurve nominal{ideal, tail, origin, held, natural};
  const auto represented = GetRepresentedMass(faultData, held, projectedMass);
  if (!constrained && IsBoundedCurveContradicted(faultData, nominal, held, request, represented)) {
    return GetMonotoneStrataPredictor(faultData, ideal, held, request, represented);
  }
  if (constrained) {
    result.mean = [nominal](std::size_t k) { return GetCombinatorialFidelity(nominal, k); };
  } else {
    result.mean = nominal;
  }
  result.reportsDrawMedian = constrained;
  result.parameterCIs = {{natural[0], 0.0}, {natural[1], 0.0}};
  if (request.faultCounts.empty() || request.bootstrapDraws == 0) {
    return result;
  }

  const double likelihoodScale = static_cast<double>(rows.size());
  auto curves = std::make_shared<std::vector<BoundedCurve>>();
  for (const auto& coordinates : SampleBoundedCoordinates(
           nominalFit, capWidth, likelihoodScale, request.bootstrapDraws, GetFitDrawSeed(request))) {
    curves->push_back(BoundedCurve{ideal, tail, origin, held, GetBoundedCoordinates(capWidth, coordinates).natural});
  }
  const double tailFraction = std::clamp((100.0 - request.confidenceLevel) / 200.0, 0.0, 0.5);
  for (int axis = 0; axis < 2; ++axis) {
    std::vector<double> values;
    for (const auto& curve : *curves) {
      values.push_back(curve.natural[axis]);
    }
    std::sort(values.begin(), values.end());
    const double lower = values[static_cast<std::size_t>(std::floor(tailFraction * (values.size() - 1)))];
    const double upper = values[static_cast<std::size_t>(std::ceil((1.0 - tailFraction) * (values.size() - 1)))];
    std::get<1>(result.parameterCIs[axis]) = std::max(std::abs(natural[axis] - lower), std::abs(natural[axis] - upper));
  }
  if (constrained) {
    result.sample = [curves](std::size_t k, std::size_t draw) { return GetCombinatorialFidelity(curves->at(draw), k); };
  } else {
    result.sample = [curves](std::size_t k, std::size_t draw) { return curves->at(draw)(k); };
  }
  result.sampleCount = curves->size();
  return result;
}

double GetCombinatorialFidelity(const BoundedCurve& curve, std::size_t k) {
  if (k <= curve.held || curve.ideal == curve.tail) {
    return curve.ideal;
  }
  const double beta = std::exp(curve.natural[1]);
  const double origin = static_cast<double>(curve.origin);
  const double count = static_cast<double>(k);
  const double logHazard =
      -beta * curve.natural[0] + std::lgamma(count + 1.0) - std::lgamma(origin + 2.0) - std::lgamma(count - origin);
  if (logHazard > std::log(EXP_UNDERFLOW_ARGUMENT)) {
    return curve.tail;
  }
  return std::clamp(curve.tail + (curve.ideal - curve.tail) * std::exp(-std::exp(logHazard)), 0.0, 1.0);
}

StrengthStrata PoolStrataAcrossStrengths(const std::vector<StrengthStrata>& strengths) {
  std::map<std::string, StrengthStrata> bySource;
  for (const auto& strength : strengths) {
    auto& dataSet = bySource[strength.source];
    for (const auto& [k, stats] : strength.faultData) {
      const auto [mean, variance] = stats;
      if (!std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0) {
        continue;
      }
      const auto existing = dataSet.faultData.find(k);
      if (existing != dataSet.faultData.end() && std::get<1>(existing->second) <= variance) {
        continue;
      }
      const auto sample = strength.samples.find(k);
      dataSet.faultData[k] = stats;
      dataSet.samples[k] =
          ((sample == strength.samples.end()) ? std::pair<double, std::optional<double>>{0.0, std::nullopt}
                                              : sample->second);
    }
  }
  std::map<std::size_t, double> weightedSums;
  std::map<std::size_t, double> precisions;
  std::map<std::size_t, double> runs;
  std::map<std::size_t, std::optional<double>> constants;
  std::set<std::size_t> varying;
  for (const auto& [source, dataSet] : bySource) {
    for (const auto& [k, stats] : dataSet.faultData) {
      const auto [mean, variance] = stats;
      const auto& [stratumRuns, constant] = dataSet.samples.at(k);
      const double floored =
          std::max(variance, (stratumRuns > 0.0) ? 1.0 / (stratumRuns * stratumRuns) : FIT_VARIANCE_FLOOR);
      weightedSums[k] += mean / floored;
      precisions[k] += 1.0 / floored;
      runs[k] += stratumRuns;
      if (!constant || (constants.contains(k) && constants.at(k) != constant)) {
        varying.insert(k);
      }
      constants.emplace(k, constant);
    }
  }
  StrengthStrata pooled;
  for (const auto& [k, precision] : precisions) {
    const bool constant = !varying.contains(k);
    pooled.faultData[k] = {
        (constant ? *constants.at(k) : weightedSums.at(k) / precision), (constant ? 0.0 : 1.0 / precision)};
    pooled.samples[k] = {runs.at(k), (constant ? constants.at(k) : std::nullopt)};
  }
  return pooled;
}

std::optional<std::size_t> FindFailingGuaranteedStratum(const FidelityFitRequest& request) {
  for (std::size_t k = 1; k <= request.correctableFaultCount.value_or(0); ++k) {
    const auto stratum = request.strata.find(k);
    if (stratum == request.strata.end() || !(stratum->second.runs > 0.0) || stratum->second.exactAtIdeal) {
      continue;
    }
    const auto data = request.faultData.find(k);
    if (data == request.faultData.end()) {
      continue;
    }
    const double error = GetStratumStandardError(request, k, std::get<1>(data->second));
    if (request.idealFidelity - std::get<0>(data->second) > GUARANTEE_FAILURE_STANDARD_ERRORS * error) {
      return k;
    }
  }
  return std::nullopt;
}

FidelityPredictor GetBoundedStretchedFidelityPredictor(const FidelityFitRequest& request) {
  const auto failing = FindFailingGuaranteedStratum(request);
  if (!failing) {
    return FitBoundedStretchedModel(request);
  }
  const std::size_t correctable = *request.correctableFaultCount;
  const double ideal = request.idealFidelity;
  std::vector<double> measured(correctable + 1, ideal);
  std::vector<double> deviations(correctable + 1, 0.0);
  for (std::size_t k = *failing; k <= correctable; ++k) {
    const auto stratum = request.faultData.find(k);
    const bool usable =
        (stratum != request.faultData.end() && std::isfinite(std::get<0>(stratum->second)) &&
         std::isfinite(std::get<1>(stratum->second)) && std::get<1>(stratum->second) >= 0.0);
    if (!usable) {
      FidelityFitRequest reduced = request;
      reduced.correctableFaultCount = *failing - 1;
      FidelityPredictor result = FitBoundedStretchedModel(reduced);
      result.guaranteeFailsAt = failing;
      return result;
    }
    measured[k] = std::min(std::clamp(std::get<0>(stratum->second), 0.0, ideal), measured[k - 1]);
    deviations[k] = GetStratumStandardError(request, k, std::get<1>(stratum->second));
  }
  const double edge = measured[correctable];
  FidelityFitRequest beyond = request;
  beyond.idealFidelity = edge;
  beyond.tailFidelity = std::min(request.tailFidelity, edge);
  for (std::size_t k = 1; k <= correctable; ++k) {
    beyond.strata.erase(k);
  }
  const FidelityPredictor inner = FitBoundedStretchedModel(beyond);
  FidelityPredictor result = inner;
  result.guaranteeFailsAt = failing;
  const auto WithMeasuredEdge = [measured, correctable](std::function<double(std::size_t)> curve) {
    return [curve = std::move(curve), measured, correctable](std::size_t k) {
      return ((k <= correctable) ? measured[k] : curve(k));
    };
  };
  result.mean = WithMeasuredEdge(inner.mean);
  if (inner.sampleCount == 0) {
    return result;
  }
  std::mt19937_64 rng(GetFitDrawSeed(request) ^ GUARANTEE_EDGE_SEED_SALT);
  auto edgeDraws = std::make_shared<std::vector<std::vector<double>>>();
  for (std::size_t draw = 0; draw < inner.sampleCount; ++draw) {
    std::vector<double> values(correctable + 1, ideal);
    for (std::size_t k = *failing; k <= correctable; ++k) {
      values[k] =
          std::min(std::clamp(measured[k] + deviations[k] * DrawStandardNormal(rng), 0.0, ideal), values[k - 1]);
    }
    edgeDraws->push_back(std::move(values));
  }
  const double floor = beyond.tailFidelity;
  result.sample = [edgeDraws, sample = inner.sample, correctable, edge, floor](std::size_t k, std::size_t draw) {
    const auto& values = edgeDraws->at(draw);
    if (k <= correctable) {
      return values[k];
    }
    const double value = sample(k, draw);
    return (
        (edge > floor) ? floor + (values[correctable] - floor) * (value - floor) / (edge - floor)
                       : std::min(value, values[correctable]));
  };
  return result;
}

double GetFaultProbabilityScalingExponent(
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& projectedFaultDistributions) {
  std::vector<double> logChannelInfidelities;
  std::vector<double> logExpectedFaultCounts;
  std::vector<double> laneWeights;
  logChannelInfidelities.reserve(projectedFaultDistributions.size());
  logExpectedFaultCounts.reserve(projectedFaultDistributions.size());
  laneWeights.reserve(projectedFaultDistributions.size());

  for (const auto& [channelInfidelity, faultDistribution] : projectedFaultDistributions) {
    if (!std::isfinite(channelInfidelity) || channelInfidelity < 0.0) {
      throw std::runtime_error("GetFaultProbabilityScalingExponent: invalid channel infidelity");
    }
    if (!(channelInfidelity > 0.0)) {
      continue;
    }

    double expectedFaultCount = 0.0;
    double probabilitySum = 0.0;
    for (const auto& [faultCount, probability] : faultDistribution) {
      if (!std::isfinite(probability) || probability < 0.0) {
        throw std::runtime_error("GetFaultProbabilityScalingExponent: invalid fault probability");
      }
      expectedFaultCount += faultCount * probability;
      probabilitySum += probability;
    }
    if (!std::isfinite(expectedFaultCount) || std::abs(probabilitySum - 1.0) > FAULT_DISTRIBUTION_SUM_TOLERANCE) {
      throw std::runtime_error("GetFaultProbabilityScalingExponent: distribution must be normalized");
    }
    if (!(expectedFaultCount > 0.0)) {
      continue;
    }

    const double laneWeight = std::exp(-expectedFaultCount);
    logChannelInfidelities.push_back(std::log(channelInfidelity));
    logExpectedFaultCounts.push_back(std::log(expectedFaultCount));
    laneWeights.push_back(laneWeight);
  }

  if (logChannelInfidelities.size() < 2) {
    return 0.0;
  }

  const double maximumLaneWeight = *std::max_element(laneWeights.begin(), laneWeights.end());
  if (!(maximumLaneWeight > 0.0)) {
    return 0.0;
  }
  for (double& laneWeight : laneWeights) {
    laneWeight /= maximumLaneWeight;
  }

  const double laneWeightSum = std::accumulate(laneWeights.begin(), laneWeights.end(), 0.0);
  if (!(laneWeightSum > 0.0)) {
    return 0.0;
  }

  double weightedLogChannelMean = 0.0;
  double weightedLogFaultMean = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < laneWeights.size(); ++laneIndex) {
    weightedLogChannelMean += laneWeights[laneIndex] * logChannelInfidelities[laneIndex];
    weightedLogFaultMean += laneWeights[laneIndex] * logExpectedFaultCounts[laneIndex];
  }
  weightedLogChannelMean /= laneWeightSum;
  weightedLogFaultMean /= laneWeightSum;

  double weightedCovariance = 0.0;
  double weightedChannelVariance = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < laneWeights.size(); ++laneIndex) {
    const double centeredChannel = logChannelInfidelities[laneIndex] - weightedLogChannelMean;
    const double centeredFaultCount = logExpectedFaultCounts[laneIndex] - weightedLogFaultMean;
    weightedCovariance += laneWeights[laneIndex] * centeredChannel * centeredFaultCount;
    weightedChannelVariance += laneWeights[laneIndex] * centeredChannel * centeredChannel;
  }

  if (!(weightedChannelVariance > std::numeric_limits<double>::epsilon())) {
    return 0.0;
  }

  const double scalingExponent = weightedCovariance / weightedChannelVariance;
  return (std::isfinite(scalingExponent) && (scalingExponent > 0.0)) ? scalingExponent : 0.0;
}

void ValidateConfidenceBandContainsMean(
    const std::string& context,
    const std::size_t faultCount,
    const double mean,
    const double lowerCI,
    const double upperCI) {
  constexpr double tolerance = 1e-12;
  if (!std::isfinite(mean) || !std::isfinite(lowerCI) || !std::isfinite(upperCI) || lowerCI > upperCI + tolerance ||
      mean < lowerCI - tolerance || mean > upperCI + tolerance) {
    std::ostringstream message;
    message << context << ": invalid confidence band at fault count " << faultCount << " (mean=" << mean
            << ", lowerCI=" << lowerCI << ", upperCI=" << upperCI << ")";
    throw std::runtime_error(message.str());
  }
}

double GetMinimumFitShift(std::optional<std::size_t> correctableFaultCount, double scalingExponent) {
  if (!std::isfinite(scalingExponent) || scalingExponent < 0.0) {
    throw std::runtime_error("GetMinimumFitShift: invalid fault scaling exponent");
  }
  if (!correctableFaultCount || scalingExponent == 0.0) {
    return 0.0;
  }
  const double targetOrder = *correctableFaultCount + 1.0;
  if (targetOrder * (1.0 - scalingExponent) <= FAULT_ORDER_TOLERANCE) {
    return 0.0;
  }
  return std::max(0.0, std::ceil(targetOrder / scalingExponent) - targetOrder);
}

bool IsResolvedFidelityEndpoint(double mean, double variance, double confidenceLevel, double convergenceThreshold) {
  // Inspect the exponent bits of the IEEE 754 (Institute of Electrical and Electronics Engineers floating-point
  // standard) encoding because fast-math may assume std::isfinite is always true.
  const auto IsFinite = [](double value) {
    return (std::bit_cast<std::uint64_t>(value) & DOUBLE_EXPONENT_FIELD) != DOUBLE_EXPONENT_FIELD;
  };
  if (!IsFinite(mean) || mean < 0.0 || mean > 1.0 || !IsFinite(variance) || variance < 0.0) {
    return false;
  }
  const double halfCI = NormalDistributionQuantile(confidenceLevel) * std::sqrt(variance);
  const double scale = std::max(std::min(mean, 1.0 - mean), CONVERGENCE_RELATIVE_FLOOR);
  return halfCI <= convergenceThreshold || (convergenceThreshold > 0.0 && halfCI / scale <= convergenceThreshold);
}

void CountSharedTrialsOnce(std::vector<StrengthDependentStrata>& inputs, const std::vector<std::string>& sources) {
  if (inputs.size() != sources.size()) {
    throw std::invalid_argument("CountSharedTrialsOnce: one source is required per input");
  }
  std::map<std::string, double> inputsPerSource;
  for (const auto& source : sources) {
    inputsPerSource[source] += 1.0;
  }
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    const double sharing = inputsPerSource.at(sources[index]);
    for (auto& [faultCount, stats] : inputs[index].faultData) {
      std::get<1>(stats) *= sharing;
    }
    for (auto& [faultCount, runs] : inputs[index].runs) {
      runs /= sharing;
    }
  }
}

double EvaluateStrengthDependentFidelity(
    std::size_t k,
    double realFraction,
    double ideal,
    double tail,
    double logScale,
    double logShape) {
  const double fraction = std::clamp(realFraction, 0.0, 1.0);
  const double scale = std::exp(logScale);
  const double shape = std::exp(logShape);
  const auto Response = [&](std::size_t real) {
    return (
        (real == 0) ? ideal : tail + (ideal - tail) * std::exp(-std::pow(static_cast<double>(real) / scale, shape)));
  };
  if (k == 0 || fraction == 0.0) {
    return ideal;
  }
  if (fraction == 1.0) {
    return Response(k);
  }
  const double count = static_cast<double>(k);
  double total = 0.0;
  for (std::size_t real = 0; real <= k; ++real) {
    const double chosen = static_cast<double>(real);
    const double logWeight = std::lgamma(count + 1.0) - std::lgamma(chosen + 1.0) - std::lgamma(count - chosen + 1.0) +
        chosen * std::log(fraction) + (count - chosen) * std::log1p(-fraction);
    total += std::exp(logWeight) * Response(real);
  }
  return total;
}

std::vector<StrengthDependentPoint> FitStrengthDependentModel(
    const std::vector<StrengthDependentStrata>& strengths,
    double ideal,
    double tail,
    std::size_t locations,
    double confidenceLevel,
    const std::vector<std::size_t>& faultCounts) {
  if (locations == 0) {
    throw std::invalid_argument("FitStrengthDependentModel: positive fault-location count required");
  }
  const double locationCount = static_cast<double>(locations);
  std::vector<double> meanFractions;
  std::vector<std::vector<std::array<double, 3>>> observations;
  std::size_t largest = 0;
  std::size_t observationCount = 0;
  for (const auto& strength : strengths) {
    double expected = 0.0;
    for (const auto& [k, probability] : strength.distribution) {
      expected += static_cast<double>(k) * probability;
      largest = std::max(largest, k);
    }
    meanFractions.push_back(expected / locationCount);
    auto& rows = observations.emplace_back();
    for (const auto& [k, stats] : strength.faultData) {
      const auto [mean, variance] = stats;
      if (k == 0 || k >= locations || !std::isfinite(mean) || !std::isfinite(variance)) {
        continue;
      }
      const auto runs = strength.runs.find(k);
      const double trials = std::max(((runs == strength.runs.end()) ? 0.0 : runs->second), 1.0);
      rows.push_back({static_cast<double>(k), mean, std::max(variance, 1.0 / (trials * trials))});
      largest = std::max(largest, k);
      ++observationCount;
    }
  }
  for (const std::size_t k : faultCounts) {
    largest = std::max(largest, k);
  }
  const double largestFraction =
      (meanFractions.empty() ? 0.0 : *std::max_element(meanFractions.begin(), meanFractions.end()));
  if (!(largestFraction > 0.0) || observationCount == 0) {
    throw std::invalid_argument(
        "FitStrengthDependentModel: needs a positive mean fault fraction and an observed stratum");
  }
  const Eigen::Vector3d lower(
      STRENGTH_DEPENDENT_MINIMUM_LOG_REAL_FRACTION_SCALE,
      std::log(SMALLEST_DECAY_SCALE),
      std::log(STRENGTH_DEPENDENT_MINIMUM_SHAPE));
  const Eigen::Vector3d upper(
      -std::log(largestFraction),
      std::log(LARGEST_DECAY_SCALE_PER_LOCATION * locationCount),
      std::log(LARGEST_DECAY_SHAPE));

  std::vector<double> logFactorial(largest + 1, 0.0);
  for (std::size_t k = 1; k <= largest; ++k) {
    logFactorial[k] = logFactorial[k - 1] + std::log(static_cast<double>(k));
  }
  const auto Response = [&](const Eigen::Vector3d& parameters, std::size_t upTo) {
    const double scale = std::exp(parameters[1]);
    const double shape = std::exp(parameters[2]);
    std::vector<double> response(upTo + 1, ideal);
    for (std::size_t real = 1; real <= upTo; ++real) {
      response[real] = tail + (ideal - tail) * std::exp(-std::pow(static_cast<double>(real) / scale, shape));
    }
    return response;
  };
  const auto Fidelity = [&](std::size_t k, double fraction, const std::vector<double>& response) {
    if (k == 0 || !(fraction > 0.0)) {
      return ideal;
    }
    if (fraction >= 1.0) {
      return response[k];
    }
    const double logFraction = std::log(fraction);
    const double logRest = std::log1p(-fraction);
    double total = 0.0;
    for (std::size_t real = 0; real <= k; ++real) {
      total += std::exp(
                   logFactorial[k] - logFactorial[real] - logFactorial[k - real] +
                   static_cast<double>(real) * logFraction + static_cast<double>(k - real) * logRest) *
          response[real];
    }
    return total;
  };
  const auto Inside = [&](const Eigen::Vector3d& parameters) {
    return ((parameters.array() >= lower.array()).all() && (parameters.array() <= upper.array()).all());
  };
  std::size_t largestObserved = 0;
  for (const auto& rows : observations) {
    for (const auto& row : rows) {
      largestObserved = std::max(largestObserved, static_cast<std::size_t>(row[0]));
    }
  }
  const auto Residuals = [&](const Eigen::Vector3d& parameters, std::vector<double>& residuals) {
    const auto response = Response(parameters, largestObserved);
    const double factor = std::exp(parameters[0]);
    residuals.clear();
    for (std::size_t strength = 0; strength < observations.size(); ++strength) {
      const double fraction = std::min(1.0, factor * meanFractions[strength]);
      for (const auto& [k, mean, variance] : observations[strength]) {
        residuals.push_back((Fidelity(static_cast<std::size_t>(k), fraction, response) - mean) / std::sqrt(variance));
      }
    }
  };
  const auto ChiSquare = [&](const Eigen::Vector3d& parameters) {
    if (!Inside(parameters)) {
      return std::numeric_limits<double>::infinity();
    }
    std::vector<double> residuals;
    Residuals(parameters, residuals);
    double total = 0.0;
    for (const double residual : residuals) {
      total += residual * residual;
    }
    return total;
  };

  std::function<void(const alglib::real_1d_array&, alglib::real_1d_array&)> objective =
      [&](const alglib::real_1d_array& x, alglib::real_1d_array& fi) {
        std::vector<double> residuals;
        Residuals(Eigen::Vector3d(x[0], x[1], x[2]), residuals);
        for (std::size_t i = 0; i < residuals.size(); ++i) {
          fi[static_cast<alglib::ae_int_t>(i)] = residuals[i];
        }
      };
  alglib::real_1d_array lowerBounds;
  alglib::real_1d_array upperBounds;
  lowerBounds.setcontent(3, lower.data());
  upperBounds.setcontent(3, upper.data());
  Eigen::Vector3d best = Eigen::Vector3d::Zero();
  double bestChiSquare = std::numeric_limits<double>::infinity();
  for (const std::array<double, 3>& startValues : STRENGTH_DEPENDENT_STARTS) {
    const Eigen::Vector3d start(startValues[0], startValues[1], startValues[2]);
    const Eigen::Vector3d inside = start.cwiseMax(lower + Eigen::Vector3d::Constant(STRENGTH_DEPENDENT_START_MARGIN))
                                       .cwiseMin(upper - Eigen::Vector3d::Constant(STRENGTH_DEPENDENT_START_MARGIN));
    alglib::real_1d_array parameters;
    parameters.setcontent(3, inside.data());
    alglib::minlmstate state;
    alglib::minlmreport report;
    alglib::minlmcreatev(
        static_cast<alglib::ae_int_t>(observationCount), parameters, STRENGTH_DEPENDENT_DIFFERENCE_STEP, state);
    alglib::minlmsetbc(state, lowerBounds, upperBounds);
    alglib::minlmsetcond(state, STRENGTH_DEPENDENT_STEP_TOLERANCE, STRENGTH_DEPENDENT_MAXIMUM_ITERATIONS);
    alglib::minlmoptimize(
        state,
        [](const alglib::real_1d_array& x, alglib::real_1d_array& fi, void* context) {
          (*static_cast<std::function<void(const alglib::real_1d_array&, alglib::real_1d_array&)>*>(context))(x, fi);
        },
        nullptr,
        &objective);
    alglib::minlmresults(state, parameters, report);
    if (report.terminationtype <= 0) {
      continue;
    }
    const Eigen::Vector3d candidate(parameters[0], parameters[1], parameters[2]);
    const double value = ChiSquare(candidate);
    if (value < bestChiSquare) {
      bestChiSquare = value;
      best = candidate;
    }
  }
  if (!std::isfinite(bestChiSquare)) {
    throw std::runtime_error("FitStrengthDependentModel: no optimizer start converged");
  }

  std::uint64_t seed = FNV1A_64_OFFSET_BASIS;
  const auto Mix = [&seed](double value) { seed = HashFnv1a64Double(value, seed); };
  for (std::size_t strength = 0; strength < observations.size(); ++strength) {
    Mix(meanFractions[strength]);
    for (const auto& row : observations[strength]) {
      Mix(row[0]);
      Mix(row[1]);
      Mix(row[2]);
    }
  }
  Mix(ideal);
  Mix(tail);
  std::mt19937_64 rng(seed);
  Eigen::Vector3d current = best;
  double currentChiSquare = bestChiSquare;
  Eigen::Vector3d step = Eigen::Vector3d::Constant(STRENGTH_DEPENDENT_INITIAL_STEP);
  std::vector<Eigen::Vector3d> recent;
  std::size_t accepted = 0;
  std::vector<Eigen::Vector3d> draws;
  const std::size_t total = STRENGTH_DEPENDENT_BURN_IN + STRENGTH_DEPENDENT_DRAWS * STRENGTH_DEPENDENT_THINNING;
  for (std::size_t iteration = 0; iteration < total; ++iteration) {
    // Named draws fix their order; the evaluation order of constructor arguments differs between compilers.
    const double firstStep = DrawStandardNormal(rng);
    const double secondStep = DrawStandardNormal(rng);
    const double thirdStep = DrawStandardNormal(rng);
    const Eigen::Vector3d proposal = current + step.cwiseProduct(Eigen::Vector3d(firstStep, secondStep, thirdStep));
    const double proposalChiSquare = ChiSquare(proposal);
    // 1 - u lies in (0, 1], so PortableLog never sees zero.
    if (PortableLog(1.0 - DrawUnitInterval(rng)) < -(proposalChiSquare - currentChiSquare) / 2.0) {
      current = proposal;
      currentChiSquare = proposalChiSquare;
      ++accepted;
    }
    recent.push_back(current);
    if (iteration < STRENGTH_DEPENDENT_BURN_IN &&
        iteration % STRENGTH_DEPENDENT_TUNING_WINDOW == STRENGTH_DEPENDENT_TUNING_WINDOW - 1) {
      const double rate = static_cast<double>(accepted) / static_cast<double>(STRENGTH_DEPENDENT_TUNING_WINDOW);
      step *= std::exp(rate - STRENGTH_DEPENDENT_TARGET_ACCEPTANCE);
      Eigen::Vector3d average = Eigen::Vector3d::Zero();
      for (const auto& point : recent) {
        average += point;
      }
      average /= static_cast<double>(recent.size());
      Eigen::Vector3d spread = Eigen::Vector3d::Zero();
      for (const auto& point : recent) {
        spread += (point - average).cwiseAbs2();
      }
      spread = (spread / static_cast<double>(recent.size())).cwiseSqrt();
      for (int axis = 0; axis < 3; ++axis) {
        const double tuned =
            ((spread[axis] > 0.0) ? 0.5 * step[axis] + 0.5 * METROPOLIS_OPTIMAL_SCALE / std::sqrt(3.0) * spread[axis]
                                  : step[axis]);
        step[axis] = std::clamp(tuned, STRENGTH_DEPENDENT_MINIMUM_STEP, STRENGTH_DEPENDENT_MAXIMUM_STEP);
      }
      accepted = 0;
      recent.clear();
    }
    if (iteration >= STRENGTH_DEPENDENT_BURN_IN &&
        (iteration - STRENGTH_DEPENDENT_BURN_IN) % STRENGTH_DEPENDENT_THINNING == 0) {
      draws.push_back(current);
    }
  }

  const double tailFraction = std::clamp((100.0 - confidenceLevel) / 200.0, 0.0, 0.5);
  const auto Summarize = [tailFraction](std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t count = values.size();
    const double median = ((count % 2) ? values[count / 2] : 0.5 * (values[count / 2 - 1] + values[count / 2]));
    const double average = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(count);
    double squares = 0.0;
    for (const double value : values) {
      squares += (value - average) * (value - average);
    }
    return std::array<double, 4>{
        median,
        squares / static_cast<double>(count - 1),
        values[static_cast<std::size_t>(std::floor(tailFraction * (count - 1)))],
        values[static_cast<std::size_t>(std::ceil((1.0 - tailFraction) * (count - 1)))]};
  };
  std::vector<StrengthDependentPoint> points(strengths.size());
  std::vector<std::vector<std::vector<double>>> curveDraws(
      strengths.size(), std::vector<std::vector<double>>(faultCounts.size()));
  for (const auto& draw : draws) {
    const auto response = Response(draw, largest);
    const double factor = std::exp(draw[0]);
    for (std::size_t strength = 0; strength < strengths.size(); ++strength) {
      const double fraction = std::min(1.0, factor * meanFractions[strength]);
      std::vector<double> curve(largest + 1);
      for (std::size_t k = 0; k <= largest; ++k) {
        curve[k] = Fidelity(k, fraction, response);
      }
      double logical = 0.0;
      for (const auto& [k, probability] : strengths[strength].distribution) {
        logical += probability * curve[k];
      }
      points[strength].logicalDraws.push_back(std::min(logical, 1.0));
      for (std::size_t index = 0; index < faultCounts.size(); ++index) {
        curveDraws[strength][index].push_back(curve[faultCounts[index]]);
      }
    }
  }
  for (std::size_t strength = 0; strength < strengths.size(); ++strength) {
    auto& point = points[strength];
    point.logicalSummary = Summarize(point.logicalDraws);
    if (faultCounts.empty()) {
      continue;
    }
    point.fitSeries.assign(5, {});
    for (std::size_t index = 0; index < faultCounts.size(); ++index) {
      const auto summary = Summarize(curveDraws[strength][index]);
      point.fitSeries[0].push_back(static_cast<double>(faultCounts[index]));
      point.fitSeries[1].push_back(summary[0]);
      point.fitSeries[2].push_back(summary[1]);
      point.fitSeries[3].push_back(summary[2]);
      point.fitSeries[4].push_back(summary[3]);
    }
  }
  return points;
}
