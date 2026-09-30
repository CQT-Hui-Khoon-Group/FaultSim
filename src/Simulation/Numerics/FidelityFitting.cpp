////////////////////////////////////////////////////////////
/// @file FidelityFitting.cpp
/// @brief Shared encoding-selected fidelity fitting and paired uncertainty propagation.
///
/// Retains logistic and None/CliNR zero-tail policies, and supplies a protected
/// robust decay for FourTwoTwo. Its uncertainty integrates the bounded likelihood
/// and shared penalties rather than reusing a Gaussian fit covariance.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FidelityFitting.hpp"
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <alglib/optimization.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

double EvaluateProtectedFidelity(
    double k, double logScale, double beta, const ProtectedFidelityFitContext& context) {
  if (!std::isfinite(k) || k < 0.0 || !std::isfinite(logScale) || !std::isfinite(beta) || beta <= 0.0 ||
      !std::isfinite(context.idealFidelity) || context.idealFidelity < 0.0 || context.idealFidelity > 1.0 ||
      !std::isfinite(context.asymptote) || context.asymptote < 0.0 || context.asymptote > context.idealFidelity ||
      !std::isfinite(context.meanFaultProbability) || context.meanFaultProbability < 0.0 ||
      context.meanFaultProbability > 1.0 || !std::isfinite(context.scalingExponent) ||
      context.scalingExponent < 0.0 || (context.meanFaultProbability > 0.0 && context.scalingExponent == 0.0))
    throw std::invalid_argument("EvaluateProtectedFidelity: invalid metadata or parameters");
  if (k <= context.protectedFaultCount || context.meanFaultProbability == 0.0) return context.idealFidelity;
  const double deficit = std::max(0.0, (context.protectedFaultCount + 1.0) / context.scalingExponent - k);
  // One shared density crossover, not a per-channel or AVG/WRST threshold.
  const double logSuppression = deficit * std::log(std::min(1.0, context.meanFaultProbability / 0.3));
  const double logHazard = beta * (std::log(k - context.protectedFaultCount) - logScale) + logSuppression;
  if (logHazard > std::log(745.0)) return context.asymptote;
  return context.asymptote + (context.idealFidelity - context.asymptote) * std::exp(-std::exp(logHazard));
}

void ProtectedFidelityCallback(
    const alglib::real_1d_array& parameters, alglib::real_1d_array& residuals, void* context) {
  const auto& fit = *static_cast<const ProtectedFidelityFitContext*>(context);
  std::size_t i = 0;
  for (const auto& [k, mean, error, weight] : fit.observations) {
    const double z = (EvaluateProtectedFidelity(k, parameters[0], parameters[1], fit) - mean) / error;
    // log1p retains small residuals; the large branch avoids overflowing z*z.
    const double loss = std::abs(z) < 1e150 ? 5.0 * std::log1p(z*z/4.0)
        : 10.0 * (std::log(std::abs(z)) - std::log(2.0));
    residuals[i++] = std::copysign(std::sqrt(weight * loss), z);
  }
  residuals[i++] = (parameters[0] - fit.logScaleCenter) / 1.5;
  residuals[i] = (parameters[1] - 1.5) / 0.75;
}

std::vector<Eigen::Vector2d> GetProtectedFidelityParameterSamples(
    const ProtectedFidelityFitContext& context, const Eigen::Vector2d& mode, std::size_t resolution) {
  if (resolution < 8 || resolution > 1024)
    throw std::invalid_argument("Protected fidelity quadrature: resolution outside [8,1024]");
  alglib::real_1d_array parameters, residuals;
  parameters.setlength(2);
  residuals.setlength(context.observations.size() + 2);
  const auto Objective = [&](double a, double b) {
    parameters[0] = a;
    parameters[1] = b;
    ProtectedFidelityCallback(parameters, residuals, const_cast<ProtectedFidelityFitContext*>(&context));
    double value = 0.0;
    for (alglib::ae_int_t i = 0; i < residuals.length(); ++i) value += residuals[i] * residuals[i];
    return value;
  };
  const double baseline = Objective(mode[0], mode[1]);
  constexpr double step = 1e-5;
  Eigen::Matrix2d curvature;
  for (int axis = 0; axis < 2; ++axis) {
    auto left = mode, right = mode;
    left[axis] -= step;
    right[axis] += step;
    curvature(axis, axis) = (Objective(left[0], left[1]) + Objective(right[0], right[1]) - 2 * baseline) /
        (2 * step * step);
  }
  curvature(0, 1) = curvature(1, 0) =
      (Objective(mode[0]+step, mode[1]+step) - Objective(mode[0]+step, mode[1]-step) -
       Objective(mode[0]-step, mode[1]+step) + Objective(mode[0]-step, mode[1]-step)) / (8 * step * step);
  // Curvature only places integration cells; it is not the uncertainty distribution.
  const double determinant = curvature(0,0) * curvature(1,1) - curvature(0,1) * curvature(1,0);
  std::array<double, 2> widths = {1.5, 0.75};
  if (curvature(0,0) > 0 && curvature(1,1) > 0 && determinant > 0) {
    widths = {std::sqrt(curvature(1,1) / determinant), std::sqrt(curvature(0,0) / determinant)};
  }
  const std::array<double, 2> lower = {-5.0, 0.25}, upper = {10.0, 4.0};
  std::array<std::vector<double>, 2> edges;
  for (int axis = 0; axis < 2; ++axis) {
    const double width = std::clamp(widths[axis], 1e-7, upper[axis] - lower[axis]);
    const double left = std::asinh((lower[axis] - mode[axis]) / width);
    const double right = std::asinh((upper[axis] - mode[axis]) / width);
    for (std::size_t i = 0; i <= resolution; ++i) {
      const double fraction = static_cast<double>(i) / resolution;
      edges[axis].push_back(lower[axis] + fraction * (upper[axis] - lower[axis]));
      edges[axis].push_back(std::clamp(mode[axis] + width * std::sinh(left + fraction * (right-left)),
                                     lower[axis], upper[axis]));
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
      const double x = std::midpoint(edges[0][i-1], edges[0][i]);
      const double y = std::midpoint(edges[1][j-1], edges[1][j]);
      const double area = (edges[0][i]-edges[0][i-1]) * (edges[1][j]-edges[1][j-1]);
      if (!(area > 0.0)) continue;
      nodes.emplace_back(x, y);
      cellWidths.emplace_back(edges[0][i]-edges[0][i-1], edges[1][j]-edges[1][j-1]);
      logMasses.push_back(-0.5 * (Objective(x, y) - baseline) + std::log(area));
    }
    if (!nodes.empty() && (rowEnds.empty() || rowEnds.back() != nodes.size())) rowEnds.push_back(nodes.size());
  }
  const double maximum = *std::max_element(logMasses.begin(), logMasses.end());
  double total = 0.0;
  for (double& mass : logMasses) {
    total += std::exp(mass - maximum);
    mass = total;
  }
  if (!std::isfinite(total) || !(total > 0.0))
    throw std::runtime_error("Protected fidelity quadrature: invalid integrated mass");
  std::vector<Eigen::Vector2d> samples;
  samples.reserve(ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT);
  std::size_t row = 0;
  for (std::size_t i = 0; i < ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT; ++i) {
    const double xTarget = total * (i + 0.5) / ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT;
    while (row + 1 < rowEnds.size() && logMasses[rowEnds[row]-1] <= xTarget) ++row;
    const std::size_t begin = row == 0 ? 0 : rowEnds[row-1];
    const double before = begin == 0 ? 0.0 : logMasses[begin-1];
    // Invert the marginal and conditional CDF separately. Flattened systematic
    // resampling aliases the y grid (and can manufacture non-convergence).
    double fraction = 0.0, place = 0.5;
    for (std::size_t bits = i+1; bits != 0; bits >>= 1, place *= 0.5) fraction += (bits & 1) * place;
    const double rowMassEnd = logMasses[rowEnds[row]-1];
    const double yTarget = std::min(before + fraction * (rowMassEnd-before), std::nextafter(rowMassEnd, before));
    const auto position = std::upper_bound(logMasses.begin()+begin, logMasses.begin()+rowEnds[row], yTarget);
    const std::size_t node = std::distance(logMasses.begin(), position);
    const double cellBefore = node == 0 ? 0.0 : logMasses[node-1];
    const double xFraction = (xTarget-before) / (logMasses[rowEnds[row]-1]-before);
    const double yFraction = (yTarget-cellBefore) / (logMasses[node]-cellBefore);
    // The quadrature approximates density as constant within a cell, not a point
    // mass at its center. Inverting within that cell avoids stair-stepped tail quantiles.
    samples.push_back(nodes[node] + cellWidths[node].cwiseProduct(Eigen::Vector2d(xFraction-0.5, yFraction-0.5)));
  }
  return samples;
}

FidelityPredictor GetProtectedFidelityPredictor(const FidelityFitRequest& request, std::size_t protectedFaultCount) {
  if (!request.meanFaultProbability)
    throw std::invalid_argument("Protected fidelity fit requires unconditional fault density: " + request.description);
  if (!std::isfinite(request.confidenceLevel) || request.confidenceLevel <= 0.0 || request.confidenceLevel > 100.0 ||
      !std::isfinite(request.convergenceThreshold) || request.convergenceThreshold < 0.0 ||
      (request.assumeEndpoint && !request.explicitEndpointFaultCount.second))
    throw std::invalid_argument("Protected fidelity fit: invalid confidence or endpoint metadata");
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
  const auto endpoint = request.explicitEndpointFaultCount.second
      ? request.faultData.find(request.explicitEndpointFaultCount.first)
      : (request.faultData.empty() ? request.faultData.end() : std::prev(request.faultData.end()));
  if (!request.assumeEndpoint && endpoint != request.faultData.end() &&
      std::get<0>(endpoint->second) == 0.0 &&
      IsResolvedFidelityEndpoint(0.0, std::get<1>(endpoint->second), request.confidenceLevel, request.convergenceThreshold))
    context.asymptote = 0.0;
  const double scaledOrder = (protectedFaultCount + 1.0) / context.scalingExponent;
  if (!std::isfinite(scaledOrder))
    throw std::invalid_argument("Protected fidelity fit: scaling exponent is numerically unresolved");
  // Reuse the existing 1e-3 order tolerance at near-integer scaling boundaries.
  const double scaledPrefix = std::max<double>(protectedFaultCount, std::ceil(scaledOrder - 1e-3) - 1);
  context.logScaleCenter = std::log(2.0 * (scaledPrefix + 1.0));
  std::map<std::size_t, double> weights;
  for (const auto& [k, weight] : request.faultCountFitWeights) {
    if (!std::isfinite(weight) || weight < 0.0)
      throw std::invalid_argument("Protected fidelity fit: invalid objective weight");
    weights[k] += weight;
  }
  double weightSum = 0.0;
  for (const auto& [k, stats] : request.faultData) {
    const auto [mean, variance] = stats;
    if (k == 0 || !std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0) continue;
    const double weight = weights.empty() ? 1.0 : weights[k];
    context.observations.emplace_back(k, mean, std::sqrt(std::max(variance, FitVarianceFloor)), weight);
    weightSum += weight;
  }
  if (context.observations.empty())
    throw std::runtime_error("Protected fidelity fit: no finite observations for " + request.description);
  const double averageWeight = weightSum / context.observations.size();
  for (auto& observation : context.observations)
    std::get<3>(observation) = averageWeight > 0 ? 0.1 + 0.9 * std::get<3>(observation) / averageWeight : 1.0;
  alglib::real_1d_array lower = "[-5,0.25]", upper = "[10,4]", parameters, residuals;
  parameters.setlength(2);
  residuals.setlength(context.observations.size()+2);
  Eigen::Vector2d mode;
  double best = std::numeric_limits<double>::infinity();
  for (double beta : {1.0, 2.5}) {
    parameters[0] = std::clamp(context.logScaleCenter, -5.0, 10.0);
    parameters[1] = beta;
    alglib::minlmstate state;
    alglib::minlmreport report;
    alglib::minlmcreatev(residuals.length(), parameters, 1e-5, state);
    alglib::minlmsetbc(state, lower, upper);
    alglib::minlmsetcond(state, 1e-8, 1000);
    alglib::minlmoptimize(state, ProtectedFidelityCallback, nullptr, &context);
    alglib::minlmresults(state, parameters, report);
    if (report.terminationtype <= 0 || report.terminationtype == 5) continue;
    ProtectedFidelityCallback(parameters, residuals, &context);
    double value = 0.0;
    for (alglib::ae_int_t i = 0; i < residuals.length(); ++i) value += residuals[i]*residuals[i];
    if (value < best) {
      best = value;
      mode = {parameters[0], parameters[1]};
    }
  }
  if (!std::isfinite(best)) throw std::runtime_error("Protected fidelity optimization failed: " + request.description);
  FidelityPredictor result;
  result.mean = [context, mode](std::size_t k) { return EvaluateProtectedFidelity(k, mode[0], mode[1], context); };
  result.parameterCIs = {{mode[0], 0.0}, {mode[1], 0.0}};
  if (request.faultCounts.empty()) return result;
  auto samples = GetProtectedFidelityParameterSamples(context, mode, 64);
  const double tail = std::clamp((100.0-request.confidenceLevel)/200.0, 0.0, 0.5);
  const auto Summary = [&](const auto& draws, std::size_t k) {
    std::vector<double> values;
    for (const auto& draw : draws) values.push_back(EvaluateProtectedFidelity(k, draw[0], draw[1], context));
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    std::sort(values.begin(), values.end());
    return Eigen::Vector3d(mean, values[std::floor(tail*(values.size()-1))],
                          values[std::ceil((1-tail)*(values.size()-1))]);
  };
  bool converged = false;
  for (std::size_t resolution : {128, 256, 512, 1024}) {
    auto refined = GetProtectedFidelityParameterSamples(context, mode, resolution);
    double difference = 0.0;
    for (std::size_t k : request.faultCounts)
      difference = std::max(difference, (Summary(samples, k)-Summary(refined, k)).cwiseAbs().maxCoeff());
    samples = std::move(refined);
    if (difference < 0.005) { converged = true; break; }
  }
  if (!converged) throw std::runtime_error("Protected fidelity quadrature did not refine: " + request.description);
  for (std::size_t axis = 0; axis < 2; ++axis) {
    std::vector<double> values;
    for (const auto& draw : samples) values.push_back(draw[axis]);
    std::sort(values.begin(), values.end());
    std::get<1>(result.parameterCIs[axis]) = std::max(
        std::abs(mode[axis]-values[std::floor(tail*(values.size()-1))]),
        std::abs(mode[axis]-values[std::ceil((1-tail)*(values.size()-1))]));
  }
  result.sampleCount = samples.size();
  result.sample = [context, samples = std::move(samples)](std::size_t k, std::size_t draw) {
    const auto& parameters = samples.at(draw);
    return EvaluateProtectedFidelity(k, parameters[0], parameters[1], context);
  };
  return result;
}

double EvaluateStretchedExponential(double k, double ideal, double logRate, double beta) {
  if (!std::isfinite(k) || k < 0.0 || !std::isfinite(ideal) || ideal < 0.0 || ideal > 1.0 ||
      !std::isfinite(logRate) || !std::isfinite(beta) || beta <= 0.0)
    throw std::invalid_argument("EvaluateStretchedExponential: invalid inputs");
  if (k == 0.0 || ideal == 0.0) return ideal;
  const double logPower = logRate + beta * std::log(k);
  if (logPower > std::log(745.0)) return 0.0;
  return ideal * std::exp(-std::exp(logPower));
}

Eigen::Vector2d GetStretchedExponentialGradient(double k, double ideal, double logRate, double beta) {
  const double fidelity = EvaluateStretchedExponential(k, ideal, logRate, beta);
  if (k == 0.0 || fidelity == 0.0) return Eigen::Vector2d::Zero();
  const double logCount = std::log(k);
  const double sensitivity = -fidelity * std::exp(logRate + beta * logCount);
  return Eigen::Vector2d(sensitivity, sensitivity * logCount);
}

void StretchedExponentialCallback(
    const alglib::real_1d_array& coeffs, const alglib::real_1d_array& abscissa,
    double& ordinate, void* context) {
  ordinate = EvaluateStretchedExponential(abscissa[0], *static_cast<double*>(context), coeffs[0], coeffs[1]);
}

FidelityPredictor GetStretchedExponentialFidelityPredictor(const FidelityFitRequest& request) {
  std::vector<std::size_t> counts;
  std::vector<double> means, variances, objectiveWeights;
  std::map<std::size_t, double> rawWeights;
  for (const auto& [k, weight] : request.faultCountFitWeights)
    if (std::isfinite(weight) && weight > 0.0) rawWeights[k] += weight;
  double weightSum = 0.0;
  for (const auto& [k, stats] : request.faultData) {
    const auto [mean, variance] = stats;
    if (k == 0 || !std::isfinite(mean) || mean < 0.0 || mean > 1.0 ||
        !std::isfinite(variance) || variance < 0.0) continue;
    counts.push_back(k);
    means.push_back(mean);
    variances.push_back(variance);
    objectiveWeights.push_back(rawWeights.contains(k) ? rawWeights.at(k) : 0.0);
    weightSum += objectiveWeights.back();
  }
  if (counts.empty())
    throw std::runtime_error("GetStretchedExponentialFidelityPredictor: no usable observations: " + request.description);
  const std::size_t positiveRows = std::count_if(objectiveWeights.begin(), objectiveWeights.end(),
                                                [](double weight) { return weight > 0.0; });
  for (auto& weight : objectiveWeights)
    weight = weightSum > 0.0 ? weight * positiveRows / weightSum : 1.0;
  alglib::real_2d_array x;
  alglib::real_1d_array y, weights;
  x.setlength(counts.size(), 1);
  y.setlength(counts.size());
  weights.setlength(counts.size());
  for (std::size_t i = 0; i < counts.size(); ++i) {
    x[i][0] = counts[i];
    y[i] = means[i];
    weights[i] = std::sqrt(objectiveWeights[i] / std::max(variances[i], FitVarianceFloor));
  }
  alglib::real_1d_array lower = "[-inf, 1e-6]", upper = "[+inf, +inf]";
  Eigen::Vector2d parameters;
  double best = std::numeric_limits<double>::infinity();
  double ideal = request.idealFidelity;
  for (double beta : {0.5, 1.0, 2.0}) {
    alglib::real_1d_array initial;
    initial.setlength(2);
    initial[0] = -beta * std::log(std::max(1.0, static_cast<double>(counts[counts.size() / 2])));
    initial[1] = beta;
    alglib::lsfitstate state;
    alglib::lsfitcreatewf(x, y, weights, initial, 1e-4, state);
    alglib::lsfitsetbc(state, lower, upper);
    alglib::lsfitsetcond(state, 1e-8, 0);
    alglib::lsfitfit(state, StretchedExponentialCallback, nullptr, &ideal);
    alglib::lsfitreport report;
    alglib::real_1d_array candidate;
    alglib::lsfitresults(state, candidate, report);
    if (report.terminationtype > 0 && std::isfinite(report.wrmserror) && report.wrmserror < best) {
      best = report.wrmserror;
      parameters = Eigen::Vector2d(candidate[0], candidate[1]);
    }
  }
  if (!std::isfinite(best))
    throw std::runtime_error("GetStretchedExponentialFidelityPredictor: optimization failed: " + request.description);
  Eigen::Matrix2d information = Eigen::Matrix2d::Zero();
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const auto gradient = GetStretchedExponentialGradient(counts[i], ideal, parameters[0], parameters[1]);
    information.noalias() += weights[i] * weights[i] * gradient * gradient.transpose();
  }
  // Preserve the existing scaled information regularization in the actual 2-D space.
  Eigen::Vector2d scales = Eigen::Vector2d::Ones();
  for (int i = 0; i < 2; ++i)
    if (information(i, i) > 0.0) scales[i] = 1.0 / std::sqrt(information(i, i));
  const Eigen::Matrix2d normalized = scales.asDiagonal() * information * scales.asDiagonal();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(normalized);
  if (solver.info() != Eigen::Success)
    throw std::runtime_error("GetStretchedExponentialFidelityPredictor: invalid information");
  const double floor = 1e-12 * std::max(1.0, solver.eigenvalues().maxCoeff());
  const Eigen::Matrix2d covariance = scales.asDiagonal() * solver.eigenvectors() *
      solver.eigenvalues().cwiseMax(floor).cwiseInverse().asDiagonal() *
      solver.eigenvectors().transpose() * scales.asDiagonal();
  FidelityPredictor result;
  result.mean = [ideal, parameters](std::size_t k) {
    return EvaluateStretchedExponential(k, ideal, parameters[0], parameters[1]);
  };
  const double z = NormalDistributionQuantile(request.confidenceLevel);
  for (int i = 0; i < 2; ++i)
    result.parameterCIs.emplace_back(parameters[i], z * std::sqrt(std::max(0.0, covariance(i, i))));
  if (request.faultCounts.empty()) return result;

  std::random_device device;
  std::mt19937 rng(device());
  const Eigen::Vector2d low(-std::numeric_limits<double>::infinity(), 1e-6);
  const Eigen::Vector2d high = Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity());
  auto draws = std::make_shared<std::vector<Eigen::VectorXd>>(SampleBoundedFitParameters(
      parameters, covariance, low, high, true,
      [low, high](std::size_t coordinate, const Eigen::VectorXd&) {
        return std::pair<double, double>{low[coordinate], high[coordinate]};
      }, ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT, rng));
  result.sample = [ideal, draws](std::size_t k, std::size_t draw) {
    const auto& values = draws->at(draw);
    return EvaluateStretchedExponential(k, ideal, values[0], values[1]);
  };
  result.sampleCount = draws->size();
  return result;
}

LogisticFitResult FitLogisticModel(const FidelityFitRequest& request, std::optional<bool> resolvedEndpoint) {
  const auto& faultData = request.faultData;
  const double confidenceLevel = request.confidenceLevel;
  const auto& faultCountFitWeights = request.faultCountFitWeights;
  const auto explicitEndpointFaultCount = request.explicitEndpointFaultCount;
  const double convergenceThreshold = request.convergenceThreshold;
  const double faultScalingExponent = request.faultScalingExponent;
  const bool assumeEndpoint = request.assumeEndpoint;
  if (assumeEndpoint && !explicitEndpointFaultCount.second) {
    throw std::runtime_error("Experiment::ModelData: assumed endpoint requires an explicit fault count");
  }
  const auto correctableFaultCount = request.correctableFaultCount;
  const std::size_t idealFaultCount = correctableFaultCount.value_or(0);
  const double asymptoteTop = request.idealFidelity;
  std::unordered_map<std::size_t, double> rawFitWeightByFaultCount;
  for (const auto& [faultCount, weight] : faultCountFitWeights) {
    if (std::isfinite(weight) && weight > 0.0) {
      rawFitWeightByFaultCount[faultCount] += weight;
    }
  }

  const auto NormalizedFitWeight = [&](const std::map<std::size_t, std::tuple<double, double>>& sourceFaultData) {
    std::unordered_map<std::size_t, double> normalizedWeights;
    if (rawFitWeightByFaultCount.empty()) {
      return normalizedWeights;
    }

    double weightSum = 0.0;
    std::size_t positiveWeightRows = 0;
    for (const auto& [faultCount, stats] : sourceFaultData) {
      if (faultCount <= idealFaultCount) {
        continue;
      }
      const auto [mean, variance] = stats;
      if (mean < 0.0 || mean > 1.0 || variance < 0.0) {
        continue;
      }
      const auto weightIt = rawFitWeightByFaultCount.find(faultCount);
      if (weightIt == rawFitWeightByFaultCount.end() || !(weightIt->second > 0.0)) {
        continue;
      }
      weightSum += weightIt->second;
      positiveWeightRows++;
    }
    if (!(weightSum > 0.0) || positiveWeightRows == 0) {
      normalizedWeights.clear();
      return normalizedWeights;
    }

    const double normalization = positiveWeightRows / weightSum;
    for (const auto& [faultCount, rawWeight] : rawFitWeightByFaultCount) {
      normalizedWeights[faultCount] = rawWeight * normalization;
    }
    return normalizedWeights;
  };

  const auto FitUnconstrained = [&](std::map<std::size_t, std::tuple<double, double>> fitSourceFaultData,
                                    std::optional<bool> resolvedEndpoint = std::nullopt) {
    LogisticFitResult fit;
    fit.asymptoteBottom = asymptoteTop;
    const bool hasMaxSampledFaultCount = (!fitSourceFaultData.empty());
    const std::size_t maxSampledFaultCount = (hasMaxSampledFaultCount ? fitSourceFaultData.rbegin()->first : 0);
    const bool hasExplicitEndpoint = explicitEndpointFaultCount.second;
    const bool hasFitEndpointFaultCount = (hasExplicitEndpoint || hasMaxSampledFaultCount);
    const std::size_t fitEndpointFaultCount =
        (hasExplicitEndpoint ? explicitEndpointFaultCount.first : maxSampledFaultCount);
    if (hasFitEndpointFaultCount) {
      const auto endpointIt = fitSourceFaultData.find(fitEndpointFaultCount);
      const bool endpointWasObserved = (endpointIt != fitSourceFaultData.end());
      const bool resolved =
          (!assumeEndpoint && endpointWasObserved &&
           resolvedEndpoint.value_or(IsResolvedFidelityEndpoint(
               std::get<0>(endpointIt->second),
               std::get<1>(endpointIt->second),
               confidenceLevel,
               convergenceThreshold)));
      fit.endpointAnchorAssumed = (!resolved);
      if (!endpointWasObserved && !assumeEndpoint) {
        throw std::runtime_error(
            "Experiment::ModelData: missing endpoint observation at k=" + std::to_string(fitEndpointFaultCount));
      }
      fit.endpointMean = (resolved ? std::get<0>(endpointIt->second) : 0.5);
      fit.endpointVariance = (resolved ? std::get<1>(endpointIt->second) : 0.0);
      fit.asymptoteBottom = fit.endpointMean;
      fit.hasEndpointAnchor = true;
      fit.endpointFaultCount = fitEndpointFaultCount;
      if (!resolved) {
        fitSourceFaultData[fitEndpointFaultCount] = {fit.endpointMean, 0.0};
      }
    }

    const auto normalizedFitWeightByFaultCount = NormalizedFitWeight(fitSourceFaultData);
    const auto FitWeightFactor = [&](const std::size_t faultCount) {
      if (normalizedFitWeightByFaultCount.empty()) {
        return 1.0;
      }
      const auto weightIt = normalizedFitWeightByFaultCount.find(faultCount);
      return (weightIt != normalizedFitWeightByFaultCount.end()) ? std::max(0.0, weightIt->second) : 0.0;
    };

    for (const auto& [faultCount, stats] : fitSourceFaultData) {
      (void)(stats);
      if (faultCount > idealFaultCount) {
        fit.rowCount++;
      }
    }
    if (fit.rowCount == 0) {
      return fit;
    }

    alglib::real_2d_array predictors;
    predictors.setlength(fit.rowCount + 1, 1);
    alglib::real_1d_array responses;
    responses.setlength(fit.rowCount + 1);
    alglib::real_1d_array weights;
    weights.setlength(fit.rowCount + 1);

    predictors[0][0] = 0.0;
    responses[0] = asymptoteTop;
    weights[0] = 1.0;

    double maxObservedFiniteWeight = 1.0;
    for (const auto& [faultCount, stats] : fitSourceFaultData) {
      if (faultCount <= idealFaultCount || (fit.hasEndpointAnchor && faultCount == fit.endpointFaultCount)) {
        continue;
      }
      const auto [mean, variance] = stats;
      const double objectiveWeight = FitWeightFactor(faultCount);
      if (mean >= 0.0 && mean <= 1.0 && variance >= 0.0 && objectiveWeight > 0.0) {
        maxObservedFiniteWeight = std::max(maxObservedFiniteWeight,
            std::sqrt(objectiveWeight / std::max(variance, FitVarianceFloor)));
      }
    }

    std::size_t rowIndex = 1;
    for (const auto& [faultCount, stats] : fitSourceFaultData) {
      if (faultCount <= idealFaultCount) {
        continue;
      }
      const auto [mean, variance] = stats;
      predictors[rowIndex][0] = ((faultCount > idealFaultCount) ? faultCount - idealFaultCount : 0);
      responses[rowIndex] = 0.0;
      weights[rowIndex] = 0.0;
      double objectiveWeight = 0.0;
      if (mean >= 0.0 && mean <= 1.0) {
        responses[rowIndex] = mean;
        objectiveWeight = FitWeightFactor(faultCount);
        const bool assumedEndpointRow =
            (fit.hasEndpointAnchor && fit.endpointAnchorAssumed && faultCount == fit.endpointFaultCount);
        if (assumedEndpointRow) {
          weights[rowIndex] = maxObservedFiniteWeight;
        } else {
          weights[rowIndex] = std::sqrt(objectiveWeight / std::max(variance, FitVarianceFloor));
        }
      }
      fit.fittedFaultCounts.push_back(faultCount);
      fit.observedFidelities.push_back(responses[rowIndex]);
      fit.squaredResidualWeights.push_back(weights[rowIndex] * weights[rowIndex]);
      fit.informationWeights.push_back(
          (fit.endpointAnchorAssumed && faultCount == fit.endpointFaultCount) ? 0.0 : weights[rowIndex] * weights[rowIndex]);
      rowIndex++;
    }

    alglib::real_1d_array initialCoeffs = "[0.0, 1.0, 1.0]";
    alglib::real_1d_array coeffs = initialCoeffs;
    double asymptotePair[2] = {asymptoteTop, fit.asymptoteBottom};
    alglib::real_1d_array lower = "[0.0, 1e-6, 1.0]";
    alglib::real_1d_array upper = "[+inf, +inf, +inf]";
    double bestObjective = std::numeric_limits<double>::infinity();
    // High-confidence plateau rows can trap a shallow start at a collapsed transition.
    // Compare two generic starts using the same objective, bounds, and endpoint policy.
    for (const double initialSteepness : {1.0, 2.0}) {
      initialCoeffs[2] = initialSteepness;
      alglib::lsfitstate state;
      alglib::lsfitcreatewf(predictors, responses, weights, initialCoeffs, 1e-4, state);
      alglib::lsfitsetbc(state, lower, upper);
      alglib::lsfitsetcond(state, 1e-8, 0);
      alglib::lsfitfit(state, LogisticFixedAsymptotes, nullptr, asymptotePair);
      alglib::lsfitreport report;
      alglib::real_1d_array candidate;
      alglib::lsfitresults(state, candidate, report);
      if (report.wrmserror < bestObjective) {
        bestObjective = report.wrmserror;
        coeffs = candidate;
        fit.report = report;
      }
    }
    fit.shiftB = std::max(coeffs[0], 0.0);
    fit.scaleC = std::max(coeffs[1], 1e-6);
    fit.steepnessG = coeffs[2];
    fit.succeeded = true;
    return fit;
  };

  LogisticFitResult predictorFit = FitUnconstrained(faultData, resolvedEndpoint);

  const double targetOrder = (correctableFaultCount ? static_cast<double>(*correctableFaultCount + 1U) : 0.0);
  const double scalingExponent = faultScalingExponent;
  if (!std::isfinite(scalingExponent) || scalingExponent < 0.0) {
    throw std::runtime_error("Experiment::ModelData: invalid fault scaling exponent");
  }
  const double firstUncorrectableFaultCount = idealFaultCount + 1.0;
  const double availableSuppressionOrder = scalingExponent * firstUncorrectableFaultCount;
  const double projectedOrderDeficit = std::max(0.0, targetOrder - availableSuppressionOrder);
  constexpr double projectedOrderDeficitTolerance = 1e-3;
  const bool applySharedBounds =
      (predictorFit.succeeded && (targetOrder > 0) && (scalingExponent > 0.0) &&
       (std::abs(asymptoteTop - predictorFit.asymptoteBottom) > std::numeric_limits<double>::epsilon()) &&
       (projectedOrderDeficit > projectedOrderDeficitTolerance));

  BoundedLogisticFitContext boundedContext;
  double minimumShiftB = 0.0;
  double maximumShiftB = std::numeric_limits<double>::infinity();
  constexpr double minimumScaleC = 1e-6;
  double minimumSteepnessG = 1.0;
  double maximumSteepnessG = std::numeric_limits<double>::infinity();
  double minimumScaleFactor = 0.0;
  if (applySharedBounds) {
    // One shared calibration; activation and scaling depend only on correction metadata.
    constexpr double slopeScale = 6.0;
    constexpr double exponentOffset = 0.9;
    constexpr double shiftBoundaryMargin = 1e-3;
    minimumShiftB = GetMinimumFitShift(correctableFaultCount, scalingExponent);
    const double firstDamagingFaultCount = firstUncorrectableFaultCount + minimumShiftB;
    maximumShiftB = minimumShiftB + 1.0 - shiftBoundaryMargin;
    minimumSteepnessG = targetOrder + exponentOffset;
    maximumSteepnessG = targetOrder + 1.0;
    minimumScaleFactor = slopeScale * (firstDamagingFaultCount - 1.0);
  }
  constexpr double normalizedConstraintTarget = 1.0;
  constexpr double normalizedConstraintTolerance = 1e-4;

  const auto ApplySharedBounds = [&](LogisticFitResult& fit, BoundedLogisticFitContext& boundedContext) {
    if (!applySharedBounds) {
      return;
    }
    boundedContext.faultCounts = fit.fittedFaultCounts;
    boundedContext.observedFidelities = fit.observedFidelities;
    boundedContext.squaredResidualWeights = fit.squaredResidualWeights;
    boundedContext.idealFaultCount = idealFaultCount;
    boundedContext.endpointFaultCount = fit.endpointFaultCount;
    boundedContext.asymptoteTop = asymptoteTop;
    boundedContext.asymptoteBottom = fit.asymptoteBottom;
    boundedContext.minimumScaleFactor = minimumScaleFactor;
    boundedContext.enforceEndpoint = fit.hasEndpointAnchor;

    alglib::real_1d_array parameters;
    parameters.setlength(3);

    parameters[0] = std::clamp(fit.shiftB, minimumShiftB, maximumShiftB);
    parameters[2] = std::clamp(fit.steepnessG, minimumSteepnessG, maximumSteepnessG);
    parameters[1] =
        std::max({minimumScaleC, fit.scaleC, minimumScaleFactor * LogisticPeakSlope(parameters[2])});

    alglib::real_1d_array lowerBounds = "[0.0, 1e-6, 1.0]";
    alglib::real_1d_array upperBounds = "[+inf, +inf, +inf]";
    lowerBounds[0] = minimumShiftB;
    lowerBounds[1] = minimumScaleC;
    lowerBounds[2] = minimumSteepnessG;
    upperBounds[0] = maximumShiftB;
    upperBounds[2] = maximumSteepnessG;

    alglib::real_1d_array parameterScales;
    parameterScales.setlength(3);
    parameterScales[0] = std::max(1.0, maximumShiftB);
    parameterScales[1] = std::max(1.0, fit.scaleC);
    parameterScales[2] = std::max(1.0, static_cast<double>(targetOrder));

    alglib::real_1d_array nonlinearLowerBounds = "[-inf, -inf]";
    alglib::real_1d_array nonlinearUpperBounds = "[1.0, +inf]";
    nonlinearUpperBounds[1] = normalizedConstraintTarget;
    alglib::minnlcstate state;
    alglib::minnlcreport report;
    try {
      alglib::minnlccreate(parameters, state);
      alglib::minnlcsetbc(state, lowerBounds, upperBounds);
      alglib::minnlcsetscale(state, parameterScales);
      alglib::minnlcsetnlc2(state, nonlinearLowerBounds, nonlinearUpperBounds);
      alglib::minnlcsetalgosqp(state);
      alglib::minnlcsetcond(state, 1e-8, 0);
      alglib::minnlcoptimize(state, BoundedLogisticJacobian, nullptr, &boundedContext);
      alglib::minnlcresults(state, parameters, report);
    } catch (const alglib::ap_error& error) {
      throw std::runtime_error("Experiment::ModelData: bounded logistic optimization failed: " + error.msg);
    }

    if (report.terminationtype <= 0) {
      throw std::runtime_error("Experiment::ModelData: bounded logistic optimization failed");
    }

    alglib::real_1d_array objectiveValues;
    objectiveValues.setlength(3);
    BoundedLogisticObjective(parameters, objectiveValues, &boundedContext);
    if (!std::isfinite(objectiveValues[0]) || !std::isfinite(objectiveValues[1]) ||
        !std::isfinite(objectiveValues[2]) || (objectiveValues[1] > 1.0 + normalizedConstraintTolerance) ||
        (objectiveValues[2] > 1.0 + normalizedConstraintTolerance)) {
      std::ostringstream message;
      message << "Experiment::ModelData: bounded logistic fit violates its constraints"
              << " (normalized minimum scale=" << objectiveValues[1]
              << ", allowed<=1; normalized endpoint excess=" << objectiveValues[2]
              << ", allowed<=1; target order=" << targetOrder << ", endpoint k=" << fit.endpointFaultCount
              << ", B=" << parameters[0] << ", bounds=[" << minimumShiftB << ',' << maximumShiftB
              << "]; C=" << parameters[1] << ", minimum=" << minimumScaleC << "; G=" << parameters[2] << ", bounds=["
              << minimumSteepnessG << ',' << maximumSteepnessG << "]; termination=" << report.terminationtype << ')';
      throw std::runtime_error(message.str());
    }

    fit.shiftB = parameters[0];
    fit.scaleC = parameters[1];
    fit.steepnessG = parameters[2];
  };
  ApplySharedBounds(predictorFit, boundedContext);

  boundedContext.faultCounts = predictorFit.fittedFaultCounts;
  boundedContext.observedFidelities = predictorFit.observedFidelities;
  boundedContext.squaredResidualWeights = predictorFit.squaredResidualWeights;
  boundedContext.idealFaultCount = idealFaultCount;
  boundedContext.asymptoteTop = asymptoteTop;
  boundedContext.asymptoteBottom = predictorFit.asymptoteBottom;
  boundedContext.lowerBounds = Eigen::Vector3d(minimumShiftB, minimumScaleC, minimumSteepnessG);
  boundedContext.upperBounds = Eigen::Vector3d(maximumShiftB, std::numeric_limits<double>::infinity(), maximumSteepnessG);
  predictorFit.context = std::move(boundedContext);
  predictorFit.information = GetFitInformation(predictorFit, predictorFit.informativeStrata);
  predictorFit.covarianceAvailable = InvertInformationMatrix(predictorFit.information, predictorFit.covariance);
  return predictorFit;
}


FidelityPredictor GetLogisticFidelityPredictor(const FidelityFitRequest& request) {
  const auto& faultData = request.faultData;
  const double confidenceLevel = request.confidenceLevel;
  const auto& circuitConfig = request.description;
  const std::string decoderIdentifier;
  const auto& faultCounts = request.faultCounts;
  const LogisticFitResult predictorFit = FitLogisticModel(request);
  const auto& boundedContext = predictorFit.context;
  const std::size_t idealFaultCount = boundedContext.idealFaultCount;
  const double asymptoteTop = boundedContext.asymptoteTop;
  std::ostringstream fitDescription;
  fitDescription << circuitConfig << " / " << decoderIdentifier
                 << "; ideal prefix=" << idealFaultCount
                 << "; effective onset=" << idealFaultCount + boundedContext.lowerBounds[0]
                 << "; informative strata=" << predictorFit.informativeStrata
                 << "; regularized covariance available=" << predictorFit.covarianceAvailable;

  std::vector<std::tuple<double, double>> parameterCIs(3);
  if (predictorFit.succeeded && predictorFit.covarianceAvailable) {
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    parameterCIs[0] = {predictorFit.shiftB, zScore * std::sqrt(std::max(0.0, predictorFit.covariance(0, 0)))};
    parameterCIs[1] = {predictorFit.scaleC, zScore * std::sqrt(std::max(0.0, predictorFit.covariance(1, 1)))};
    parameterCIs[2] = {predictorFit.steepnessG, zScore * std::sqrt(std::max(0.0, predictorFit.covariance(2, 2)))};
  }

  const auto EvaluateLogistic = [asymptoteTop, idealFaultCount](
                                    const std::size_t faultCount,
                                    const double asymptoteBottom,
                                    const double sampledB,
                                    const double sampledC,
                                    const double sampledG) {
    if (faultCount <= idealFaultCount) {
      return std::clamp(asymptoteTop, 0.0, 1.0);
    }
    return EvaluateFixedAsymptoteLogistic(
        faultCount - idealFaultCount, asymptoteTop, asymptoteBottom, sampledB, sampledC, sampledG);
  };

  const double predictorAsymptoteBottom = predictorFit.asymptoteBottom;
  const double predictorShiftB = predictorFit.shiftB;
  const double predictorScaleC = predictorFit.scaleC;
  const double predictorSteepnessG = predictorFit.steepnessG;
  const auto EvaluateNominalFit = [EvaluateLogistic,
                                   asymptoteTop,
                                   idealFaultCount,
                                   predictorAsymptoteBottom,
                                   predictorShiftB,
                                   predictorScaleC,
                                   predictorSteepnessG](const std::size_t faultCount) {
    if (faultCount <= idealFaultCount) {
      return std::clamp(asymptoteTop, 0.0, 1.0);
    }
    return std::clamp(
        EvaluateLogistic(faultCount, predictorAsymptoteBottom, predictorShiftB, predictorScaleC, predictorSteepnessG),
        0.0,
        1.0);
  };

  constexpr std::size_t sampleCount = ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT;
  const std::size_t faultCountSize = faultCounts.size();
  std::vector<std::vector<double>> fitSamplesByFaultIndex(faultCountSize);
  bool fitSamplesAvailable = false;
  if (!faultCounts.empty()) {
    const LogisticFitResult& fitForSeries = predictorFit;
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const auto CovarianceDiagonalIsValid = [&fitForSeries]() {
      if (!fitForSeries.succeeded || !fitForSeries.covarianceAvailable ||
          !std::isfinite(fitForSeries.shiftB) || !std::isfinite(fitForSeries.scaleC) ||
          !std::isfinite(fitForSeries.steepnessG)) {
        return false;
      }
      for (Eigen::Index i = 0; i < 3; ++i) {
        if (!std::isfinite(fitForSeries.covariance(i, i)) || fitForSeries.covariance(i, i) < 0.0) {
          return false;
        }
      }
      return true;
    }();

    const bool bootstrapEndpoint =
        (fitForSeries.succeeded && !fitForSeries.endpointAnchorAssumed && fitForSeries.endpointVariance > 0.0);
    if (!fitForSeries.covarianceAvailable && std::abs(asymptoteTop - fitForSeries.asymptoteBottom) > 1e-12) {
      throw std::runtime_error("Experiment::ModelData: invalid fit information for " + fitDescription.str());
    }
    if (bootstrapEndpoint) {
      std::random_device randomDevice;
      std::mt19937 rng(randomDevice());
      std::normal_distribution<double> normalDist(0.0, 1.0);
      std::array<std::vector<double>, 3> parameterSamples;
      constexpr std::size_t maxSampleAttempts = sampleCount * 100;

      ////////////////////////////////////////////////////////////
      /// @brief Draw one bootstrap dataset from the serial random stream.
      ////////////////////////////////////////////////////////////
      const auto PrepareSample = [&]() {
        auto sampledFaultData = faultData;
        for (auto& [faultCount, stats] : sampledFaultData) {
          auto& [mean, variance] = stats;
          if (faultCount > idealFaultCount && std::isfinite(mean) && mean >= 0.0 && mean <= 1.0 &&
              std::isfinite(variance) && variance > 0.0) {
            mean = std::clamp(mean + std::sqrt(variance) * normalDist(rng), 0.0, 1.0);
          }
        }
        return sampledFaultData;
      };

      ////////////////////////////////////////////////////////////
      /// @brief Fits one owned dataset with private solver state and the same shared bounds.
      ////////////////////////////////////////////////////////////
      const auto FitSample =
          [&](std::map<std::size_t, std::tuple<double, double>> sampledFaultData) -> std::optional<LogisticFitResult> {
        LogisticFitResult sampledFit;
        try {
          auto sampledRequest = request;
          sampledRequest.faultData = std::move(sampledFaultData);
          sampledFit = FitLogisticModel(sampledRequest, true);
        } catch (const alglib::ap_error&) {
          return std::nullopt;
        } catch (const std::runtime_error&) {
          return std::nullopt;
        }
        if (!sampledFit.succeeded || sampledFit.report.terminationtype <= 0 || !std::isfinite(sampledFit.shiftB) ||
            !std::isfinite(sampledFit.scaleC) || !std::isfinite(sampledFit.steepnessG)) {
          return std::nullopt;
        }
        return sampledFit;
      };

      ////////////////////////////////////////////////////////////
      /// @brief Append a successful fit in attempt order, preserving cross-grid sample pairing.
      ////////////////////////////////////////////////////////////
      const auto AcceptSample = [&](LogisticFitResult sampledFit) {
        for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
          fitSamplesByFaultIndex[faultIndex].push_back(EvaluateLogistic(
              faultCounts[faultIndex],
              sampledFit.asymptoteBottom,
              sampledFit.shiftB,
              sampledFit.scaleC,
              sampledFit.steepnessG));
        }
        parameterSamples[0].push_back(sampledFit.shiftB);
        parameterSamples[1].push_back(sampledFit.scaleC);
        parameterSamples[2].push_back(sampledFit.steepnessG);
      };
      const std::size_t acceptedSampleCount =
          CollectBootstrapSamples(sampleCount, maxSampleAttempts, PrepareSample, FitSample, AcceptSample);
      if (acceptedSampleCount != sampleCount) {
        throw std::runtime_error("Experiment::ModelData: insufficient valid endpoint bootstrap refits.");
      }
      const std::array<double, 3> nominalParameters = {
          fitForSeries.shiftB, fitForSeries.scaleC, fitForSeries.steepnessG};
      for (std::size_t index = 0; index < parameterSamples.size(); ++index) {
        const double mean =
            std::accumulate(parameterSamples[index].begin(), parameterSamples[index].end(), 0.0) / sampleCount;
        double variance = 0.0;
        for (const double value : parameterSamples[index]) {
          variance += (value - mean) * (value - mean);
        }
        parameterCIs[index] = {nominalParameters[index], zScore * std::sqrt(variance / (sampleCount - 1))};
      }
      fitSamplesAvailable = true;
    } else if (CovarianceDiagonalIsValid) {
      for (auto& samples : fitSamplesByFaultIndex) {
        samples.reserve(sampleCount);
      }

      std::random_device randomDevice;
      std::mt19937 rng(randomDevice());
      const auto acceptedParameters = [&]() {
        try {
          return SampleConstrainedFitParameters(
              Eigen::Vector3d(fitForSeries.shiftB, fitForSeries.scaleC, fitForSeries.steepnessG),
              fitForSeries.covariance, boundedContext, sampleCount, rng);
        } catch (const std::runtime_error& error) {
          throw std::runtime_error("Experiment::ModelData: " + fitDescription.str() + "; " + error.what());
        }
      }();
      for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
        for (const auto& [sampledB, sampledC, sampledG] : acceptedParameters) {
          fitSamplesByFaultIndex[faultIndex].push_back(EvaluateLogistic(
              faultCounts[faultIndex], fitForSeries.asymptoteBottom, sampledB, sampledC, sampledG));
        }
      }
      fitSamplesAvailable = true;
    }
    if (!fitSamplesAvailable && std::abs(asymptoteTop - fitForSeries.asymptoteBottom) > 1e-12) {
      std::ostringstream message;
      message << "Experiment::ModelData: unavailable shape uncertainty for " << circuitConfig
              << " / " << decoderIdentifier << "; ideal prefix=" << idealFaultCount
              << ", informative strata=" << fitForSeries.informativeStrata
              << ", covariance available=" << fitForSeries.covarianceAvailable;
      throw std::runtime_error(message.str());
    }

  }
  auto grid = std::make_shared<std::vector<std::vector<double>>>(std::move(fitSamplesByFaultIndex));
  auto indices = std::make_shared<std::map<std::size_t, std::size_t>>();
  for (std::size_t i = 0; i < faultCounts.size(); ++i) indices->emplace(faultCounts[i], i);
  FidelityPredictor result;
  result.mean = EvaluateNominalFit;
  result.sampleCount = fitSamplesAvailable ? sampleCount : 0;
  result.sample = [grid, indices, nominal = result.mean](std::size_t k, std::size_t draw) {
    if (grid->empty() || grid->at(indices->at(k)).empty()) return nominal(k);
    return grid->at(indices->at(k)).at(draw);
  };
  result.parameterCIs = std::move(parameterCIs);
  return result;
}
