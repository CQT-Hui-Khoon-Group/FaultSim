////////////////////////////////////////////////////////////
/// @file FidelityFitting.hpp
/// @brief Encoding-selected conditional-fidelity models and uncertainty draws.
///
/// Shares estimator-observation fitting without coupling numerical models to
/// experiment ownership. None/CliNR use a zero-tail stretched exponential;
/// Steane/surface/repetition retain the constrained logistic procedure. FourTwoTwo
/// uses a protected robust decay with bounded likelihood/penalty quadrature.
/// Draw indices remain paired across k for subsequent probability projection.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FIDELITY_FITTING_HPP
#define FIDELITY_FITTING_HPP

#include <Eigen/Core>
#include <alglib/ap.h>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Existing logistic optimizer result, defined in ExperimentHelpers.hpp.
////////////////////////////////////////////////////////////
struct LogisticFitResult;

////////////////////////////////////////////////////////////
/// @brief Inputs for one constituent's estimator fit; never a composite observation set.
///
/// Separates observed statistics from structural assumptions and the requested
/// evaluation grid. Encoding dispatch selects the model without changing these observations.
////////////////////////////////////////////////////////////
struct FidelityFitRequest {
    ////////////////////////////////////////////////////////////
    /// @brief Estimator means and variances by observed fault count.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, std::tuple<double, double>> faultData;

    ////////////////////////////////////////////////////////////
    /// @brief Existing objective weights before inverse-variance scaling.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::size_t, double>> faultCountFitWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Grid evaluated by paired uncertainty draws; empty requests nominal predictions only.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> faultCounts;

    ////////////////////////////////////////////////////////////
    /// @brief Two-sided confidence percentage.
    ////////////////////////////////////////////////////////////
    double confidenceLevel = 99.0;

    ////////////////////////////////////////////////////////////
    /// @brief Endpoint precision tolerance for the logistic model.
    ////////////////////////////////////////////////////////////
    double convergenceThreshold = 0.1;

    ////////////////////////////////////////////////////////////
    /// @brief Fault-probability scaling used by correction-code bounds.
    ////////////////////////////////////////////////////////////
    double faultScalingExponent = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Unconditional E[K]/Kmax for the protected model, before acceptance conditioning.
    ///
    /// Required by protected fitting; absent metadata is an error, not zero noise.
    /// Other models ignore it. Kmax is the circuit's full fault-location count.
    ////////////////////////////////////////////////////////////
    std::optional<double> meanFaultProbability;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal constituent fidelity at k=0.
    ////////////////////////////////////////////////////////////
    double idealFidelity = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Noise-aware correction guarantee; absent without a guarantee.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> correctableFaultCount;

    ////////////////////////////////////////////////////////////
    /// @brief Endpoint count and whether it is explicitly selected.
    ////////////////////////////////////////////////////////////
    std::pair<std::size_t, bool> explicitEndpointFaultCount = {};

    ////////////////////////////////////////////////////////////
    /// @brief Marks a verified undefined endpoint observation for the encoding's 0.5 policy.
    ///
    /// Requires an explicit endpoint count. False leaves selection to the observed
    /// endpoint's precision. None/CliNR ignore this assumption; protected fitting
    /// uses a 0.5 asymptote without inserting a synthetic observation.
    ////////////////////////////////////////////////////////////
    bool assumeEndpoint = false;

    ////////////////////////////////////////////////////////////
    /// @brief Constituent and decoder identity for diagnostics.
    ////////////////////////////////////////////////////////////
    std::string description;
};

////////////////////////////////////////////////////////////
/// @brief Owned predictor callbacks with jointly paired parameter uncertainty.
///
/// Captured fit state outlives the request. A common draw index identifies the same
/// parameter realization at each requested fault count, preserving cross-k dependence.
////////////////////////////////////////////////////////////
struct FidelityPredictor {
    ////////////////////////////////////////////////////////////
    /// @brief Nominal fidelity at an integer fault count.
    ////////////////////////////////////////////////////////////
    std::function<double(std::size_t)> mean;

    ////////////////////////////////////////////////////////////
    /// @brief Fidelity at k for a common draw index; callbacks own their state.
    ///
    /// Call only when sampleCount is positive, with draw below sampleCount and k
    /// in the requested evaluation grid. Logistic samples are stored on that grid.
    ////////////////////////////////////////////////////////////
    std::function<double(std::size_t, std::size_t)> sample;

    ////////////////////////////////////////////////////////////
    /// @brief Number of paired draws; zero for deterministic curves or nominal-only requests.
    ////////////////////////////////////////////////////////////
    std::size_t sampleCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Nominal parameter values and confidence half-widths in model order.
    ///
    /// Logistic order is B, C, G; stretched-exponential order is a, beta with
    /// a = -beta*log(tau). Protected order is log(lambda), beta. Half-widths
    /// are not transformed back to scale units.
    ////////////////////////////////////////////////////////////
    std::vector<std::tuple<double, double>> parameterCIs;
};

////////////////////////////////////////////////////////////
/// @brief Fits the existing logistic shape without changing its endpoint or physical constraints.
///
/// @param request Constituent observations, structural metadata and uncertainty grid.
/// @return Owned nominal and paired-sample predictors.
////////////////////////////////////////////////////////////
FidelityPredictor GetLogisticFidelityPredictor(const FidelityFitRequest& request);

////////////////////////////////////////////////////////////
/// @brief Numerical state for the protected robust model, independent of noise identifiers.
///
/// Observations retain their estimator means and variances. Objective weights affect
/// fitting influence only; subsequent logical projection still uses P(k|A) unchanged.
////////////////////////////////////////////////////////////
struct ProtectedFidelityFitContext {
    ////////////////////////////////////////////////////////////
    /// @brief Faults harmless conditional on acceptance, not the advertised code distance.
    ////////////////////////////////////////////////////////////
    std::size_t protectedFaultCount = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Positive weak-noise exponent in E[K] proportional to physical infidelity^alpha.
    ////////////////////////////////////////////////////////////
    double scalingExponent = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Mean unconditional fault probability per circuit fault location.
    ////////////////////////////////////////////////////////////
    double meanFaultProbability = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal observable fidelity retained throughout the protected prefix.
    ////////////////////////////////////////////////////////////
    double idealFidelity = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Supported zero endpoint, otherwise the common 0.5 asymptote.
    ////////////////////////////////////////////////////////////
    double asymptote = 0.5;

    ////////////////////////////////////////////////////////////
    /// @brief Shared log-scale penalty center derived from protection and scaling.
    ////////////////////////////////////////////////////////////
    double logScaleCenter = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Observed k, estimator mean, standard error and mixed objective weight.
    ///
    /// The standard error uses the numerical variance floor; stored statistics
    /// are unchanged, including zero empirical variance and out-of-range means.
    ////////////////////////////////////////////////////////////
    std::vector<std::tuple<double, double, double, double>> observations;
};

////////////////////////////////////////////////////////////
/// @brief Evaluates a protected stretched decay with density-dependent weak-noise suppression.
///
/// @param k Nonnegative fault count.
/// @param logScale Finite log(lambda), with lambda the positive transition scale.
/// @param beta Positive stretch exponent.
/// @param context Protection, density, scaling and asymptote metadata.
/// @return Conditional fidelity, exactly ideal at zero density or within the protected prefix.
/// @throws std::invalid_argument If model inputs are invalid.
////////////////////////////////////////////////////////////
double EvaluateProtectedFidelity(double k, double logScale, double beta, const ProtectedFidelityFitContext& context);

////////////////////////////////////////////////////////////
/// @brief Supplies Student-t-shaped observation residuals and two shared parameter penalties.
///
/// @param parameters Log-scale and stretch exponent.
/// @param residuals Preallocated observation-count plus two residuals.
/// @param context Pointer to ProtectedFidelityFitContext owned by the calling fit.
////////////////////////////////////////////////////////////
void ProtectedFidelityCallback(const alglib::real_1d_array& parameters, alglib::real_1d_array& residuals, void* context);

////////////////////////////////////////////////////////////
/// @brief Integrates the bounded two-parameter likelihood and penalties into paired draws.
///
/// Uses deterministic area-weighted quadrature, not a Gaussian covariance approximation.
/// A global grid plus mode-centered nonuniform cells resolve narrow and broad regions.
/// The caller checks refinement before exporting model-conditional uncertainty bands.
///
/// @param context Observations and fixed physical metadata.
/// @param mode Nominal bounded log-scale and shape parameters.
/// @param resolution Number of intervals per axis in each global and mode-centered grid.
/// @return Equally weighted paired parameter draws in log-scale, beta order.
////////////////////////////////////////////////////////////
std::vector<Eigen::Vector2d> GetProtectedFidelityParameterSamples(
    const ProtectedFidelityFitContext& context, const Eigen::Vector2d& mode, std::size_t resolution);

////////////////////////////////////////////////////////////
/// @brief Fits protected conditional fidelity with common robust constraints and paired uncertainty.
///
/// Constants and rules are shared across channels. This effective model is not a
/// direct-backend inverse reconstruction and does not guarantee accuracy for every noise.
///
/// @param request Estimator observations, conditional objective weights and raw density metadata.
/// @param protectedFaultCount Circuit faults harmless conditional on acceptance.
/// @return Owned nominal predictor and jointly paired uncertainty draws.
/// @throws std::runtime_error If optimization or quadrature refinement fails.
/// @throws std::invalid_argument If required metadata or observation inputs are invalid.
////////////////////////////////////////////////////////////
FidelityPredictor GetProtectedFidelityPredictor(const FidelityFitRequest& request, std::size_t protectedFaultCount);

////////////////////////////////////////////////////////////
/// @brief Fits a zero-tail stretched exponential to the configured estimator observations.
///
/// Fits a = -beta*log(tau) and beta, so nearly flat observations do not send
/// the optimizer's scale toward infinity. This is the same zero-tail model.
///
/// @param request Constituent observations; endpoint assumptions do not create synthetic rows.
/// @return Owned predictors with log-rate/shape parameter uncertainty.
////////////////////////////////////////////////////////////
FidelityPredictor GetStretchedExponentialFidelityPredictor(const FidelityFitRequest& request);

////////////////////////////////////////////////////////////
/// @brief Fits the nominal logistic parameters used by prediction and endpoint bootstrap.
///
/// @param request One constituent's observations and structural metadata.
/// @param resolvedEndpoint Optional endpoint decision retained by bootstrap refits.
/// @return Existing logistic fit, constraints and information matrix.
////////////////////////////////////////////////////////////
LogisticFitResult FitLogisticModel(const FidelityFitRequest& request, std::optional<bool> resolvedEndpoint = std::nullopt);

////////////////////////////////////////////////////////////
/// @brief Evaluates the zero-tail model stably, including k=0.
///
/// @param k Fault count.
/// @param ideal Ideal fidelity.
/// @param logRate Finite log rate a = -beta*log(tau), with tau the positive scale.
/// @param beta Strictly positive shape exponent.
/// @return Conditional fidelity.
////////////////////////////////////////////////////////////
double EvaluateStretchedExponential(double k, double ideal, double logRate, double beta);

////////////////////////////////////////////////////////////
/// @brief Gets analytic sensitivity to log rate and shape.
///
/// @param k Fault count.
/// @param ideal Ideal fidelity.
/// @param logRate Finite log rate a = -beta*log(tau).
/// @param beta Strictly positive shape exponent.
/// @return Two-parameter gradient; zero at k=0.
////////////////////////////////////////////////////////////
Eigen::Vector2d GetStretchedExponentialGradient(double k, double ideal, double logRate, double beta);

////////////////////////////////////////////////////////////
/// @brief Adapts the stretched exponential to the bounded least-squares solver.
///
/// @param coeffs Parameters in log-rate/shape order.
/// @param abscissa One fault-count coordinate.
/// @param ordinate Output fidelity.
/// @param context Pointer to the ideal fidelity.
////////////////////////////////////////////////////////////
void StretchedExponentialCallback(const alglib::real_1d_array& coeffs, const alglib::real_1d_array& abscissa, double& ordinate, void* context);

#endif
