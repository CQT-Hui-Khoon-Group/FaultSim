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

#include <Eigen/Dense>
#include <alglib/interpolation.h>
#include <algorithm>
#include <array>
#include <exception>
#include <execution>
#include <limits>
#include <numeric>
#include <random>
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
/// @brief Numerical variance floor used only for observed-row fit and information weights.
///
/// Empirical variances and plotted observation intervals remain unchanged. Assumed
/// endpoints anchor the objective separately and contribute no empirical information.
////////////////////////////////////////////////////////////
inline constexpr double FitVarianceFloor = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Evaluates the fixed-asymptote logistic fault-count model.
///
/// @param shiftedFaultCount Fault count after subtracting the ideal low-fault region.
/// @param asymptoteTop Ideal small-fault fidelity.
/// @param asymptoteBottom Canonical large-fault fidelity.
/// @param shiftB Additional low-fault shoulder length.
/// @param scaleC Positive transition scale.
/// @param steepnessG Positive transition steepness.
/// @return Logical fidelity clamped to `[0, 1]`.
////////////////////////////////////////////////////////////
double EvaluateFixedAsymptoteLogistic(
    double shiftedFaultCount,
    double asymptoteTop,
    double asymptoteBottom,
    double shiftB,
    double scaleC,
    double steepnessG);

////////////////////////////////////////////////////////////
/// @brief Estimates how expected fault count scales with channel infidelity.
///
/// Uses valid positive physical points with weights exp(-E[K]). Zero physical points
/// and zero expected counts are excluded. Positive-point distributions must sum to
/// one within 1e-8; they are not renormalized. This is fitting metadata only;
/// sharing the exponent does not share constituent observations.
///
/// @param projectedFaultDistributions Physical infidelities paired with complete P(k) distributions.
/// @return Weighted positive log-log exponent, or zero when the data do not establish one.
/// @throws std::runtime_error If a positive-point distribution is invalid or a physical
///         value is negative or nonfinite.
////////////////////////////////////////////////////////////
double GetFaultProbabilityScalingExponent(
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& projectedFaultDistributions);

////////////////////////////////////////////////////////////
/// @brief Returns the maximum slope of a unit-scale normalized logistic transition.
///
/// The maximum normalized slope at scale C is h(G) / C.
///
/// @param steepness Finite logistic exponent G, strictly greater than one.
/// @return Positive peak-slope factor h(G).
/// @throws std::runtime_error When steepness is outside the supported domain.
////////////////////////////////////////////////////////////
double LogisticPeakSlope(double steepness);

////////////////////////////////////////////////////////////
/// @struct BoundedLogisticFitContext
/// @brief Inputs used by the shared bounded logistic optimizer.
///
/// Stores one constituent's observed rows, asymptotes, and the coupled width
/// and endpoint constraints. Each fit and bootstrap refit owns its context;
/// no direct-simulation reference or another constituent's data enters the objective.
////////////////////////////////////////////////////////////
struct BoundedLogisticFitContext {
    ////////////////////////////////////////////////////////////
    /// @brief Fault counts corresponding to the observed fidelity rows.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> faultCounts;

    ////////////////////////////////////////////////////////////
    /// @brief Observed logical fidelities corresponding to `faultCounts`.
    ////////////////////////////////////////////////////////////
    std::vector<double> observedFidelities;

    ////////////////////////////////////////////////////////////
    /// @brief Squares of the ALGLIB residual weights used by stage one.
    ///
    /// These include inverse-variance weighting for observed rows and the
    /// existing bounded weight for an assumed endpoint.
    ////////////////////////////////////////////////////////////
    std::vector<double> squaredResidualWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Correctable-fault prefix removed before evaluating the logistic shape.
    ///
    /// The shift B can extend the ideal region beyond this prefix. Adaptive eligibility
    /// uses this prefix plus the structural lower bound of B; the fitted value of B has no effect.
    ////////////////////////////////////////////////////////////
    std::size_t idealFaultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive fault-count endpoint used by the asymptote constraint.
    ////////////////////////////////////////////////////////////
    std::size_t endpointFaultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal logical fidelity at small fault count.
    ////////////////////////////////////////////////////////////
    double asymptoteTop = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Logical fidelity approached at large fault count, supplied by endpoint selection.
    ////////////////////////////////////////////////////////////
    double asymptoteBottom = 0.5;

    ////////////////////////////////////////////////////////////
    /// @brief Multiplier of LogisticPeakSlope(G) in the minimum allowed scale C.
    ///
    /// Set to lambda * (m - 1) when shared bounds apply; zero disables this
    /// constraint. Calibration constants are shared across channels and codes.
    ////////////////////////////////////////////////////////////
    double minimumScaleFactor = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum normalized transition amplitude allowed at the endpoint.
    ///
    /// Normalizes the remaining distance to asymptoteBottom by the full transition
    /// amplitude. This constrains the smooth tail; it does not pin its value exactly.
    ////////////////////////////////////////////////////////////
    double endpointExcessLimit = 1e-3;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the endpoint constraint should be evaluated.
    ////////////////////////////////////////////////////////////
    bool enforceEndpoint = false;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive physical lower bounds for B, C, and G.
    ////////////////////////////////////////////////////////////
    Eigen::Vector3d lowerBounds = Eigen::Vector3d(0.0, 1e-6, 1.0);

    ////////////////////////////////////////////////////////////
    /// @brief Physical upper bounds; infinity denotes an inactive bound.
    ////////////////////////////////////////////////////////////
    Eigen::Vector3d upperBounds = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());

    ////////////////////////////////////////////////////////////
    /// @brief Gets the feasible interval for one coordinate conditional on the others.
    ///
    /// Includes coupled minimum-width and endpoint-tail constraints. A bracketed
    /// monotone solve handles the steepness restriction; bounds are never relaxed.
    ///
    /// @param parameter Coordinate index in B, C, G order.
    /// @param parameters Current feasible joint shape parameters.
    /// @return Inclusive lower and upper conditional bounds.
    /// @throws std::runtime_error For empty intervals or invalid parameters.
    ////////////////////////////////////////////////////////////
    std::pair<double, double> GetConditionalParameterBounds(
        std::size_t parameter, const Eigen::Vector3d& parameters) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the objective and constraints, optionally with their shape derivatives.
    ///
    /// @param parameters Logistic parameters `{B, C, G}`.
    /// @param values Three objective/constraint values, in callback order.
    /// @param jacobian Optional three-by-three output matrix, with parameters in columns.
    /// @throws std::runtime_error For invalid parameters, inconsistent fit inputs,
    ///         or nonfinite derivatives.
    ////////////////////////////////////////////////////////////
    void Evaluate(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        alglib::real_2d_array* jacobian) const;

    // Grants access to constituent fit inputs; the callback is documented below.
    friend void BoundedLogisticObjective(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        void* context);

    // Grants access to constituent derivatives; the callback is documented below.
    friend void BoundedLogisticJacobian(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        alglib::real_2d_array& jacobian,
        void* context);
};

////////////////////////////////////////////////////////////
/// @brief Fitted shape, endpoint statistics, and weighted observations for one logistic curve.
///
/// Keeps nominal fit success separate from covariance availability. Source rows can
/// constrain the nominal curve without supplying independent stochastic information;
/// an assumed endpoint anchors the curve but does not count as measured information.
////////////////////////////////////////////////////////////
struct LogisticFitResult {
    ////////////////////////////////////////////////////////////
    /// @brief Right fidelity asymptote, set from the resolved or assumed endpoint.
    ////////////////////////////////////////////////////////////
    double asymptoteBottom = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Fitted shift parameter of the logistic curve.
    ////////////////////////////////////////////////////////////
    double shiftB = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Fitted positive scale parameter.
    ////////////////////////////////////////////////////////////
    double scaleC = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Fitted positive steepness parameter.
    ////////////////////////////////////////////////////////////
    double steepnessG = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a right-endpoint fault count is available.
    ////////////////////////////////////////////////////////////
    bool hasEndpointAnchor = false;

    ////////////////////////////////////////////////////////////
    /// @brief Fault count identifying the right-endpoint observation.
    ////////////////////////////////////////////////////////////
    std::size_t endpointFaultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Resolved estimator fidelity or the fixed 0.5 assumed endpoint.
    ////////////////////////////////////////////////////////////
    double endpointMean = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Estimator variance retained for a resolved right-asymptote observation.
    ////////////////////////////////////////////////////////////
    double endpointVariance = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the endpoint uses the fixed 0.5 assumption; false selects a resolved estimator.
    ////////////////////////////////////////////////////////////
    bool endpointAnchorAssumed = false;

    ////////////////////////////////////////////////////////////
    /// @brief Number of source rows above the correctable prefix, excluding the extra left anchor.
    ///
    /// Includes zero-weight rows and an assumed endpoint row. This is neither the
    /// observed-stratum stopping count nor the number of informative sensitivity rows.
    ////////////////////////////////////////////////////////////
    std::size_t rowCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether fitting was performed and ALGLIB returned coefficients.
    ////////////////////////////////////////////////////////////
    bool succeeded = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a usable shape-parameter covariance was obtained.
    ///
    /// Uses scaled information with a precision floor for weak directions. Invalid
    /// information still fails; a false value does not mean zero statistical uncertainty.
    ////////////////////////////////////////////////////////////
    bool covarianceAvailable = false;

    ////////////////////////////////////////////////////////////
    /// @brief Covariance for shape parameters (shiftB, scaleC, steepnessG).
    ////////////////////////////////////////////////////////////
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();

    ////////////////////////////////////////////////////////////
    /// @brief ALGLIB fit diagnostics.
    ////////////////////////////////////////////////////////////
    alglib::lsfitreport report;

    ////////////////////////////////////////////////////////////
    /// @brief Fault counts of fitted source rows, in row order.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> fittedFaultCounts;

    ////////////////////////////////////////////////////////////
    /// @brief Response values in fittedFaultCounts order; out-of-range means become zero-weight rows.
    ////////////////////////////////////////////////////////////
    std::vector<double> observedFidelities;

    ////////////////////////////////////////////////////////////
    /// @brief Squared least-squares weights for each fitted source row.
    ////////////////////////////////////////////////////////////
    std::vector<double> squaredResidualWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Observed-row information weights, using the same variance floor as the objective.
    ///
    /// Zero empirical variances use FitVarianceFloor without changing stored observations.
    /// Assumed endpoint rows contribute no empirical information.
    ////////////////////////////////////////////////////////////
    std::vector<double> informationWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Shared physical bounds and constituent observations used by every fit consumer.
    ////////////////////////////////////////////////////////////
    BoundedLogisticFitContext context;

    ////////////////////////////////////////////////////////////
    /// @brief Number of distinct observed strata with non-negligible shape sensitivity.
    ///
    /// Counts only positive finite information weights and excludes assumed endpoints.
    /// This covariance diagnostic never requests additional adaptive samples.
    ////////////////////////////////////////////////////////////
    std::size_t informativeStrata = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Weighted gradient outer-product sum, without a diagonal ridge or regularization.
    ////////////////////////////////////////////////////////////
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
};

////////////////////////////////////////////////////////////
/// @brief Gets the fidelity sensitivity to B, C, and G at one stratum.
///
/// @param context Constituent asymptotes and ideal prefix.
/// @param faultCount Observed or candidate stratum.
/// @param parameters Shape vector in B, C, G order.
/// @return Analytic gradient, zero in the ideal region or a constant model.
////////////////////////////////////////////////////////////
Eigen::Vector3d GetLogisticGradient(
    const BoundedLogisticFitContext& context, std::size_t faultCount, const Eigen::Vector3d& parameters);

////////////////////////////////////////////////////////////
/// @brief Gets observed shape information without counting imposed anchors.
///
/// @param fit Nominal constituent fit with observed information weights.
/// @param informativeStrata Output count of distinct sensitive observed strata.
/// @return Weighted three-parameter information matrix, without regularization.
////////////////////////////////////////////////////////////
Eigen::Matrix3d GetFitInformation(const LogisticFitResult& fit, std::size_t& informativeStrata);

////////////////////////////////////////////////////////////
/// @brief Gets the structural shift imposed by correction order and fault-probability scaling.
///
/// The same lower bound defines the fitted ideal prefix and which observed strata
/// count toward the stopping minimum; the first executed fault count is separate. It does
/// not depend on fitted sensitivity or QuickSimulation.
///
/// @param correctableFaultCount Noise-aware correction guarantee, absent when unavailable.
/// @param scalingExponent Nonnegative exponent of fault probability versus channel infidelity.
/// @return Minimum shift beyond the correctable prefix; zero without a scaling deficit.
/// @throws std::runtime_error If the scaling exponent is negative or nonfinite.
////////////////////////////////////////////////////////////
double GetMinimumFitShift(std::optional<std::size_t> correctableFaultCount, double scalingExponent);

////////////////////////////////////////////////////////////
/// @brief Samples a joint Gaussian conditioned on all physical fit constraints.
///
/// Four truncated-normal chains retain covariance coupling. Box-only bounds use
/// covariance-aligned directions; coupled width/tail bounds use conditional coordinate
/// updates with ordered overrelaxation. Warm-up, split-chain agreement, batch-mean
/// effective sizes, and 0.5%/99.5% tail stability are checked before returning draws.
/// The retained-chain effective-size target is twice the requested output count;
/// output vectors are sampled without replacement and remain jointly aligned.
/// Work is bounded and draws are not guaranteed to be independent.
///
/// @param mean Nominal feasible B, C, G vector.
/// @param covariance Positive-definite unconstrained shape covariance.
/// @param context Shared box, width, and endpoint constraints.
/// @param minimumSampleCount Positive number of joint draws to return after diagnostics pass.
/// @param rng Caller-owned random stream.
/// @return Joint parameter draws; all retained draws satisfy the original constraints.
/// @throws std::runtime_error For invalid covariance, infeasibility, or failed diagnostics.
////////////////////////////////////////////////////////////
std::vector<std::array<double, 3>> SampleConstrainedFitParameters(
    const Eigen::Vector3d& mean,
    const Eigen::Matrix3d& covariance,
    const BoundedLogisticFitContext& context,
    std::size_t minimumSampleCount,
    std::mt19937& rng);

////////////////////////////////////////////////////////////
/// @brief Samples a bounded Gaussian in the model's actual parameter dimension.
///
/// Shares the existing four-chain, covariance-aligned sampler and convergence
/// diagnostics between two-parameter exponential and three-parameter logistic fits.
///
/// @param mean Nominal feasible parameter vector.
/// @param covariance Positive-definite shape covariance.
/// @param lowerBounds Inclusive box lower bounds.
/// @param upperBounds Inclusive box upper bounds.
/// @param boxOnly Whether all constraints are rectangular.
/// @param conditionalBounds Feasible coordinate interval at the current joint vector.
/// @param minimumSampleCount Number of paired draws to retain.
/// @param rng Caller-owned random stream.
/// @return Joint draws after the existing chain diagnostics pass.
/// @throws std::runtime_error For infeasibility or failed sampling diagnostics.
////////////////////////////////////////////////////////////
std::vector<Eigen::VectorXd> SampleBoundedFitParameters(
    const Eigen::VectorXd& mean,
    const Eigen::MatrixXd& covariance,
    const Eigen::VectorXd& lowerBounds,
    const Eigen::VectorXd& upperBounds,
    bool boxOnly,
    const std::function<std::pair<double, double>(std::size_t, const Eigen::VectorXd&)>& conditionalBounds,
    std::size_t minimumSampleCount,
    std::mt19937& rng);

////////////////////////////////////////////////////////////
/// @brief Logistic callback with three fitted parameters and two fixed asymptotes.
///
/// @param coeffs Model coefficients in the order `{B, C, G}`.
/// @param abscissa One-dimensional input `x`.
/// @param ordinate Output value filled by the callback.
/// @param context Pointer to two doubles in the order `{asymptoteTop, asymptoteBottom}`.
////////////////////////////////////////////////////////////
void LogisticFixedAsymptotes(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Evaluates weighted fault-data error and the shared nonlinear constraints.
///
/// Outputs are the data objective, minimumScaleFactor * h(G) / C, and normalized
/// endpoint excess. Both constraint outputs must be at most one. A zero scale
/// factor disables the width constraint. No physical-range order regression is used.
///
/// @param parameters Logistic shape parameters in the order {B, C, G}.
/// @param values Three output objective/constraint values, allocated by the caller.
/// @param context Pointer to the constituent's BoundedLogisticFitContext.
/// @throws std::runtime_error For invalid parameters or inconsistent fit inputs.
////////////////////////////////////////////////////////////
void BoundedLogisticObjective(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Evaluates the bounded logistic objective and its analytic Jacobian.
///
/// Rows are the weighted objective, coupled width constraint, and endpoint
/// constraint; columns are {B, C, G}. Inactive or clipped transitions have zero
/// derivatives. At a G=1 transition boundary the inactive-side convention is used.
///
/// @param parameters Logistic shape parameters.
/// @param values Three output objective/constraint values.
/// @param jacobian Output three-by-three derivative matrix, allocated by the caller.
/// @param context Pointer to the constituent's BoundedLogisticFitContext.
/// @throws std::runtime_error For invalid inputs or non-finite derivatives.
////////////////////////////////////////////////////////////
void BoundedLogisticJacobian(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    alglib::real_2d_array& jacobian,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Verifies a model confidence band is finite, ordered, and contains its mean.
///
/// @param context Caller label used in the error message.
/// @param faultCount Fault count associated with the model row.
/// @param mean Point estimate.
/// @param lowerCI Lower confidence bound.
/// @param upperCI Upper confidence bound.
/// @throws std::runtime_error if the band is malformed.
////////////////////////////////////////////////////////////
void ValidateConfidenceBandContainsMean(
    const std::string& context,
    std::size_t faultCount,
    double mean,
    double lowerCI,
    double upperCI);

////////////////////////////////////////////////////////////
/// @brief Inverts scaled shape information with a small precision floor for weak directions.
///
/// Eigenvalues below 1e-12 times the larger of one and the largest normalized eigenvalue
/// are raised to that floor. This numerical assumption gives broad finite uncertainty,
/// while retaining null directions. Materially negative information is rejected.
///
/// @param information Fisher/information matrix.
/// @param covariance Output covariance estimate when inversion succeeds.
/// @return True when valid information produces finite regularized covariance.
////////////////////////////////////////////////////////////
bool InvertInformationMatrix(const Eigen::Matrix3d& information, Eigen::Matrix3d& covariance);

////////////////////////////////////////////////////////////
/// @brief Tests whether a physical fidelity endpoint satisfies absolute or relative precision.
///
/// Accepts the endpoint when its confidence-interval half-width is at most the
/// configured threshold, either directly or after relative scaling.
/// A zero threshold accepts only zero-width intervals.
/// Stability or stalled sampling alone does not establish endpoint precision.
///
/// @param mean Estimated fidelity in [0,1].
/// @param variance Variance of the fidelity estimator.
/// @param confidenceLevel Two-sided normal confidence level in percent.
/// @param convergenceThreshold Threshold for absolute and relative CI half-width.
/// @return Whether the endpoint is physical, finite, and sufficiently precise.
////////////////////////////////////////////////////////////
bool IsResolvedFidelityEndpoint(double mean, double variance, double confidenceLevel, double convergenceThreshold);

////////////////////////////////////////////////////////////
/// @brief Fits bounded batches of bootstrap attempts, retaining successful results in attempt order.
///
/// At most 32 inputs are retained per batch. Batch size never exceeds the number of
/// still-needed successes, so no inputs are generated beyond the serial stopping point.
/// Preparation and acceptance are serial; only fit calls execute concurrently. Exceptions
/// from any callback propagate to the caller. The caller classifies expected fit failures.
/// Unsequenced policies are excluded because fit callbacks may synchronize, including
/// ALGLIB's internal pool locks. The standard-library backend controls concurrency.
///
/// @param sampleCount Required number of accepted fits.
/// @param maxAttempts Maximum number of generated attempts, including failed fits.
/// @param prepare Serial generator of one fit input; may own the random-number stream.
/// @param fit Concurrent fit operation taking ownership of an input and returning an optional result.
///        Null results are rejected attempts. Mutable solver state must be private to each call.
/// @param accept Serial consumer of each successful result, called in generation order.
/// @return Number of accepted results, possibly smaller than sampleCount when attempts are exhausted.
////////////////////////////////////////////////////////////
template <typename Prepare, typename Fit, typename Accept>
std::size_t CollectBootstrapSamples(
    std::size_t sampleCount,
    std::size_t maxAttempts,
    Prepare prepare,
    Fit fit,
    Accept accept) {
  ////////////////////////////////////////////////////////////
  /// @brief Prepared input passed to one bootstrap fit.
  ////////////////////////////////////////////////////////////
  using Input = std::invoke_result_t<Prepare>;

  ////////////////////////////////////////////////////////////
  /// @brief Fit result passed to the acceptance callback.
  ////////////////////////////////////////////////////////////
  using Result = std::invoke_result_t<Fit, Input>;
  std::size_t acceptedCount = 0;
  std::size_t attemptCount = 0;
  while (acceptedCount < sampleCount && attemptCount < maxAttempts) {
    const std::size_t batchCount = std::min({std::size_t{32}, sampleCount - acceptedCount, maxAttempts - attemptCount});
    std::vector<Input> inputs;
    inputs.reserve(batchCount);
    for (std::size_t index = 0; index < batchCount; ++index) {
      inputs.push_back(prepare());
    }
    std::vector<Result> results(batchCount);
    std::vector<std::exception_ptr> errors(batchCount);
    std::vector<std::size_t> indices(batchCount);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t index) {
      try {
        results[index] = fit(std::move(inputs[index]));
      } catch (...) {
        errors[index] = std::current_exception();
      }
    });
    for (std::size_t index = 0; index < batchCount; ++index) {
      if (errors[index]) {
        std::rethrow_exception(errors[index]);
      }
      if (results[index].has_value()) {
        accept(std::move(*results[index]));
        ++acceptedCount;
      }
    }
    attemptCount += batchCount;
  }
  return acceptedCount;
}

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
    /// Required by protected fitting; absent metadata raises an error.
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
    /// @brief Count of faults guaranteed harmless conditional on acceptance, specified separately from code distance.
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
/// Uses deterministic area-weighted quadrature without a Gaussian covariance approximation.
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
