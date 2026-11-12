////////////////////////////////////////////////////////////
/// @file FidelityFitting.hpp
/// @brief Encoding-selected conditional-fidelity models and uncertainty draws.
///
/// Shares estimator-observation fitting without coupling numerical models to
/// experiment ownership. None, CliNR, repetition, Steane and surface codes use the bounded
/// stretched model (GetBoundedStretchedFidelityPredictor), or for unitary noise where nothing is corrected a
/// strength-dependent model (FitStrengthDependentModel). FourTwoTwo uses a protected robust
/// decay with bounded likelihood/penalty quadrature.
/// Draw indices remain paired across k for subsequent probability projection.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FIDELITY_FITTING_HPP
#define FIDELITY_FITTING_HPP

#include <Eigen/Dense>
#include <alglib/ap.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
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
inline constexpr double FIT_VARIANCE_FLOOR = 1e-10;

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
/// @brief Gets the structural shift imposed by correction order and fault-probability scaling.
///
/// Sets which observed strata count toward the adaptive stopping minimum; the first executed
/// fault count is separate. The fitted models set their protected ranges themselves (for example
/// GetBoundedProtectedRange). It does not depend on fitted sensitivity or QuickSimulation.
///
/// @param correctableFaultCount Noise-aware correction guarantee, absent when unavailable.
/// @param scalingExponent Nonnegative exponent of fault probability versus channel infidelity.
/// @return Minimum shift beyond the correctable prefix; zero without a scaling deficit.
/// @throws std::runtime_error If the scaling exponent is negative or nonfinite.
////////////////////////////////////////////////////////////
double GetMinimumFitShift(std::optional<std::size_t> correctableFaultCount, double scalingExponent);

////////////////////////////////////////////////////////////
/// @brief Verifies a model confidence band is finite, ordered, and contains its mean.
///
/// @param context Caller label used in the error message.
/// @param faultCount Fault count associated with the model row.
/// @param mean Point estimate.
/// @param lowerCI Lower confidence bound.
/// @param upperCI Upper confidence bound.
/// @throws std::runtime_error If a value is nonfinite, the bounds are out of order, or the band excludes the mean.
////////////////////////////////////////////////////////////
void ValidateConfidenceBandContainsMean(
    const std::string& context,
    std::size_t faultCount,
    double mean,
    double lowerCI,
    double upperCI);

////////////////////////////////////////////////////////////
/// @brief Tests whether a physical fidelity endpoint satisfies absolute or relative precision.
///
/// Accepts the endpoint when its confidence-interval (CI) half-width is at most the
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
/// @struct FidelityFitRequest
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
    /// @brief P(k) mass by fault count, with which the bounded stretched model judges which strata are represented.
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
    /// @brief Endpoint precision tolerance.
    ///
    /// The protected model treats a zero endpoint resolved within it as a zero tail.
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
    /// endpoint's precision. The bounded stretched model drops the endpoint row when its
    /// tail L is positive and otherwise ignores the mark; protected fitting uses a 0.5
    /// asymptote without inserting a synthetic observation.
    ////////////////////////////////////////////////////////////
    bool assumeEndpoint = false;

    ////////////////////////////////////////////////////////////
    /// @brief Constituent and decoder identity for diagnostics.
    ////////////////////////////////////////////////////////////
    std::string description;

    ////////////////////////////////////////////////////////////
    /// @brief Full circuit fault-location count N; required by the bounded stretched model.
    ///
    /// Sets that model's largest decay scale, 10N fault counts. Other models ignore it.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> faultLocationCount;

    ////////////////////////////////////////////////////////////
    /// @struct StratumSummary
    /// @brief Per-stratum sample summary used by the bounded stretched model.
    ////////////////////////////////////////////////////////////
    struct StratumSummary {
        ////////////////////////////////////////////////////////////
        /// @brief Accepted trials n_k behind the faultData entry.
        ////////////////////////////////////////////////////////////
        double runs = 0.0;

        ////////////////////////////////////////////////////////////
        /// @brief Whether every accepted trial had expectation equal to idealFidelity.
        ////////////////////////////////////////////////////////////
        bool exactAtIdeal = false;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Stratum summaries by fault count; strata absent here have unknown n.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, StratumSummary> strata;

    ////////////////////////////////////////////////////////////
    /// @brief Whether every Kraus operator of the noise is diagonal (dephasing-type fault map).
    ///
    /// Selects the slope-cap strength of the bounded stretched model.
    ////////////////////////////////////////////////////////////
    bool faultMapDiagonal = false;

    ////////////////////////////////////////////////////////////
    /// @brief Coherent onset scale kappa and its spread factor; absent leaves the fitted coherent rise.
    ///
    /// Sets the onset F0 - F(2t + 2) = (F0 - L)(1 - exp(-(kappa / N)^(t + 1) / COHERENT_ONSET_SATURATION)) of
    /// coherent bounded fits.
    ////////////////////////////////////////////////////////////
    std::optional<std::pair<double, double>> coherentOnsetScale;

    ////////////////////////////////////////////////////////////
    /// @brief Large-fault fidelity L of the bounded stretched model (0.5 memories, 0 circuits).
    ////////////////////////////////////////////////////////////
    double tailFidelity = 0.5;

    ////////////////////////////////////////////////////////////
    /// @brief Uncertainty draws the bounded stretched model samples from its likelihood.
    ///
    /// Draws are made only when faultCounts is nonempty; zero requests the nominal curve only.
    ////////////////////////////////////////////////////////////
    std::size_t bootstrapDraws = 200;
};

////////////////////////////////////////////////////////////
/// @struct FidelityPredictor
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
    /// in the requested evaluation grid.
    ////////////////////////////////////////////////////////////
    std::function<double(std::size_t, std::size_t)> sample;

    ////////////////////////////////////////////////////////////
    /// @brief Number of paired draws; zero for deterministic curves or nominal-only requests.
    ////////////////////////////////////////////////////////////
    std::size_t sampleCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Nominal parameter values and confidence half-widths in model order.
    ///
    /// Bounded order is log(lambda), log(beta); protected order is log(lambda), beta.
    /// Half-widths are not transformed back to scale units.
    ////////////////////////////////////////////////////////////
    std::vector<std::tuple<double, double>> parameterCIs;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the curve and its draws come from the measured strata.
    ///
    /// Set when the strata contradicted the bounded stretched model; the band then spans the values the data allow.
    ////////////////////////////////////////////////////////////
    bool measuredStrataFallback = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the reported value is the median of the draws rather than the nominal curve.
    ///
    /// Set for coherent bounded fits: their nominal curve sits at the assumed slope cap or onset scale, and the
    /// draws average that scale, so the median carries that uncertainty.
    ////////////////////////////////////////////////////////////
    bool reportsDrawMedian = false;

    ////////////////////////////////////////////////////////////
    /// @brief First fault count within the code-distance guarantee whose sampled stratum had a logical failure.
    ///
    /// Set when a sampled stratum within the guarantee has logical failures. Strata
    /// up to the guarantee then keep their measured values and the decay beyond it starts from the measured F(t).
    /// When a stratum from this count up to t has no usable observation, the curve is instead refitted with t
    /// lowered to one below this count.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> guaranteeFailsAt;
};

////////////////////////////////////////////////////////////
/// @struct ProtectedFidelityFitContext
/// @brief Numerical state for the protected robust model, independent of noise identifiers.
///
/// Observations retain their estimator means and variances, and every observation counts equally in the fit;
/// the logical projection uses P(k|A).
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
    /// @brief Observed k, estimator mean and standard error.
    ///
    /// The standard error uses the numerical variance floor; stored statistics
    /// are unchanged, including zero empirical variance and out-of-range means.
    ////////////////////////////////////////////////////////////
    std::vector<std::tuple<double, double, double>> observations;
};

////////////////////////////////////////////////////////////
/// @brief Evaluates a protected decay whose hazard rises as a rising factorial, with density-dependent weak-noise
///        suppression.
///
/// Beyond the protected count m, F(k) = A + (F0 - A) exp(-h) with
/// h = lambda^(-beta) Gamma(x + beta) / (Gamma(x) Gamma(beta + 1)) times the suppression, x = k - m. The hazard grows
/// as the number of fault pairs C(k - m + 1, 2) for beta = 2 and as k - m for beta = 1, and equals (1/lambda)^beta at
/// x = 1.
///
/// @param k Nonnegative fault count.
/// @param logScale Finite log(lambda), with lambda the positive transition scale.
/// @param beta Positive rise exponent.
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
void ProtectedFidelityCallback(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& residuals,
    void* context);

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
/// @throws std::invalid_argument If @p resolution is outside [8, 1024].
/// @throws std::runtime_error If the integrated likelihood mass is nonfinite or not positive.
////////////////////////////////////////////////////////////
std::vector<Eigen::Vector2d> GetProtectedFidelityParameterSamples(
    const ProtectedFidelityFitContext& context,
    const Eigen::Vector2d& mode,
    std::size_t resolution);

////////////////////////////////////////////////////////////
/// @brief Fits protected conditional fidelity with common robust constraints and paired uncertainty.
///
/// Constants and rules are shared across channels.
///
/// @param request Estimator observations, each counted equally, and raw density metadata.
/// @param protectedFaultCount Circuit faults harmless conditional on acceptance.
/// @return Owned nominal predictor and jointly paired uncertainty draws.
/// @throws std::runtime_error If optimization or quadrature refinement fails.
/// @throws std::invalid_argument If required metadata or observation inputs are invalid.
////////////////////////////////////////////////////////////
FidelityPredictor GetProtectedFidelityPredictor(const FidelityFitRequest& request, std::size_t protectedFaultCount);

////////////////////////////////////////////////////////////
/// @brief Ridge weight on the bounded stretched model's free natural parameters.
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_RIDGE = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Runs a stratum needs before agreement of every run with F0 makes it exact.
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_EXACT_PREFIX_RUNS = 256.0;

////////////////////////////////////////////////////////////
/// @brief Chi-square drop that selects a free decay rate over the slope cap (chi-square(1) 95% quantile).
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_RATE_LIKELIHOOD_RATIO = 3.84;

////////////////////////////////////////////////////////////
/// @brief Standard errors below F0 a stratum within the code-distance guarantee must sit to count as failing.
////////////////////////////////////////////////////////////
inline constexpr double GUARANTEE_FAILURE_STANDARD_ERRORS = 3.0;

////////////////////////////////////////////////////////////
/// @brief Slope-cap multiplier kappa for diagonal (dephasing-type) fault maps.
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_DIAGONAL_CAP_KAPPA = 6.0;

////////////////////////////////////////////////////////////
/// @brief Slope-cap multiplier kappa for other fault maps.
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_CAP_KAPPA = 12.0;

////////////////////////////////////////////////////////////
/// @brief Factor by which uncertainty draws vary the slope-cap width either side of its nominal value.
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_CAP_SPREAD = 2.0;

////////////////////////////////////////////////////////////
/// @brief Weak physical strength at which the coherent onset scale reads the fault probability E[K]/N.
////////////////////////////////////////////////////////////
inline constexpr double COHERENT_ONSET_REFERENCE_STRENGTH = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Six-state average infidelity a coherent onset saturates at.
////////////////////////////////////////////////////////////
inline constexpr double COHERENT_ONSET_SATURATION = 1.0 / 3.0;

////////////////////////////////////////////////////////////
/// @brief Cells per axis of the coarse grid that locates the bounded model's likelihood.
////////////////////////////////////////////////////////////
inline constexpr std::size_t BOUNDED_COARSE_CELLS = 121;

////////////////////////////////////////////////////////////
/// @brief Cells per axis of the fine grids that the bounded model's draws come from.
////////////////////////////////////////////////////////////
inline constexpr std::size_t BOUNDED_FINE_CELLS = 101;

////////////////////////////////////////////////////////////
/// @brief Log-likelihood depth below the maximum that the draws' search region covers.
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_REGION_LOG_LIKELIHOOD = 20.0;

////////////////////////////////////////////////////////////
/// @brief Half-width, in standard deviations, of the fine grid around the best fit.
////////////////////////////////////////////////////////////
inline constexpr double BOUNDED_LOCAL_DEVIATIONS = 8.0;

////////////////////////////////////////////////////////////
/// @struct BoundedCoordinates
/// @brief Optimizer coordinates of the bounded stretched model mapped to its natural parameters.
////////////////////////////////////////////////////////////
struct BoundedCoordinates {
    ////////////////////////////////////////////////////////////
    /// @brief Natural parameters (log lambda, log beta).
    ////////////////////////////////////////////////////////////
    Eigen::Vector2d natural;

    ////////////////////////////////////////////////////////////
    /// @brief Derivatives d natural[i] / d coordinate[j].
    ////////////////////////////////////////////////////////////
    Eigen::Matrix2d jacobian;

    ////////////////////////////////////////////////////////////
    /// @brief Second derivatives of each natural parameter with respect to the coordinates.
    ////////////////////////////////////////////////////////////
    std::array<Eigen::Matrix2d, 2> curvature;
};

////////////////////////////////////////////////////////////
/// @struct BoundedFitProblem
/// @brief Rows, curve constants, slope cap and coordinate box of one bounded stretched fit.
////////////////////////////////////////////////////////////
struct BoundedFitProblem {
    ////////////////////////////////////////////////////////////
    /// @brief Rows {decay count k - m, unclipped mean, objective coefficient}.
    ////////////////////////////////////////////////////////////
    std::vector<std::array<double, 3>> rows;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal fidelity F0.
    ////////////////////////////////////////////////////////////
    double ideal = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Large-fault fidelity L.
    ////////////////////////////////////////////////////////////
    double tail = 0.5;

    ////////////////////////////////////////////////////////////
    /// @brief Slope-cap width W = kappa m, or zero without a cap.
    ////////////////////////////////////////////////////////////
    double capWidth = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the rate is fixed at the cap (lambda = W h(beta)); the ridge then acts on beta only.
    ////////////////////////////////////////////////////////////
    bool rateFixed = false;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive lower coordinate bounds.
    ////////////////////////////////////////////////////////////
    Eigen::Vector2d lower;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive upper coordinate bounds.
    ////////////////////////////////////////////////////////////
    Eigen::Vector2d upper;
};

////////////////////////////////////////////////////////////
/// @struct BoundedFit
/// @brief Result of one bounded stretched fit.
////////////////////////////////////////////////////////////
struct BoundedFit {
    ////////////////////////////////////////////////////////////
    /// @brief Problem that was fitted.
    ////////////////////////////////////////////////////////////
    BoundedFitProblem problem;

    ////////////////////////////////////////////////////////////
    /// @brief Best optimizer coordinates.
    ////////////////////////////////////////////////////////////
    Eigen::Vector2d coordinates = Eigen::Vector2d::Zero();

    ////////////////////////////////////////////////////////////
    /// @brief Objective at the best coordinates.
    ////////////////////////////////////////////////////////////
    double objective = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the optimizer converged from at least one start.
    ////////////////////////////////////////////////////////////
    bool converged = false;
};

////////////////////////////////////////////////////////////
/// @struct BoundedCurve
/// @brief Bounded stretched curve F(k) shared by the nominal fit and its draws.
////////////////////////////////////////////////////////////
struct BoundedCurve {
    ////////////////////////////////////////////////////////////
    /// @brief Ideal fidelity F0.
    ////////////////////////////////////////////////////////////
    double ideal = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Large-fault fidelity L.
    ////////////////////////////////////////////////////////////
    double tail = 0.5;

    ////////////////////////////////////////////////////////////
    /// @brief Decay origin m.
    ////////////////////////////////////////////////////////////
    std::size_t origin = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Largest fault count held at F0.
    ////////////////////////////////////////////////////////////
    std::size_t held = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Natural parameters (log lambda, log beta).
    ////////////////////////////////////////////////////////////
    Eigen::Vector2d natural;

    ////////////////////////////////////////////////////////////
    /// @brief Evaluates F0 for k <= held, else L + (F0 - L) exp(-((k - m)/lambda)^beta), clamped to [0, 1].
    ///
    /// @param k Fault count.
    /// @return Fidelity at @p k.
    ////////////////////////////////////////////////////////////
    double operator()(std::size_t k) const;
};

////////////////////////////////////////////////////////////
/// @brief Evaluates a coherent bounded curve whose hazard grows with the number of fault combinations.
///
/// F(k) = F0 for k <= held, else L + (F0 - L) exp(-C(k, m + 1) / lambda^beta), clamped to [0, 1]. At k = m + 1 it
/// equals the stretched curve, so the capped rate there is kept; above it 1 - F(k) rises with the C(k, m + 1) ways
/// to choose m + 1 of the k faults instead of with a power of k - m.
///
/// @param curve Fitted curve supplying F0, L, m, the held range and (log lambda, log beta).
/// @param k Fault count.
/// @return Fidelity at @p k.
////////////////////////////////////////////////////////////
double GetCombinatorialFidelity(const BoundedCurve& curve, std::size_t k);

////////////////////////////////////////////////////////////
/// @struct BoundedCellGrid
/// @brief Grid of cells over a coordinate box, with the bounded fit's log-likelihood and log prior at each centre.
////////////////////////////////////////////////////////////
struct BoundedCellGrid {
    ////////////////////////////////////////////////////////////
    /// @brief Lower corner of the grid.
    ////////////////////////////////////////////////////////////
    Eigen::Vector2d lower;

    ////////////////////////////////////////////////////////////
    /// @brief Cell width per axis; zero for an axis of zero extent.
    ////////////////////////////////////////////////////////////
    Eigen::Vector2d width;

    ////////////////////////////////////////////////////////////
    /// @brief Cells per axis.
    ////////////////////////////////////////////////////////////
    std::array<std::size_t, 2> cells;

    ////////////////////////////////////////////////////////////
    /// @brief Log-likelihood at each cell centre, rate-major.
    ////////////////////////////////////////////////////////////
    std::vector<double> logLikelihood;

    ////////////////////////////////////////////////////////////
    /// @brief Log Jeffreys prior log sqrt(det I) over the free coordinates at each cell centre, rate-major.
    ////////////////////////////////////////////////////////////
    std::vector<double> logPrior;
};

////////////////////////////////////////////////////////////
/// @struct MonotoneStrataDraw
/// @brief One draw of the measured-strata fallback curve.
////////////////////////////////////////////////////////////
struct MonotoneStrataDraw {
    ////////////////////////////////////////////////////////////
    /// @brief Non-increasing values at the measured fault counts.
    ////////////////////////////////////////////////////////////
    std::vector<double> knots;

    ////////////////////////////////////////////////////////////
    /// @brief Shared position in [0, 1] within each gap between measured counts; the last is beyond the last count.
    ////////////////////////////////////////////////////////////
    std::vector<double> between;
};

////////////////////////////////////////////////////////////
/// @struct StrengthStrata
/// @brief Measured strata of one strength, or of all strengths pooled.
////////////////////////////////////////////////////////////
struct StrengthStrata {
    ////////////////////////////////////////////////////////////
    /// @brief Identity of the sampled data set behind the strata; strengths sharing it reuse one measurement.
    ////////////////////////////////////////////////////////////
    std::string source;

    ////////////////////////////////////////////////////////////
    /// @brief Means and variances by fault count.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, std::tuple<double, double>> faultData;

    ////////////////////////////////////////////////////////////
    /// @brief Runs and, when every run gave the same value, that value, by fault count.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, std::pair<double, std::optional<double>>> samples;
};

////////////////////////////////////////////////////////////
/// @brief Protected fault-count range of the bounded stretched model.
///
/// m = max(t, ceil((t+1)/alpha - 0.05) - 1) for alpha > 0, else t. The 0.05 tolerance keeps an
/// exponent slightly below one (stochastic channels) at m = t; coherent channels (alpha near 1/2)
/// get m = 2t + 1, the range needed for order-(t+1) suppression in channel infidelity.
///
/// @param correctableFaultCount Correctable count t.
/// @param scalingExponent Fault-probability scaling exponent alpha.
/// @return Protected range m.
////////////////////////////////////////////////////////////
std::size_t GetBoundedProtectedRange(std::size_t correctableFaultCount, double scalingExponent);

////////////////////////////////////////////////////////////
/// @brief Evaluates the hazard z = (x/lambda)^beta with its derivatives in (log lambda, log beta).
///
/// @param x Positive decay count k - m.
/// @param natural Natural parameters (log lambda, log beta).
/// @param hazard Output hazard z.
/// @param gradient Output gradient of z.
/// @param hessian Output Hessian of z.
/// @return False when exp(-z) underflows (z > 745); the outputs are then unchanged.
////////////////////////////////////////////////////////////
bool GetStretchedHazard(
    double x,
    const Eigen::Vector2d& natural,
    double& hazard,
    Eigen::Vector2d& gradient,
    Eigen::Matrix2d& hessian);

////////////////////////////////////////////////////////////
/// @brief Maps optimizer coordinates to natural parameters, applying the slope cap when @p capWidth is positive.
///
/// The peak slope of exp(-(x/lambda)^beta) is h/lambda with h = beta r^r e^-r and r = (beta - 1)/beta. With a cap
/// width W the coordinates are u = log(lambda/(W h)) and s = log(beta - 1); without a cap they are the natural
/// parameters.
///
/// @param capWidth Slope-cap width W, or zero.
/// @param coordinates Optimizer coordinates.
/// @return Natural parameters with their first and second derivatives.
////////////////////////////////////////////////////////////
BoundedCoordinates GetBoundedCoordinates(double capWidth, const Eigen::Vector2d& coordinates);

////////////////////////////////////////////////////////////
/// @brief Evaluates the bounded fit objective with its exact gradient and Hessian.
///
/// Weighted squared residuals plus BOUNDED_RIDGE sum((n - c)/log 10)^2 over the free natural parameters n, with
/// c = (log 3, 0). Rows whose hazard underflows evaluate to the tail.
///
/// @param problem Fit rows, constants and coordinate box.
/// @param parameters Optimizer coordinates.
/// @param gradient Output gradient in optimizer coordinates.
/// @param hessian Output Hessian in optimizer coordinates.
/// @return Objective value.
////////////////////////////////////////////////////////////
double EvaluateBoundedObjective(
    const BoundedFitProblem& problem,
    const Eigen::Vector2d& parameters,
    Eigen::Vector2d& gradient,
    Eigen::Matrix2d& hessian);

////////////////////////////////////////////////////////////
/// @brief Evaluates the bounded fit's Fisher information in optimizer coordinates.
///
/// Sums each row's objective coefficient times the outer product of the curve's gradient.
///
/// @param problem Fit rows, constants and coordinate box.
/// @param parameters Optimizer coordinates.
/// @return Information matrix.
////////////////////////////////////////////////////////////
Eigen::Matrix2d EvaluateBoundedInformation(const BoundedFitProblem& problem, const Eigen::Vector2d& parameters);

////////////////////////////////////////////////////////////
/// @brief Largest gradient magnitude among coordinates not held at an active bound.
///
/// A coordinate whose bounds coincide is always held.
///
/// @param parameters Optimizer coordinates.
/// @param gradient Objective gradient at @p parameters.
/// @param lower Inclusive lower bounds.
/// @param upper Inclusive upper bounds.
/// @return Projected gradient norm.
////////////////////////////////////////////////////////////
double GetBoundedProjectedGradient(
    const Eigen::Vector2d& parameters,
    const Eigen::Vector2d& gradient,
    const Eigen::Vector2d& lower,
    const Eigen::Vector2d& upper);

////////////////////////////////////////////////////////////
/// @brief Minimizes the bounded objective by projected damped Newton from one start, then a short polish.
///
/// Converges when the projected gradient is at most 1e-6 max(1, f) and the last accepted step lowered f by at most
/// 1e-12 max(1, f). When no step lowers f the search stops, and convergence rests on the gradient test alone.
///
/// @param problem Fit rows, constants and coordinate box.
/// @param start Starting coordinates; clipped to the box.
/// @return Final coordinates, objective and whether the minimization converged.
////////////////////////////////////////////////////////////
std::tuple<Eigen::Vector2d, double, bool> MinimizeBoundedObjective(
    const BoundedFitProblem& problem,
    const Eigen::Vector2d& start);

////////////////////////////////////////////////////////////
/// @brief Fits a bounded problem from the starts lambda in {1, 4, 16} and beta in {1, 3}.
///
/// Starts are mapped to the problem's coordinates and clipped to its box. A converged optimum is preferred, then the
/// lowest objective.
///
/// @param problem Fit rows, constants and coordinate box.
/// @return Best fit.
////////////////////////////////////////////////////////////
BoundedFit FitBoundedProblem(const BoundedFitProblem& problem);

////////////////////////////////////////////////////////////
/// @brief Evaluates the log-likelihood and log Jeffreys prior at the cell centres of a grid over a box.
///
/// An axis of zero extent gets one cell, and the prior then uses the other axis alone.
///
/// @param problem Fit rows, constants and coordinate box.
/// @param lower Lower corner of the grid.
/// @param upper Upper corner of the grid.
/// @param cells Cells per axis.
/// @param likelihoodScale Factor n with chi-square = n * objective.
/// @return Grid geometry with per-cell log-likelihood and log prior.
////////////////////////////////////////////////////////////
BoundedCellGrid EvaluateBoundedCellGrid(
    const BoundedFitProblem& problem,
    const Eigen::Vector2d& lower,
    const Eigen::Vector2d& upper,
    std::size_t cells,
    double likelihoodScale);

////////////////////////////////////////////////////////////
/// @brief Draws the bounded fit's coordinates from its likelihood times the Jeffreys prior.
///
/// A coarse grid over the box finds every region within BOUNDED_REGION_LOG_LIKELIHOOD of the maximum log-likelihood.
/// Fine grids cover those regions and the best fit +/- BOUNDED_LOCAL_DEVIATIONS standard deviations; cells are drawn
/// in proportion to likelihood times prior, with uniform jitter inside the cell. With a slope cap, the draws average
/// the cap width over a factor BOUNDED_CAP_SPREAD either side, so a decay faster than the nominal cap enters in
/// proportion to the share of widths that allow it.
///
/// @param fit Nominal fit; its problem defines the likelihood and box.
/// @param capWidth Slope-cap width, or zero.
/// @param likelihoodScale Factor n with chi-square = n * objective.
/// @param drawCount Number of draws.
/// @param seed Seed of the std::mt19937_64 engine; the uniform values come from DrawUnitInterval(), so they do not
///        depend on the standard library, while the cell weights use std::exp and std::log.
/// @return Drawn optimizer coordinates.
////////////////////////////////////////////////////////////
std::vector<Eigen::Vector2d> SampleBoundedCoordinates(
    const BoundedFit& fit,
    double capWidth,
    double likelihoodScale,
    std::size_t drawCount,
    std::uint64_t seed);

////////////////////////////////////////////////////////////
/// @brief Seeds a fit's uncertainty draws from its inputs.
///
/// Identical inputs give identical draws, so composite memories built from states that share fault samples count
/// them as one measurement. The seed is a 64-bit FNV-1a (Fowler-Noll-Vo) hash of the exact values: counts as
/// unsigned 64-bit integers (HashFnv1a64Word()) and doubles as bit patterns with -0.0 taken as 0.0
/// (HashFnv1a64Double()), so it is the same on every platform. The fault data, fit weights and strata are hashed
/// in order, then the ideal and tail fidelities, the fault scaling exponent, the correctable fault count (the
/// largest 64-bit value when absent), the fault-location count (zero when absent) and the draw count.
///
/// @param request Fit inputs.
/// @return Seed for the std::mt19937_64 engines of the fit's uncertainty draws.
////////////////////////////////////////////////////////////
std::uint64_t GetFitDrawSeed(const FidelityFitRequest& request);

////////////////////////////////////////////////////////////
/// @brief Standard error of a measured stratum: its variance floored at 1/n^2 for n runs.
///
/// @param request Fit inputs holding the stratum's runs.
/// @param k Fault count.
/// @param variance Stratum variance.
/// @return Standard error.
////////////////////////////////////////////////////////////
double GetStratumStandardError(const FidelityFitRequest& request, std::size_t k, double variance);

////////////////////////////////////////////////////////////
/// @brief P(k) mass each measured stratum above the protected range stands for.
///
/// Every fault count above @p held goes to the nearest measured stratum, ties to the lower one.
///
/// @param faultData Measured strata.
/// @param held Largest protected fault count.
/// @param mass P(k) by fault count.
/// @return Mass by measured fault count.
////////////////////////////////////////////////////////////
std::map<std::size_t, double> GetRepresentedMass(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    std::size_t held,
    const std::map<std::size_t, double>& mass);

////////////////////////////////////////////////////////////
/// @brief Whether measured strata that carry P(k) mass contradict a fitted curve.
///
/// A stratum above @p held disagrees when it misses the curve by more than z standard errors, with z the two-sided
/// quantile at the request's confidence and the tail probability divided over the tested strata. The curve is
/// contradicted when the disagreements, weighted by represented mass, move the logical fidelity by more than the
/// confidence quantile times its standard error. Without represented mass any disagreement contradicts the curve.
///
/// @param faultData Measured strata.
/// @param curve Fitted F(k).
/// @param held Largest protected fault count.
/// @param request Fit inputs holding runs and confidence.
/// @param represented Mass each measured stratum stands for.
/// @return True when the strata contradict the curve.
////////////////////////////////////////////////////////////
bool IsBoundedCurveContradicted(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::function<double(std::size_t)>& curve,
    std::size_t held,
    const FidelityFitRequest& request,
    const std::map<std::size_t, double>& represented);

////////////////////////////////////////////////////////////
/// @brief Fits the closest non-increasing sequence in weighted least squares (pool adjacent violators).
///
/// @param values Observed values.
/// @param weights Positive weights.
/// @return Fitted values in the input order.
////////////////////////////////////////////////////////////
std::vector<double> FitNonIncreasing(const std::vector<double>& values, const std::vector<double>& weights);

////////////////////////////////////////////////////////////
/// @brief Builds a monotone cubic (Fritsch-Carlson) interpolant through non-increasing knots.
///
/// The interpolant is constant before the first knot and beyond the last.
///
/// @param x Increasing knot positions.
/// @param y Non-increasing knot values.
/// @return Interpolant at integer positions.
////////////////////////////////////////////////////////////
std::function<double(std::size_t)> GetMonotoneInterpolant(std::vector<double> x, std::vector<double> y);

////////////////////////////////////////////////////////////
/// @brief Builds a monotone predictor from measured strata that contradict the bounded model.
///
/// Fault counts k <= @p held are @p ideal with zero variance. Beyond them the strata, clipped to [0, ideal], get the
/// closest non-increasing values weighted by represented mass over variance, joined by a monotone cubic. Each draw
/// resamples each stratum by the square root of its unfloored variance and refits them; counts between two strata
/// take one shared value between theirs, and counts beyond the last take one between the last and the model tail L,
/// or the last when L is not below it.
///
/// @param faultData Measured strata.
/// @param ideal Ideal fidelity F0.
/// @param held Largest protected fault count.
/// @param request Fit inputs holding runs, draw count and evaluation grid.
/// @param represented Mass each measured stratum stands for.
/// @return Predictor with measuredStrataFallback set.
////////////////////////////////////////////////////////////
FidelityPredictor GetMonotoneStrataPredictor(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    double ideal,
    std::size_t held,
    const FidelityFitRequest& request,
    const std::map<std::size_t, double>& represented);

////////////////////////////////////////////////////////////
/// @brief Fits the bounded stretched model, taking the request's correction guarantee as given.
///
/// The protected range is the larger of GetBoundedProtectedRange and the observed exact prefix (strata whose
/// BOUNDED_EXACT_PREFIX_RUNS or more runs all equal F0); without a stratum beyond it, the stated guarantee alone sets
/// it. Coherent fits (m > t >= 1) have beta in [t + 1, t + 2] and the rate capped at kappa m h(beta) unless a free
/// rate lowers chi-square by BOUNDED_RATE_LIKELIHOOD_RATIO; other fits have beta >= 0.1. Rows above m count equally,
/// each over its floored variance. Contradicting strata replace the model only for fits that are not coherent: a
/// coherent fit's signed strata beyond m cancel and stay unresolved, so it keeps the capped rate. Coherent fits keep
/// the fitted rate at m + 1 and rise above it with the number of fault combinations (GetCombinatorialFidelity), for
/// the nominal curve and every draw, and report the median of their draws. With L > 0, an assumed endpoint row is
/// dropped. A coherent fit with coherentOnsetScale (kappa, s) fits no strata: it keeps F0 through
/// max(2t + 1, exact prefix), sets beta = 1, and takes its rate at 2t + 2 from the onset
/// (F0 - L)(1 - exp(-(kappa / N)^(t + 1) / COHERENT_ONSET_SATURATION)) in place of the cap; its draws space
/// kappa evenly in log over [kappa / s, kappa s]. When every measured stratum, including the fully faulted
/// one (k = N), is exactly F0, the curve is F0 at every k: a non-increasing F(k) admits no other curve.
///
/// @param request Observations, P(k) mass, stratum summaries, N, t, alpha, diagonal flag, tail and draw count.
/// @return Owned nominal predictor and paired draws.
/// @throws std::invalid_argument If N or the ideal or tail fidelity is invalid.
/// @throws std::runtime_error If the nominal optimization does not converge, or assumeEndpoint has no explicit
///         endpoint count.
////////////////////////////////////////////////////////////
FidelityPredictor FitBoundedStretchedModel(const FidelityFitRequest& request);

////////////////////////////////////////////////////////////
/// @brief First sampled stratum within the code-distance guarantee (1 <= k <= t) that measurably fails.
///
/// A stratum fails when it is not exact and its mean sits more than GUARANTEE_FAILURE_STANDARD_ERRORS standard
/// errors below F0; a single off-ideal signed trial is not enough.
///
/// @param request Fit inputs holding t, the observations and the stratum summaries.
/// @return That fault count, or no value when no sampled stratum within the guarantee measurably fails.
////////////////////////////////////////////////////////////
std::optional<std::size_t> FindFailingGuaranteedStratum(const FidelityFitRequest& request);

////////////////////////////////////////////////////////////
/// @brief Fits the bounded stretched fault-count model with paired parameter draws.
///
/// F(k) = F0 for k <= m, else L + (F0 - L) exp(-((k - m)/lambda)^beta), with the combinatorial rise for coherent
/// fits (FitBoundedStretchedModel). Measured strata
/// that contradict the curve replace it (GetMonotoneStrataPredictor). When a stratum within the code-distance
/// guarantee fails (FindFailingGuaranteedStratum), the strata up to t keep their measured values, drawn within their
/// errors, and the decay beyond t starts from the measured F(t). If any stratum from the failing count up to t has
/// no usable observation (missing, nonfinite, or with negative variance), the model is instead refitted with t
/// lowered to one below the failing count.
///
/// @param request Observations, P(k) mass, stratum summaries, N, t, alpha, diagonal flag, tail and draw count.
/// @return Owned nominal predictor and paired draws.
/// @throws std::invalid_argument If N or the ideal or tail fidelity is invalid.
/// @throws std::runtime_error If the nominal optimization does not converge, or assumeEndpoint has no explicit
///         endpoint count.
////////////////////////////////////////////////////////////
FidelityPredictor GetBoundedStretchedFidelityPredictor(const FidelityFitRequest& request);

////////////////////////////////////////////////////////////
/// @brief Pools strata across strengths, counting each sampled data set once.
///
/// Strengths with the same source reuse one data set, so per k their lowest-variance estimate stands for it.
/// Different data sets are pooled per k by inverse variance (floored at 1/n^2), with runs added. A pooled stratum is
/// constant only when every data set's is, with the same value.
///
/// @param strengths Strata of each strength.
/// @return Pooled strata; the source is empty.
////////////////////////////////////////////////////////////
StrengthStrata PoolStrataAcrossStrengths(const std::vector<StrengthStrata>& strengths);

////////////////////////////////////////////////////////////
/// @brief Parameter draws the strength-dependent model reports.
////////////////////////////////////////////////////////////
inline constexpr std::size_t STRENGTH_DEPENDENT_DRAWS = 200;

////////////////////////////////////////////////////////////
/// @brief Metropolis steps the strength-dependent model discards while it tunes its step size.
////////////////////////////////////////////////////////////
inline constexpr std::size_t STRENGTH_DEPENDENT_BURN_IN = 1000;

////////////////////////////////////////////////////////////
/// @brief Metropolis steps between kept strength-dependent draws.
////////////////////////////////////////////////////////////
inline constexpr std::size_t STRENGTH_DEPENDENT_THINNING = 10;

////////////////////////////////////////////////////////////
/// @struct StrengthDependentStrata
/// @brief Fault distribution and measured strata at one strength, as input to the strength-dependent model.
////////////////////////////////////////////////////////////
struct StrengthDependentStrata {
    ////////////////////////////////////////////////////////////
    /// @brief Fault-count distribution used to project the logical fidelity (P(k), or its accepted form when
    ///        rejecting).
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::size_t, double>> distribution;

    ////////////////////////////////////////////////////////////
    /// @brief Estimator means and variances by observed fault count.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, std::tuple<double, double>> faultData;

    ////////////////////////////////////////////////////////////
    /// @brief Accepted trials by observed fault count; sets the 1/n^2 variance floor.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, double> runs;
};

////////////////////////////////////////////////////////////
/// @struct StrengthDependentPoint
/// @brief Strength-dependent model results at one strength.
////////////////////////////////////////////////////////////
struct StrengthDependentPoint {
    ////////////////////////////////////////////////////////////
    /// @brief Logical fidelity of every parameter draw, in draw order.
    ////////////////////////////////////////////////////////////
    std::vector<double> logicalDraws;

    ////////////////////////////////////////////////////////////
    /// @brief Median, sample variance and central-interval bounds of the logical-fidelity draws.
    ////////////////////////////////////////////////////////////
    std::array<double, 4> logicalSummary = {0.0, 0.0, 0.0, 0.0};

    ////////////////////////////////////////////////////////////
    /// @brief Fit series {k, median, variance, lower, upper} of this strength's F(k) over the requested fault counts.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> fitSeries;
};

////////////////////////////////////////////////////////////
/// @brief Counts each sampled data set once across strength-dependent inputs.
///
/// Strengths with the same source reuse one data set, so each such input's stratum variances are multiplied, and
/// its run counts divided, by the number of inputs that share the source.
///
/// @param inputs Per-strength strata, in the order of @p sources.
/// @param sources Identity of the sampled data set behind each input.
/// @throws std::invalid_argument If @p inputs and @p sources differ in size.
////////////////////////////////////////////////////////////
void CountSharedTrialsOnce(std::vector<StrengthDependentStrata>& inputs, const std::vector<std::string>& sources);

////////////////////////////////////////////////////////////
/// @brief Evaluates the strength-dependent fault-count curve at one strength.
///
/// Of k sampled faults, the number j that are real errors is binomial with probability d. The response to j real
/// errors, G(0) = F0 and G(j) = L + (F0 - L) exp(-(j/lambda)^beta), does not depend on strength, so
/// F(k) = sum_j Binom(j; k, d) G(j).
///
/// @param k Fault count.
/// @param realFraction Probability d that a sampled fault is a real error; clamped to [0, 1].
/// @param ideal Ideal fidelity F0.
/// @param tail Large-fault fidelity L.
/// @param logScale log(lambda).
/// @param logShape log(beta).
/// @return F(k) at that strength.
////////////////////////////////////////////////////////////
double EvaluateStrengthDependentFidelity(
    std::size_t k,
    double realFraction,
    double ideal,
    double tail,
    double logScale,
    double logShape);

////////////////////////////////////////////////////////////
/// @brief Fits one strength-dependent fault-count curve to the strata of every strength, with sampled parameters.
///
/// For unitary noise where nothing is corrected, a sampled fault is a real error only part of the time, and that
/// fraction grows with strength: d_p = min(1, c q_p), with q_p = E_p[K]/N read from the strength's distribution.
/// F_p(k) follows EvaluateStrengthDependentFidelity(). The numbers (log c, log lambda, log beta) are fitted to every
/// measured stratum 0 < k < N at every strength by chi-square with each variance floored at 1/n^2, inside the box
/// log c in [-7, -log max q_p] (so d_p stays a probability), lambda in [0.05, 10N], beta in [0.5, 16]. They are then
/// sampled by random-walk Metropolis from exp(-chi-square/2) in that box: STRENGTH_DEPENDENT_BURN_IN tuning steps,
/// then STRENGTH_DEPENDENT_DRAWS draws taken every STRENGTH_DEPENDENT_THINNING steps, seeded from the inputs. Every
/// sampled curve's logical infidelity rises with strength. Nothing about the channel enters except P(k).
///
/// @param strengths Distribution and strata at each strength.
/// @param ideal Ideal fidelity F0.
/// @param tail Large-fault fidelity L.
/// @param locations Fault-location count N.
/// @param confidenceLevel Two-sided interval level in percent.
/// @param faultCounts Fault counts for each strength's fit series.
/// @return Results in the order of @p strengths.
/// @throws std::invalid_argument If N is zero, no strength has a positive mean fault fraction, or no stratum is
///         observed.
/// @throws std::runtime_error If no optimizer start converges.
////////////////////////////////////////////////////////////
std::vector<StrengthDependentPoint> FitStrengthDependentModel(
    const std::vector<StrengthDependentStrata>& strengths,
    double ideal,
    double tail,
    std::size_t locations,
    double confidenceLevel,
    const std::vector<std::size_t>& faultCounts);

#endif  // FIDELITY_FITTING_HPP
