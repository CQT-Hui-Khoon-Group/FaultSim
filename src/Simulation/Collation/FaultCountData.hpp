////////////////////////////////////////////////////////////
/// @file FaultCountData.hpp
/// @brief Indexed numeric collation products for fault-count plotting.
///
/// Stores the exact observations, fitted curves and fault probabilities produced
/// by collation. Indexed table reads let visualization load the required interval
/// without repeating statistical processing.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FAULT_COUNT_DATA_HPP
#define FAULT_COUNT_DATA_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Columns of FaultCountData::exact: k, mean, variance, lower and upper bounds, and accepted-trial count.
////////////////////////////////////////////////////////////
inline constexpr std::size_t FAULT_COUNT_EXACT_COLUMNS = 6;

////////////////////////////////////////////////////////////
/// @brief Columns of FaultCountData::probability: k and P(k) or P(k|A).
////////////////////////////////////////////////////////////
inline constexpr std::size_t FAULT_COUNT_PROBABILITY_COLUMNS = 2;

////////////////////////////////////////////////////////////
/// @brief Columns of FaultCountData::fit: k, mean, variance, and lower and upper bounds.
////////////////////////////////////////////////////////////
inline constexpr std::size_t FAULT_COUNT_FIT_COLUMNS = 5;

////////////////////////////////////////////////////////////
/// @brief Columns of FaultCountData::acceptance: k, unconditional P(k) and fitted P(A|k).
////////////////////////////////////////////////////////////
inline constexpr std::size_t FAULT_COUNT_ACCEPTANCE_COLUMNS = 3;

////////////////////////////////////////////////////////////
/// @brief Columns of FaultCountData::acceptanceObservations: k, accepted proposals and attempted proposals.
////////////////////////////////////////////////////////////
inline constexpr std::size_t FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS = 3;

////////////////////////////////////////////////////////////
/// @brief Variance, lower-bound and upper-bound column indexes of collated and fault-count series, in the form
///        UniformAverageKeyedDataVectors() and the aggregation helpers take.
////////////////////////////////////////////////////////////
inline constexpr std::tuple<int, int, int> SERIES_UNCERTAINTY_COLUMNS{2, 3, 4};

////////////////////////////////////////////////////////////
/// @struct FaultCountData
/// @brief Complete statistical inputs for one estimator, context and physical parameter.
///
/// Columns retain the collation conventions: k, mean, variance, lower/upper
/// confidence bounds, and accepted-trial count for exact observations.
///
/// Collation writes one product per estimator and strength, `<estimator>_FaultCount.bin` in that strength's folder
/// of the collated data (WriteFaultCountData()). Fault-count figures read only these products, never raw trials, so
/// a missing product or a changed `ConfidenceLevel` requires collating again. For encodings that reject runs
/// (CliNR and FourTwoTwoCode), the product also holds the modeled acceptance probability P(A|k)
/// (PrepareAcceptanceProbabilityPlot()).
////////////////////////////////////////////////////////////
struct FaultCountData {
    ////////////////////////////////////////////////////////////
    /// @brief Sampled observations, including counts.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> exact;

    ////////////////////////////////////////////////////////////
    /// @brief Dense fitted curve; may be range-loaded.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> fit;

    ////////////////////////////////////////////////////////////
    /// @brief k and normalized P(k) or P(k|A).
    ///
    /// Encodings with a signed acceptance projection condition on the signed accepted mass, so
    /// non-stabilizer channels can give negative P(k|A) entries; the entries sum to one.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> probability;

    ////////////////////////////////////////////////////////////
    /// @brief Confidence percentage used during collation.
    ////////////////////////////////////////////////////////////
    double confidenceLevel = 99;

    ////////////////////////////////////////////////////////////
    /// @brief True when probabilities condition on acceptance.
    ////////////////////////////////////////////////////////////
    bool conditional = false;

    ////////////////////////////////////////////////////////////
    /// @brief Full-support columns k, unconditional P(k), and fitted P(A|k).
    ///
    /// Empty for non-rejecting encodings. The acceptance model is a point
    /// estimate; its uncertainty is excluded from the logical confidence bands.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> acceptance = std::vector<std::vector<double>>(FAULT_COUNT_ACCEPTANCE_COLUMNS);

    ////////////////////////////////////////////////////////////
    /// @brief Sampled columns k, accepted proposals, and attempted proposals.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> acceptanceObservations =
        std::vector<std::vector<double>>(FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS);

    ////////////////////////////////////////////////////////////
    /// @brief Marks component probabilities averaged independently, so they cannot define a joint conditioning
    /// identity.
    ////////////////////////////////////////////////////////////
    bool averagedAcceptance = false;
};

////////////////////////////////////////////////////////////
/// @brief Averages diagnostic probabilities over available constituent grids.
///
/// Missing-support unconditional probabilities contribute zero; acceptance is
/// averaged only over constituents that contain that k. Does not pool trials or
/// assert that the averaged probabilities obey Bayes' conditioning identity.
///
/// @param tables Full-support k, P(k), P(A|k) tables from rejecting constituents.
/// @return Independently averaged diagnostic columns, or three empty columns.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> AverageAcceptanceDiagnostics(
    const std::vector<std::vector<std::vector<double>>>& tables);

////////////////////////////////////////////////////////////
/// @brief Atomically saves native-double tables with indexed column blocks (WriteFileAtomically()).
///
/// @param path Destination product; parent directories are created.
/// @param data Statistical tables and confidence metadata.
/// @throws std::runtime_error If a table is malformed or the temporary file cannot be created or written.
/// @throws std::filesystem::filesystem_error If the folder cannot be created or the temporary file cannot be renamed
///         onto @p path.
////////////////////////////////////////////////////////////
void WriteFaultCountData(const std::filesystem::path& path, const FaultCountData& data);

////////////////////////////////////////////////////////////
/// @brief Checks that a product is present, complete and written for a confidence level, without loading its tables.
///
/// Reads the header and table dimensions and checks that they account for the file size exactly, so a truncated,
/// padded or otherwise damaged product does not match.
///
/// @param path Collated product to inspect.
/// @param confidenceLevel Required confidence percentage.
/// @return True when the product is structurally complete and its confidence metadata matches.
////////////////////////////////////////////////////////////
bool FaultCountDataMatches(const std::filesystem::path& path, double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Loads exact/probability tables and an optional interval of the fitted curve.
///
/// Fitted coordinates are strictly increasing. Range reads preserve every
/// intervening value, including nonfinite ordinate gap markers.
///
/// @param path Product written by collation; missing products require recollation.
/// @param confidenceLevel Required confidence percentage; mismatches throw.
/// @param range Fit interval, including its immediate boundary neighbors; absent loads all.
/// @param readFit False loads only the small tables needed to choose a view interval.
/// @return Loaded exact, probability, and requested fitted tables.
/// @throws std::runtime_error If the product is missing, written for another confidence level, or damaged.
/// @throws std::invalid_argument If @p readFit holds, the fitted curve is nonempty and @p range is reversed.
////////////////////////////////////////////////////////////
FaultCountData ReadFaultCountData(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::optional<std::pair<double, double>> range = std::nullopt,
    bool readFit = true);

////////////////////////////////////////////////////////////
/// @brief Slices loaded fitted columns, retaining the immediate clipping neighbors.
///
/// @param fit Column-major fitted curve and uncertainty bounds.
/// @param range Requested fault-count interval, including adjacent clipping points.
/// @return Fitted columns restricted to the interval and its immediate neighbors.
/// @throws std::invalid_argument If @p range is reversed.
/// @throws std::runtime_error If the fitted columns differ in length.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> SliceFaultCountFit(
    const std::vector<std::vector<double>>& fit,
    std::pair<double, double> range);

////////////////////////////////////////////////////////////
/// @brief Reads only fitted columns, skipping exact/probability tables already loaded for plotting.
///
/// Includes neighboring clipping points.
///
/// @param path Collated product to read.
/// @param confidenceLevel Required confidence percentage.
/// @param range Requested fault-count interval, including adjacent clipping points.
/// @return Requested fitted columns with neighboring clipping points.
/// @throws std::runtime_error If the product is missing, written for another confidence level, or damaged.
/// @throws std::invalid_argument If the fitted curve is nonempty and @p range is reversed.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> ReadFaultCountFit(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::pair<double, double> range);

////////////////////////////////////////////////////////////
/// @brief Complements a fault-count expectation series in place.
///
/// This maps the mean column to `1 - mean` and, when present, flips the
/// lower/upper confidence interval columns consistently, clamping transformed values
/// to [0,1]. Expects mean in column 1 and bounds in columns 3 and 4; variance is unchanged.
///
/// @param[in,out] series Columnar fault-count series to complement.
////////////////////////////////////////////////////////////
void ComplementFaultCountExpectationSpace(std::vector<std::vector<double>>& series);

////////////////////////////////////////////////////////////
/// @brief Extracts integer fault-count coordinates from a collated series.
///
/// @param collatedSeries Collated columns with fault count in column 0.
/// @return Rounded integer fault-count grid in input order, or empty if any rounded value is negative.
////////////////////////////////////////////////////////////
std::vector<std::size_t> FaultCountGrid(const std::vector<std::vector<double>>& collatedSeries);

////////////////////////////////////////////////////////////
/// @brief Returns whether composite fault-count plots may be averaged across components.
///
/// Checks complete supports, exact/fit grids, conditioning and probability laws.
/// Rejecting constituents must also agree on unconditional P(k) and P(A|k).
/// Callers must supply every requested constituent and restrict aggregation to
/// linear averages; a display interval never changes eligibility.
///
/// @param components Complete concrete collation products in the requested group.
/// @return True when at least two complete products have compatible semantics.
////////////////////////////////////////////////////////////
bool CanAggregateFaultCountAcrossComponents(const std::vector<FaultCountData>& components);

////////////////////////////////////////////////////////////
/// @brief Aggregates component fault-count maps into the parent composite circuit key.
///
/// @param circuitConfig Parent circuit key.
/// @param estimators Estimators to aggregate.
/// @param confidenceLevel Confidence level used to reconstruct aggregate confidence intervals.
/// @param exactByEstimator Exact maps to update.
/// @param fitByEstimator Fit maps to update.
////////////////////////////////////////////////////////////
void AggregateCompositeFaultCountMaps(
    const std::string& circuitConfig,
    const std::vector<std::string>& estimators,
    double confidenceLevel,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        exactByEstimator,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator);

////////////////////////////////////////////////////////////
/// @brief Reads one collated fault-count product.
///
/// @param path Collated product to read.
/// @param confidenceLevel Required confidence percentage.
/// @param range Requested fault-count interval, including adjacent clipping points.
/// @param readFit Whether to load the fitted numeric columns.
/// @param readMetadata Whether to load exact and probability tables.
/// @return Loaded fault-count tables and product metadata.
/// @throws std::runtime_error If the product is missing, written for another confidence level, or damaged.
/// @throws std::invalid_argument If @p range is reversed.
////////////////////////////////////////////////////////////
FaultCountData ReadProduct(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::optional<std::pair<double, double>> range,
    bool readFit,
    bool readMetadata = true);

#endif  // FAULT_COUNT_DATA_HPP
