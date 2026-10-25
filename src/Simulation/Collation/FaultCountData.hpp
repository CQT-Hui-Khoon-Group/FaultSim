////////////////////////////////////////////////////////////
/// @file FaultCountData.hpp
/// @brief Indexed numeric collation products for fault-count plotting.
///
/// Stores the exact observations, fitted curves and fault probabilities produced
/// by collation. Indexed table reads and shared-fit references let visualization
/// load the required interval without repeating statistical processing.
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
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Complete statistical inputs for one estimator, context and physical parameter.
///
/// Columns retain the collation conventions: k, mean, variance, lower/upper
/// confidence bounds, and accepted-trial count for exact observations.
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
    /// Rejecting collation conditions on the signed accepted mass, so non-stabilizer channels
    /// can give negative P(k|A) entries; the entries still sum to one.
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
    /// @brief Relative product path for a collation-proven shared fit; empty owns its fit.
    ////////////////////////////////////////////////////////////
    std::string fitSource = {};

    ////////////////////////////////////////////////////////////
    /// @brief Full-support columns k, unconditional P(k), and fitted P(A|k).
    ///
    /// Empty for non-rejecting encodings. The acceptance model is a point
    /// estimate; its uncertainty is excluded from the logical confidence bands.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> acceptance = std::vector<std::vector<double>>(3);

    ////////////////////////////////////////////////////////////
    /// @brief Sampled columns k, accepted proposals, and attempted proposals.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> acceptanceObservations = std::vector<std::vector<double>>(3);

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
/// @brief Context-owned immutable shared fits, keyed by source and confidence level.
///
/// The mutex protects future registration only; readers never hold it during I/O.
////////////////////////////////////////////////////////////
using FaultCountFitCache = std::pair<
    std::mutex,
    std::map<std::pair<std::filesystem::path, double>, std::shared_future<std::vector<std::vector<double>>>>>;

////////////////////////////////////////////////////////////
/// @brief Atomically saves native-double tables with indexed column blocks.
///
/// @param path Destination product; parent directories are created.
/// @param data Statistical tables and confidence metadata.
/// @throws std::runtime_error If a table is malformed or publication fails.
////////////////////////////////////////////////////////////
void WriteFaultCountData(const std::filesystem::path& path, const FaultCountData& data);

////////////////////////////////////////////////////////////
/// @brief Checks product presence and confidence metadata without loading numeric tables.
///
/// @param path Collated product to inspect.
/// @param confidenceLevel Required confidence percentage.
/// @return True when the product exists and its confidence metadata matches.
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
/// @param cache Optional context-scoped cache for shared fitted sources.
/// @return Loaded exact, probability, and requested fitted tables.
////////////////////////////////////////////////////////////
FaultCountData ReadFaultCountData(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::optional<std::pair<double, double>> range = std::nullopt,
    bool readFit = true,
    FaultCountFitCache* cache = nullptr);

////////////////////////////////////////////////////////////
/// @brief Slices loaded fitted columns, retaining the immediate clipping neighbors.
///
/// @param fit Column-major fitted curve and uncertainty bounds.
/// @param range Requested fault-count interval, including adjacent clipping points.
/// @return Fitted columns restricted to the interval and its immediate neighbors.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> SliceFaultCountFit(
    const std::vector<std::vector<double>>& fit,
    std::pair<double, double> range);

////////////////////////////////////////////////////////////
/// @brief Reads only fitted columns, skipping exact/probability tables already loaded for plotting.
///
/// Includes neighboring clipping points and follows at most one shared-fit reference.
///
/// @param path Path of the artifact to read or write.
/// @param confidenceLevel Required confidence percentage.
/// @param range Requested fault-count interval, including adjacent clipping points.
/// @return Requested fitted columns with neighboring clipping points.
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
/// @brief Returns whether all component plot series share the same fault-count grid.
///
/// @param seriesByComponent Plot series keyed by component circuit.
/// @param componentsWithData Components expected to provide data.
/// @return True when at least one listed component is present and all present components
///         have the same nonempty grid. Missing components are skipped.
////////////////////////////////////////////////////////////
bool ComponentFaultCountGridsAlign(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& seriesByComponent,
    const std::vector<std::string>& componentsWithData);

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
/// @param confidenceLevel Confidence level used to reconstruct aggregate CIs.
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
/// @brief Reads one product and, if requested, one nonrecursive shared fitted source.
///
/// @param path Path of the artifact to read or write.
/// @param confidenceLevel Required confidence percentage.
/// @param range Requested fault-count interval, including adjacent clipping points.
/// @param readFit Whether to load the fitted numeric columns.
/// @param follow Whether to follow one shared-fit reference.
/// @param readMetadata Whether to load exact and probability tables.
/// @param cache Optional shared-fit cache; null disables reuse.
/// @return Loaded fault-count tables and product metadata.
////////////////////////////////////////////////////////////
FaultCountData ReadProduct(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::optional<std::pair<double, double>> range,
    bool readFit,
    bool follow,
    bool readMetadata = true,
    FaultCountFitCache* cache = nullptr);

#endif  // FAULT_COUNT_DATA_HPP
