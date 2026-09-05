////////////////////////////////////////////////////////////
/// @file DataIO.hpp
/// @brief Circuit-layout persistence, tabular I/O, interpolation, and aggregation helpers.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef DATA_IO_HPP
#define DATA_IO_HPP

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Types.hpp>

#include <cstddef>
#include <filesystem>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Saves the circuit layout to a binary file.
///
/// Writes native size_t counts for cycles, operation entries, label bytes, qubits,
/// and coordinate dimensions, followed by the corresponding label bytes and native
/// uint16_t coordinates. Operation entries follow map iteration order. Creates parent
/// directories and replaces the destination; write failures after opening are not checked.
///
/// @param circuitLayout Circuit layout to serialize.
/// @param filePath Destination binary file path.
//////////////////////////////////////////////////////////////////////////////////////////////////
void SaveCircuitLayout(
    const CircuitLayout& circuitLayout,
    const std::filesystem::path& filePath);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Loads a previously saved circuit layout from file.
///
/// Expects a complete, trusted file in SaveCircuitLayout()'s native binary format.
/// Only opening is checked; truncated data and invalid counts are not validated.
///
/// @param filePath Source binary file path.
/// @return Deserialized circuit layout.
//////////////////////////////////////////////////////////////////////////////////////////////////
CircuitLayout LoadCircuitLayout(const std::filesystem::path& filePath);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Writes columnar data to a text file.
///
/// Writes tab-separated rows with round-trip double precision, replacing the destination.
/// Empty columns input leaves the file untouched; unequal column lengths throw.
///
/// @param filename Destination text file path.
/// @param columns Column-major data matrix to write.
//////////////////////////////////////////////////////////////////////////////////////////////////
void WriteData(
    const std::filesystem::path& filename,
    const std::vector<std::vector<double>>& columns);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Sorts numeric points and formats them as decade-grouped terminal columns.
/// Nonpositive points occupy a separate first column. Input values must be finite.
///
/// @param points Numeric points to format.
/// @param precision Digits of precision for formatted values.
/// @return Multiline string grouped by logarithmic decade.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::string FormatLogGroupedPointColumns(
    const std::vector<double>& points,
    int precision = 3);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Reads columnar data from a text file.
///
/// Reads whitespace-separated doubles from each line until extraction fails. Row widths
/// must match the first nonempty numeric row; trailing nonnumeric text is not rejected.
///
/// @param filename Source text file path.
/// @return Column-major data matrix.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::vector<std::vector<double>> ReadData(const std::filesystem::path& filename);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Interpolates data from a file to find values at a target x-coordinate.
///
/// Coordinates in the same QuantizeDouble lane return the stored row unchanged,
/// including singleton files. Other targets require two bracketing rows and use
/// linear interpolation independently for the mean, variance, and CI endpoints.
/// Rows are examined in file order; the first matching row or consecutive bracket wins.
///
/// @param filename Source text data file.
/// @param targetX Target x-coordinate.
/// @param xCol Column index containing x values.
/// @param yCol Column index containing central y values.
/// @param varianceCol Column index containing estimator variances.
/// @param yLowerCol Column index containing lower interval values.
/// @param yUpperCol Column index containing upper interval values.
/// @return Interpolated estimator statistics.
/// @throws std::runtime_error If the file cannot be read, required columns are
/// missing, or no matching row or interpolation bracket exists.
//////////////////////////////////////////////////////////////////////////////////////////////////
EstimatorStats InterpolateFromFile(
    const std::filesystem::path& filename,
    double targetX,
    std::size_t xCol = 0,
    std::size_t yCol = 1,
    std::size_t varianceCol = 2,
    std::size_t yLowerCol = 3,
    std::size_t yUpperCol = 4);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Restricts component matrices to their exactly shared x-values before aggregation.
///
/// Exact comparison prevents nearby but distinct physical points from being merged. Text data
/// written by @c WriteData round-trips with enough precision to preserve these double values.
///
/// @param componentResults Component id to columnar data matrix.
/// @param context Context prefix for validation errors.
/// @return Component matrices filtered to sorted shared x-values.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::unordered_map<std::string, std::vector<std::vector<double>>> RestrictComponentResultsToCommonXGrid(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    const std::string& context);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Validates an optional uncertainty-column index for x/mean data tables.
///
/// @param column Column index to validate, or -1 when absent.
/// @param numDataVectors Number of columns in the data matrix.
/// @param label Human-readable column label used in error messages.
/// @param context Caller label used as the error-message prefix.
/// @throws std::invalid_argument if @p column is less than -1, points at x/mean columns,
///         or is outside the available column range.
//////////////////////////////////////////////////////////////////////////////////////////////////
void ValidateUncertaintyColumn(
    int column,
    std::size_t numDataVectors,
    const std::string& label,
    const std::string& context);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Unweighted average of component data on their exactly shared x-values.
///
/// Estimator uncertainty is propagated through the average. When multiple components are
/// present, the returned uncertainty also includes the estimated dispersion between their
/// underlying means after subtracting the average uncertainty already carried by the component
/// estimators. Lower and upper confidence widths are propagated separately.
/// This assumes independent component estimates and uses a normal-equivalent interval
/// approximation, with returned CI endpoints clipped to [0, 1]. A single component is
/// returned unchanged without validation. Without uncertainty columns, only arithmetic
/// averaging is performed.
///
/// @param perKeyData Data matrices keyed by component identifier.
/// @param uncertaintyColumns Tuple of {variance column, lower-CI column, upper-CI column}.
///        Use -1 for any absent entry. Column 0 is assumed to be x and column 1 the mean
///        when uncertainty propagation is requested.
/// @param confidenceLevel Confidence level used to decompose CI-only inputs and reconstruct
///        aggregate confidence intervals.
/// @return Averaged matrix with propagated uncertainty columns when requested.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::vector<std::vector<double>> UniformAverageKeyedDataVectors(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& perKeyData,
    std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
    double confidenceLevel = 95.0);

#endif  // DATA_IO_HPP
