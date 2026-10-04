////////////////////////////////////////////////////////////
/// @file Numeric.cpp
/// @brief Numeric formatting, quantization, and matrix-column helpers.
///
/// Centralizes scalar formatting, quantized numeric keys and matrix utilities
/// used throughout the simulation. Header templates also provide hash support
/// for compound keys without defining a separate numerical backend.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

std::int64_t QuantizeDouble(double value) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument("QuantizeDouble: value must be finite");
  }
  const double scaled = value / DOUBLE_CACHE_QUANTUM;
  // The positive int64 limit rounds to 2^63 as a double; that endpoint is
  // excluded. The negative endpoint is exactly representable and valid.
  const double limit = std::ldexp(1.0, 63);
  if (!std::isfinite(scaled) || scaled >= limit || scaled < -limit) {
    throw std::out_of_range("QuantizeDouble: quantized value exceeds int64 range");
  }
  return std::llround(scaled);
}

double RepresentativeDouble(std::int64_t lane) {
  return lane * DOUBLE_CACHE_QUANTUM;
}

std::string ToScientificString(double value, int precision) {
  constexpr double unityTolerance = 1e-12;
  constexpr double nearUnityThreshold = 1e-3;
  int adjustedPrecision = precision;
  if (value > 0.0 && value < 1.0) {
    const double deltaFromUnity = 1.0 - value;
    if (deltaFromUnity > unityTolerance && deltaFromUnity < nearUnityThreshold) {
      const int minimumPrecision = std::ceil(-std::log10(deltaFromUnity)) + precision - 3;
      adjustedPrecision = std::max(precision, minimumPrecision);
    }
  }
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(adjustedPrecision) << value;
  return stream.str();
}

std::string ToFixedPrecisionString(double value, int precision) {
  const int p = std::max(0, precision);
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(p) << value;
  return stream.str();
}

std::vector<std::vector<double>> ExtractColumns(
    const std::vector<std::vector<double>>& columns,
    const std::vector<std::size_t>& columnIndices) {
  std::vector<std::vector<double>> extractedColumns;
  extractedColumns.reserve(columnIndices.size());
  for (const auto columnIndex : columnIndices) {
    if (columnIndex >= columns.size()) {
      throw std::out_of_range(
          "ExtractColumns: requested column index " + std::to_string(columnIndex) + " exceeds column count " +
          std::to_string(columns.size()) + ".");
    }
    extractedColumns.push_back(columns[columnIndex]);
  }
  return extractedColumns;
}
