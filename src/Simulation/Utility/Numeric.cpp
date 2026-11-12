////////////////////////////////////////////////////////////
/// @file Numeric.cpp
/// @brief Numeric formatting, quantization, and matrix-column helpers.
///
/// Centralizes scalar formatting, quantized numeric keys and matrix utilities
/// used throughout the simulation. Header templates also provide hash support
/// for compound keys.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Numeric.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

////////////////////////////////////////////////////////////
/// @brief Bytes read per chunk when hashing a stream.
////////////////////////////////////////////////////////////
static constexpr std::size_t HASH_STREAM_CHUNK_BYTES = 65536;

////////////////////////////////////////////////////////////
/// @brief sqrt(1/2) rounded to nearest; PortableLog() doubles mantissas below it.
////////////////////////////////////////////////////////////
static constexpr double PORTABLE_LOG_SQRT_HALF = 0x1.6a09e667f3bcdp-1;

////////////////////////////////////////////////////////////
/// @brief High part of ln 2 from fdlibm; its trailing zero bits make exponent multiples exact.
////////////////////////////////////////////////////////////
static constexpr double PORTABLE_LOG_LN2_HIGH = 0x1.62e42feep-1;

////////////////////////////////////////////////////////////
/// @brief Low part of ln 2 from fdlibm, ln 2 minus PORTABLE_LOG_LN2_HIGH.
////////////////////////////////////////////////////////////
static constexpr double PORTABLE_LOG_LN2_LOW = 0x1.a39ef35793c76p-33;

////////////////////////////////////////////////////////////
/// @brief Coefficients 2/(2k+1), k = 1..11, of the series 2 atanh(s) = 2s + s * sum_k 2 s^(2k) / (2k+1).
////////////////////////////////////////////////////////////
static constexpr std::array<double, 11> PORTABLE_LOG_SERIES_COEFFICIENTS = {
    2.0 / 3.0,
    2.0 / 5.0,
    2.0 / 7.0,
    2.0 / 9.0,
    2.0 / 11.0,
    2.0 / 13.0,
    2.0 / 15.0,
    2.0 / 17.0,
    2.0 / 19.0,
    2.0 / 21.0,
    2.0 / 23.0};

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

std::uint64_t HashFnv1a64(std::string_view bytes, std::uint64_t hash) {
  for (const char byte : bytes) {
    hash = (hash ^ static_cast<unsigned char>(byte)) * FNV1A_64_PRIME;
  }
  return hash;
}

std::uint64_t HashFnv1a64(std::istream& input, std::uint64_t hash) {
  std::array<char, HASH_STREAM_CHUNK_BYTES> buffer;
  while (input.read(buffer.data(), buffer.size()) || input.gcount()) {
    hash = HashFnv1a64(std::string_view(buffer.data(), static_cast<std::size_t>(input.gcount())), hash);
  }
  if (input.bad() || !input.eof()) {
    throw std::runtime_error("HashFnv1a64: reading the hashed stream failed before its end.");
  }
  return hash;
}

std::uint64_t HashFnv1a64Word(std::uint64_t value, std::uint64_t hash) {
  std::array<char, sizeof(value)> bytes;
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    bytes[index] = static_cast<char>((value >> (CHAR_BIT * index)) & UCHAR_MAX);
  }
  return HashFnv1a64(std::string_view(bytes.data(), bytes.size()), hash);
}

std::uint64_t HashFnv1a64Double(double value, std::uint64_t hash) {
  return HashFnv1a64Word(std::bit_cast<std::uint64_t>((value == 0.0) ? 0.0 : value), hash);
}

std::uint64_t DeriveSeed(const std::string& identity) {
  return HashFnv1a64(identity);
}

double DrawUnitInterval(std::mt19937_64& engine) {
  constexpr int mantissaBits = std::numeric_limits<double>::digits;
  constexpr int discardedBits = std::numeric_limits<std::uint64_t>::digits - mantissaBits;
  return std::ldexp(static_cast<double>(engine() >> discardedBits), -mantissaBits);
}

double PortableLog(double x) {
  if (!(x > 0.0) || !std::isfinite(x)) {
    throw std::invalid_argument("PortableLog: the argument must be positive and finite.");
  }
  int exponent = 0;
  double mantissa = std::frexp(x, &exponent);
  if (mantissa < PORTABLE_LOG_SQRT_HALF) {
    mantissa *= 2.0;
    --exponent;
  }
  const double offset = mantissa - 1.0;
  const double ratio = offset / (2.0 + offset);
  const double ratioSquare = ratio * ratio;
  double series = PORTABLE_LOG_SERIES_COEFFICIENTS.back();
  for (std::size_t index = PORTABLE_LOG_SERIES_COEFFICIENTS.size() - 1; index > 0; --index) {
    series = PORTABLE_LOG_SERIES_COEFFICIENTS[index - 1] + ratioSquare * series;
  }
  const double seriesTail = ratioSquare * series;
  const double halfOffsetSquare = 0.5 * offset * offset;
  const double scale = static_cast<double>(exponent);
  return scale * PORTABLE_LOG_LN2_HIGH -
      ((halfOffsetSquare - (ratio * (halfOffsetSquare + seriesTail) + scale * PORTABLE_LOG_LN2_LOW)) - offset);
}

double DrawStandardNormal(std::mt19937_64& engine) {
  double first = 0.0;
  double second = 0.0;
  double radiusSquare = 0.0;
  do {
    first = 2.0 * DrawUnitInterval(engine) - 1.0;
    second = 2.0 * DrawUnitInterval(engine) - 1.0;
    radiusSquare = first * first + second * second;
  } while (radiusSquare >= 1.0 || radiusSquare == 0.0);
  return first * std::sqrt(-2.0 * PortableLog(radiusSquare) / radiusSquare);
}

std::size_t DrawIndex(std::mt19937_64& engine, std::size_t count) {
  if (count == 0) {
    throw std::invalid_argument("DrawIndex: count must be positive.");
  }
  constexpr std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
  const auto range = static_cast<std::uint64_t>(count);
  // excess = 2^64 mod range; outputs in the top excess values would make the lowest indices more likely.
  const std::uint64_t excess = (maximum % range + 1) % range;
  std::uint64_t value = engine();
  if (excess != 0) {
    const std::uint64_t acceptedLimit = maximum - excess + 1;
    while (value >= acceptedLimit) {
      value = engine();
    }
  }
  return static_cast<std::size_t>(value % range);
}

std::string ToScientificString(double value, int precision) {
  int adjustedPrecision = precision;
  if (value > 0.0 && value < 1.0) {
    const double deltaFromUnity = 1.0 - value;
    if (deltaFromUnity > NEAR_UNITY_FORMAT_TOLERANCE && deltaFromUnity < NEAR_UNITY_FORMAT_THRESHOLD) {
      const int minimumPrecision =
          std::ceil(-std::log10(deltaFromUnity)) + precision - NEAR_UNITY_FORMAT_THRESHOLD_DIGITS;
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
