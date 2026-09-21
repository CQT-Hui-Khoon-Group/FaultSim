////////////////////////////////////////////////////////////
/// @file Numeric.hpp
/// @brief Numeric formatting, quantization, hashing templates, and matrix-column helpers.
///
/// Centralizes scalar formatting, quantized numeric keys and matrix utilities
/// used throughout the simulation. Header templates also provide hash support
/// for compound keys without defining a separate numerical backend.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NUMERIC_HPP
#define NUMERIC_HPP

#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Hash specialization for std::pair.
///
/// Enables common pair keys, such as coordinate/value combinations, to be used
/// in unordered containers.
////////////////////////////////////////////////////////////
template <typename T, typename U>
struct std::hash<std::pair<T, U>> {
    ////////////////////////////////////////////////////////////
    /// @brief Combines hashes of a pair's elements.
    ///
    /// @param p Pair to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const std::pair<T, U>& p) const {
      std::size_t h1 = std::hash<T>{}(p.first);
      std::size_t h2 = std::hash<U>{}(p.second);
      return h1 ^ (h2 << 1);
    }
};

////////////////////////////////////////////////////////////
/// @brief Hash specialization for std::vector.
///
/// Combines element hashes with a standard hash-combine pattern so coordinate
/// vectors and similar keys can be stored in unordered containers.
////////////////////////////////////////////////////////////
template <typename T>
struct std::hash<std::vector<T>> {
    ////////////////////////////////////////////////////////////
    /// @brief Combines hashes of all vector elements.
    ///
    /// @param v Vector to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const std::vector<T>& v) const noexcept {
      std::size_t seed = v.size();
      for (auto i : v) {
        seed ^= std::hash<T>()(i) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
      }
      return seed;
    }
};

////////////////////////////////////////////////////////////
/// @brief Overload the < operator for comparing two different vector element types.
///
/// @param v1 Left-hand vector.
/// @param v2 Right-hand vector.
/// @return True if @p v1 is lexicographically less than @p v2.
////////////////////////////////////////////////////////////
template <typename T1, typename T2>
inline bool operator<(const std::vector<T1>& v1, const std::vector<T2>& v2) {
  std::size_t minSize = std::min(v1.size(), v2.size());
  for (std::size_t i = 0; i < minSize; ++i) {
    if (v1[i] < v2[i]) {
      return true;
    }
    if (v1[i] > v2[i]) {
      return false;
    }
  }
  return v1.size() < v2.size();
}

////////////////////////////////////////////////////////////
/// @brief Overload the > operator for comparing two different vector element types.
///
/// @param v1 Left-hand vector.
/// @param v2 Right-hand vector.
/// @return True if @p v1 is lexicographically greater than @p v2.
////////////////////////////////////////////////////////////
template <typename T1, typename T2>
inline bool operator>(const std::vector<T1>& v1, const std::vector<T2>& v2) {
  std::size_t minSize = std::min(v1.size(), v2.size());
  for (std::size_t i = 0; i < minSize; ++i) {
    if (v1[i] > v2[i]) {
      return true;
    }
    if (v1[i] < v2[i]) {
      return false;
    }
  }
  return v1.size() > v2.size();
}

////////////////////////////////////////////////////////////
/// @brief Absolute spacing used when mapping IEEE-754 doubles to stable integer cache keys.
////////////////////////////////////////////////////////////
inline constexpr double DOUBLE_CACHE_QUANTUM = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Converts an integral value after checking that it fits the target type.
///
/// @tparam Target Integral destination type, excluding bool.
/// @tparam Source Integral source type, excluding bool.
/// @param value Value to convert.
/// @param context Caller label used in overflow messages.
/// @return @p value represented as @p Target.
/// @throws std::overflow_error if @p value is outside the representable range of @p Target.
/// @hidecallergraph
////////////////////////////////////////////////////////////
template <typename Target, typename Source>
Target CheckedIntegerCast(const Source value, const std::string& context) {
  static_assert(std::is_integral_v<Target>, "CheckedIntegerCast target must be integral");
  static_assert(std::is_integral_v<Source>, "CheckedIntegerCast source must be integral");
  static_assert(!std::is_same_v<std::remove_cv_t<Target>, bool>, "CheckedIntegerCast target must not be bool");
  static_assert(!std::is_same_v<std::remove_cv_t<Source>, bool>, "CheckedIntegerCast source must not be bool");

  ////////////////////////////////////////////////////////////
  /// @brief Representable bounds of the destination integer type.
  ////////////////////////////////////////////////////////////
  using TargetLimits = std::numeric_limits<Target>;

  ////////////////////////////////////////////////////////////
  /// @brief Representable bounds of the source integer type.
  ////////////////////////////////////////////////////////////
  using SourceLimits = std::numeric_limits<Source>;

  if constexpr (std::is_signed_v<Source> && std::is_unsigned_v<Target>) {
    if (value < 0) {
      throw std::overflow_error(context + ": value is negative and cannot fit the unsigned destination type");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Unsigned source type used to compare a nonnegative value with the destination bound.
    ////////////////////////////////////////////////////////////
    using UnsignedSource = std::make_unsigned_t<Source>;
    if constexpr (sizeof(Target) < sizeof(Source)) {
      if (static_cast<UnsignedSource>(value) > static_cast<UnsignedSource>(TargetLimits::max())) {
        throw std::overflow_error(context + ": value exceeds destination type range");
      }
    }
  } else if constexpr (std::is_unsigned_v<Source> && std::is_signed_v<Target>) {
    if constexpr (sizeof(Target) <= sizeof(Source)) {
      if (value > static_cast<Source>(TargetLimits::max())) {
        throw std::overflow_error(context + ": value exceeds destination type range");
      }
    }
  } else if constexpr (std::is_signed_v<Source> && std::is_signed_v<Target>) {
    if constexpr (TargetLimits::lowest() > SourceLimits::lowest()) {
      if (value < static_cast<Source>(TargetLimits::lowest())) {
        throw std::overflow_error(context + ": value is below destination type range");
      }
    }
    if constexpr (TargetLimits::max() < SourceLimits::max()) {
      if (value > static_cast<Source>(TargetLimits::max())) {
        throw std::overflow_error(context + ": value exceeds destination type range");
      }
    }
  } else {
    if constexpr (TargetLimits::max() < SourceLimits::max()) {
      if (value > static_cast<Source>(TargetLimits::max())) {
        throw std::overflow_error(context + ": value exceeds destination type range");
      }
    }
  }

  return static_cast<Target>(value);
}

////////////////////////////////////////////////////////////
/// @brief Maps a double to a discrete lane suitable as an unordered_map / unordered_set key.
///
/// @param value Finite scalar.
/// @return Signed lane index.
/// @pre The scaled value must fit std::int64_t; range and finiteness are not checked.
////////////////////////////////////////////////////////////
std::int64_t QuantizeDouble(double value);

////////////////////////////////////////////////////////////
/// @brief Canonical double aligned to the quantization grid for a lane.
///
/// @param lane Index returned by QuantizeDouble.
/// @return Representative scalar for the lane.
////////////////////////////////////////////////////////////
double RepresentativeDouble(std::int64_t lane);

////////////////////////////////////////////////////////////
/// @brief Min-priority queue helper type.
////////////////////////////////////////////////////////////
template <typename T>
using min_priority_queue = std::priority_queue<T, std::vector<T>, std::greater<T>>;

////////////////////////////////////////////////////////////
/// @brief Converts a double value to scientific notation text.
///
/// @param value The double value to convert.
/// @param precision Requested mantissa decimal places. Precision may increase for
///        values just below one to preserve their difference from one.
/// @return Scientific notation string.
////////////////////////////////////////////////////////////
std::string ToScientificString(double value, int precision = 3);

////////////////////////////////////////////////////////////
/// @brief Formats a double in fixed-point notation.
///
/// @param value The value to format.
/// @param precision Number of fraction digits.
/// @return Fixed-point string.
////////////////////////////////////////////////////////////
std::string ToFixedPrecisionString(double value, int precision = 1);

////////////////////////////////////////////////////////////
/// @brief Extracts selected columns from aligned columnar data.
///
/// @param columns Input aligned columnar matrix.
/// @param columnIndices Zero-based indices of columns to extract.
/// @return Projected column matrix.
/// @throws std::out_of_range If any requested index is outside the input vector.
////////////////////////////////////////////////////////////
std::vector<std::vector<double>> ExtractColumns(
    const std::vector<std::vector<double>>& columns,
    const std::vector<std::size_t>& columnIndices);

#endif  // NUMERIC_HPP
