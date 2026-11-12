////////////////////////////////////////////////////////////
/// @file Numeric.hpp
/// @brief Numeric formatting, quantization, hashing templates, and matrix-column helpers.
///
/// Centralizes scalar formatting, quantized numeric keys and matrix utilities
/// used throughout the simulation. Header templates also provide hash support
/// for compound keys.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NUMERIC_HPP
#define NUMERIC_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct ProjectHash
/// @brief Project-owned hash customization, forwarding scalar and user-defined keys to std::hash.
///
/// Compound standard-library keys specialize this template to avoid adding
/// nonconforming specializations to namespace std. Containers opt in explicitly: unordered containers keyed by
/// coordinates, Pauli operators or Pauli eigenstates name it, as in
/// `std::unordered_map<QubitCoordinates, Value, ProjectHash<QubitCoordinates>>`, and custom encodings, decoders and
/// simulator callers must use the same container types in overridden signatures.
///
/// @tparam T Key type.
////////////////////////////////////////////////////////////
template <typename T>
struct ProjectHash : std::hash<T> {};

////////////////////////////////////////////////////////////
/// @brief Project hash for std::pair.
///
/// Enables common pair keys, such as coordinate/value combinations, to be used
/// in unordered containers.
///
/// @tparam T First element type.
/// @tparam U Second element type.
////////////////////////////////////////////////////////////
template <typename T, typename U>
struct ProjectHash<std::pair<T, U>> {
    ////////////////////////////////////////////////////////////
    /// @brief Combines hashes of a pair's elements.
    ///
    /// @param p Pair to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const std::pair<T, U>& p) const {
      std::size_t h1 = ProjectHash<T>{}(p.first);
      std::size_t h2 = ProjectHash<U>{}(p.second);
      return h1 ^ (h2 << 1);
    }
};

////////////////////////////////////////////////////////////
/// @brief Additive constant of the hash-combine step in the project hashes, 2^32 divided by the golden ratio.
////////////////////////////////////////////////////////////
inline constexpr std::size_t HASH_COMBINE_CONSTANT = 0x9e3779b9;

////////////////////////////////////////////////////////////
/// @brief Project hash for std::vector.
///
/// Combines element hashes with a standard hash-combine pattern so coordinate
/// vectors and similar keys can be stored in unordered containers.
///
/// @tparam T Element type.
////////////////////////////////////////////////////////////
template <typename T>
struct ProjectHash<std::vector<T>> {
    ////////////////////////////////////////////////////////////
    /// @brief Combines hashes of all vector elements.
    ///
    /// @param v Vector to hash.
    /// @return Combined hash value.
    ////////////////////////////////////////////////////////////
    std::size_t operator()(const std::vector<T>& v) const noexcept {
      std::size_t seed = v.size();
      for (const auto& i : v) {
        seed ^= ProjectHash<T>()(i) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
      }
      return seed;
    }
};

////////////////////////////////////////////////////////////
/// @brief Overloads the < operator for comparing two different vector element types.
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
/// @brief Overloads the > operator for comparing two different vector element types.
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
/// @brief Absolute spacing used when mapping IEEE 754 (Institute of Electrical and Electronics Engineers
///        floating-point standard) doubles to stable integer cache keys.
///
/// IEEE 754 is the floating-point standard of the Institute of Electrical and Electronics Engineers (IEEE).
////////////////////////////////////////////////////////////
inline constexpr double DOUBLE_CACHE_QUANTUM = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Exponent field of a binary64 double; all exponent bits set marks an infinity or NaN (not a number).
///
/// Bit tests against this mask stay valid when fast-math flags let the compiler assume finite values.
////////////////////////////////////////////////////////////
inline constexpr std::uint64_t DOUBLE_EXPONENT_FIELD = 0x7ff0000000000000ULL;

////////////////////////////////////////////////////////////
/// @brief Starting value of the 64-bit FNV-1a (Fowler-Noll-Vo) hash.
////////////////////////////////////////////////////////////
inline constexpr std::uint64_t FNV1A_64_OFFSET_BASIS = 14695981039346656037ULL;

////////////////////////////////////////////////////////////
/// @brief Multiplier of the 64-bit FNV-1a (Fowler-Noll-Vo) hash.
////////////////////////////////////////////////////////////
inline constexpr std::uint64_t FNV1A_64_PRIME = 1099511628211ULL;

////////////////////////////////////////////////////////////
/// @brief Continues a 64-bit FNV-1a (Fowler-Noll-Vo) hash over a run of bytes.
///
/// Each byte, read as an unsigned value, is combined into the running hash with an exclusive or, and the result is
/// multiplied by FNV1A_64_PRIME. Passing each result as @p hash of the next call hashes data that arrives in
/// several chunks to the same value as one call over all of it. The hash detects accidental changes and gives no
/// protection against deliberate collisions.
///
/// @param bytes Bytes to hash, in order.
/// @param hash Running hash; FNV1A_64_OFFSET_BASIS starts a new one.
/// @return Hash after all of @p bytes.
////////////////////////////////////////////////////////////
std::uint64_t HashFnv1a64(std::string_view bytes, std::uint64_t hash = FNV1A_64_OFFSET_BASIS);

////////////////////////////////////////////////////////////
/// @brief Continues a 64-bit FNV-1a (Fowler-Noll-Vo) hash over the bytes from a stream's position to its end.
///
/// Reads @p input in chunks and hashes them as the byte overload does. On return the stream is at its end with
/// its end-of-file and fail flags set; clear them before seeking.
///
/// @param input Stream whose remaining bytes are consumed.
/// @param hash Running hash; FNV1A_64_OFFSET_BASIS starts a new one.
/// @return Hash after the remaining bytes.
/// @throws std::runtime_error If reading fails before the end of the stream.
////////////////////////////////////////////////////////////
std::uint64_t HashFnv1a64(std::istream& input, std::uint64_t hash = FNV1A_64_OFFSET_BASIS);

////////////////////////////////////////////////////////////
/// @brief Continues a 64-bit FNV-1a (Fowler-Noll-Vo) hash over the eight bytes of an unsigned integer.
///
/// The bytes are taken least significant first, independently of the machine's byte order.
///
/// @param value Integer to hash.
/// @param hash Running hash; FNV1A_64_OFFSET_BASIS starts a new one.
/// @return Hash after the eight bytes of @p value.
////////////////////////////////////////////////////////////
std::uint64_t HashFnv1a64Word(std::uint64_t value, std::uint64_t hash = FNV1A_64_OFFSET_BASIS);

////////////////////////////////////////////////////////////
/// @brief Continues a 64-bit FNV-1a (Fowler-Noll-Vo) hash over the bit pattern of a double.
///
/// Hashes the binary64 bit pattern with HashFnv1a64Word(); -0.0 is hashed as 0.0, so equal values give equal
/// hashes.
///
/// @param value Value to hash.
/// @param hash Running hash; FNV1A_64_OFFSET_BASIS starts a new one.
/// @return Hash after the bit pattern of @p value.
////////////////////////////////////////////////////////////
std::uint64_t HashFnv1a64Double(double value, std::uint64_t hash = FNV1A_64_OFFSET_BASIS);

////////////////////////////////////////////////////////////
/// @brief Derives a reproducible 64-bit seed from an identity text.
///
/// Hashes the bytes of @p identity with HashFnv1a64(), so the same text gives the same seed on every machine and in
/// every process. Generated channels and circuits seed std::mt19937_64 with the seed of their canonical identifier;
/// different generated variants use different identity texts.
///
/// @param identity Canonical identity text of the generated object.
/// @return 64-bit FNV-1a (Fowler-Noll-Vo) hash of @p identity.
////////////////////////////////////////////////////////////
std::uint64_t DeriveSeed(const std::string& identity);

////////////////////////////////////////////////////////////
/// @brief Draws a uniform double in [0, 1) from one engine output.
///
/// Uses the top 53 bits of one std::mt19937_64 output, whose sequence the C++ standard fixes, scaled exactly by
/// 2^-53. Unlike the standard distributions, the result is the same with every standard library.
///
/// @param engine Engine to draw from; advanced by one output.
/// @return Multiple of 2^-53 in [0, 1).
////////////////////////////////////////////////////////////
double DrawUnitInterval(std::mt19937_64& engine);

////////////////////////////////////////////////////////////
/// @brief Computes the natural logarithm with the same bits on every platform.
///
/// Uses only operations that IEEE 754 requires to be correctly rounded or exact: std::frexp splits @p x into
/// m 2^e with m in [sqrt(1/2), sqrt(2)); with f = m - 1 and s = f / (2 + f), log(m) = 2 atanh(s) is evaluated as
/// f - (f^2/2 - s (f^2/2 + R)), where R = sum over k = 1..11 of 2 s^(2k) / (2k + 1) by Horner's rule (the first
/// omitted term is below 2^-60 relative); e ln 2 is added with the fdlibm two-part split of ln 2. The evaluation order
/// is fixed, and the definition in Numeric.cpp is compiled without contraction into fused multiply-adds. The result
/// is within one or two units in the last place of a correctly rounded logarithm.
///
/// @param x Positive finite argument, subnormal values included.
/// @return Natural logarithm of @p x.
/// @throws std::invalid_argument If @p x is not positive or not finite.
////////////////////////////////////////////////////////////
double PortableLog(double x);

////////////////////////////////////////////////////////////
/// @brief Draws a standard normal value with the Marsaglia polar method, with the same bits on every platform.
///
/// Draws u = 2 DrawUnitInterval() - 1 and v = 2 DrawUnitInterval() - 1 until s = u^2 + v^2 lies in (0, 1), then
/// returns u sqrt(-2 PortableLog(s) / s) and discards the second normal value, so the function keeps no state. Only
/// correctly rounded operations are used, so the value depends on the engine output alone.
///
/// @param engine Engine to draw from; advanced by two outputs for each attempt.
/// @return Finite standard normal value.
////////////////////////////////////////////////////////////
double DrawStandardNormal(std::mt19937_64& engine);

////////////////////////////////////////////////////////////
/// @brief Draws an index uniformly from [0, @p count) without modulo bias.
///
/// Rejects engine outputs at or above the largest multiple of @p count that fits in 2^64 values and reduces the
/// accepted output modulo @p count, so every index has the same probability. Rejected outputs are redrawn from the
/// same engine, so the result stays reproducible.
///
/// @param engine Engine to draw from; advanced by one or more outputs.
/// @param count Number of indices.
/// @return Index in [0, @p count).
/// @throws std::invalid_argument If @p count is zero.
////////////////////////////////////////////////////////////
std::size_t DrawIndex(std::mt19937_64& engine, std::size_t count);

////////////////////////////////////////////////////////////
/// @brief Converts an integral value after checking that it fits the target type.
///
/// @tparam Target Integral destination type, excluding bool.
/// @tparam Source Integral source type, excluding bool.
/// @param value Value to convert.
/// @param context Caller label used in overflow messages.
/// @return @p value represented as @p Target.
/// @throws std::overflow_error If @p value is outside the representable range of @p Target.
/// @hidecallergraph
////////////////////////////////////////////////////////////
template <typename Target, typename Source>
Target CheckedIntegerCast(const Source value, const std::string& context) {
  static_assert(std::is_integral_v<Target>, "CheckedIntegerCast target must be integral");
  static_assert(std::is_integral_v<Source>, "CheckedIntegerCast source must be integral");
  static_assert(!std::is_same_v<std::remove_cv_t<Target>, bool>, "CheckedIntegerCast target must not be bool");
  static_assert(!std::is_same_v<std::remove_cv_t<Source>, bool>, "CheckedIntegerCast source must not be bool");

  using TargetLimits = std::numeric_limits<Target>;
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
/// @throws std::invalid_argument If the value is not finite.
/// @throws std::out_of_range If the scaled value cannot be represented as std::int64_t.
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
/// @brief Distance below one under which value formatting adds digits, so the text stays distinguishable from one.
////////////////////////////////////////////////////////////
inline constexpr double NEAR_UNITY_FORMAT_THRESHOLD = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Number of decimal digits of NEAR_UNITY_FORMAT_THRESHOLD below one; digits beyond these are added.
////////////////////////////////////////////////////////////
inline constexpr int NEAR_UNITY_FORMAT_THRESHOLD_DIGITS = 3;

////////////////////////////////////////////////////////////
/// @brief Distance below one at or under which value formatting adds no digits.
////////////////////////////////////////////////////////////
inline constexpr double NEAR_UNITY_FORMAT_TOLERANCE = 1e-12;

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
