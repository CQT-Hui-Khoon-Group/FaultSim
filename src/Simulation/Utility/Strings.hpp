////////////////////////////////////////////////////////////
/// @file Strings.hpp
/// @brief Identifier parsing, string splitting, joining, and filename sanitizing helpers.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef STRINGS_HPP
#define STRINGS_HPP

#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Parses a parameterized identifier string into type and arguments.
///
/// Removes whitespace and extracts text between the first opening and last closing
/// delimiter. Any accepted suffix is retained in the root; nesting is not validated.
/// Without an opening delimiter, returns the whole normalized identifier and empty arguments.
///
/// @param identifier The identifier string to parse.
/// @param bracketType Two-character bracket pair.
/// @return Base identifier and argument string.
/// @throws std::invalid_argument If the bracket pair has invalid length, the closing
/// delimiter is missing, or a suffix starts or ends with an alphanumeric character.
////////////////////////////////////////////////////////////
std::pair<std::string, std::string> ParseParameterizedIdentifier(
    std::string identifier,
    const std::string& bracketType = "()");

////////////////////////////////////////////////////////////
/// @brief Builds a parameterized identifier string.
///
/// @param typeName The identifier root.
/// @param parameters Text inside brackets.
/// @param bracketType Two-character bracket pair.
/// @param filesystemSafe Whether to sanitize output tokens.
/// @return Combined identifier string.
////////////////////////////////////////////////////////////
std::string ConstructParameterizedIdentifier(
    const std::string& typeName,
    const std::string& parameters,
    const std::string& bracketType = "()",
    bool filesystemSafe = false);

////////////////////////////////////////////////////////////
/// @brief Removes all whitespace characters from a string copy.
///
/// @param input String to normalize.
/// @return A copy of @p input without spaces, tabs, newlines, or other whitespace.
////////////////////////////////////////////////////////////
std::string RemoveWhitespace(
    std::string input);

////////////////////////////////////////////////////////////
/// @brief Returns the user-facing label for a physical channel metric.
///
/// @param physicalMetric Exact physical metric identifier.
/// @return Readable metric label for logs, progress, and plot axes.
/// @throws std::invalid_argument If the metric is not a supported channel-infidelity identifier.
////////////////////////////////////////////////////////////
std::string PhysicalMetricDisplayLabel(
    const std::string& physicalMetric);

////////////////////////////////////////////////////////////
/// @brief Returns whether a token is a base-10 integer.
///
/// @param token String token to inspect.
/// @return True when the whole token is an optional sign followed by digits.
////////////////////////////////////////////////////////////
bool IsInteger(
    const std::string& token);

////////////////////////////////////////////////////////////
/// @brief Returns whether a token is a finite floating-point value.
///
/// @param token String token to inspect.
/// @return True when the whole token parses as a finite double.
////////////////////////////////////////////////////////////
bool IsFloatingPoint(
    const std::string& token);

////////////////////////////////////////////////////////////
/// @brief Parses a finite floating-point value.
///
/// @param token String token to parse.
/// @param context Caller label used in error messages.
/// @return Parsed finite double.
/// @throws std::invalid_argument if the token is malformed or non-finite.
////////////////////////////////////////////////////////////
double ParseFloatingPoint(
    const std::string& token,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Parses a non-negative decimal integer as a size value.
///
/// @param token String token to parse.
/// @param context Caller label used in error messages.
/// @return Parsed non-negative size value.
/// @throws std::invalid_argument if the token is malformed, negative, or outside std::size_t range.
////////////////////////////////////////////////////////////
std::size_t ParseSize(
    const std::string& token,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Parses a positive decimal integer as a size value.
///
/// @param token String token to parse.
/// @param context Caller label used in error messages.
/// @return Parsed positive size value.
/// @throws std::invalid_argument if the token is malformed, zero, negative, or outside std::size_t range.
////////////////////////////////////////////////////////////
std::size_t ParsePositiveSize(
    const std::string& token,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Parses a non-negative decimal integer as a 64-bit unsigned value.
///
/// @param token String token to parse.
/// @param context Caller label used in error messages.
/// @return Parsed non-negative 64-bit unsigned value.
/// @throws std::invalid_argument if the token is malformed, negative, or outside std::uint64_t range.
////////////////////////////////////////////////////////////
std::uint64_t ParseUInt64(
    const std::string& token,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Parses a positive decimal integer as a 64-bit unsigned value.
///
/// @param token String token to parse.
/// @param context Caller label used in error messages.
/// @return Parsed positive 64-bit unsigned value.
/// @throws std::invalid_argument if the token is malformed, zero, negative, or outside std::uint64_t range.
////////////////////////////////////////////////////////////
std::uint64_t ParsePositiveUInt64(
    const std::string& token,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Parses a finite positive floating-point value.
///
/// @param token String token to parse.
/// @param context Caller label used in error messages.
/// @return Parsed finite value greater than zero.
/// @throws std::invalid_argument if the token is malformed, non-finite, or not positive.
////////////////////////////////////////////////////////////
double ParsePositiveFloatingPoint(
    const std::string& token,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Parses a finite non-negative floating-point value.
///
/// @param token String token to parse.
/// @param context Caller label used in error messages.
/// @return Parsed finite value greater than or equal to zero.
/// @throws std::invalid_argument if the token is malformed, non-finite, or negative.
////////////////////////////////////////////////////////////
double ParseNonNegativeFloatingPoint(
    const std::string& token,
    const std::string& context);

////////////////////////////////////////////////////////////
/// @brief Splits a string at all occurrences of a delimiter and trims substrings.
///
/// @param str The input string to split.
/// @param delimiter The delimiter character.
/// @return Trimmed substrings.
////////////////////////////////////////////////////////////
std::vector<std::string> SplitStringEveryDelimiter(
    const std::string& str,
    char delimiter);

////////////////////////////////////////////////////////////
/// @brief Splits a string at the first occurrence of a delimiter and trims substrings.
///
/// @param str The input string to split.
/// @param delimiter The delimiter character.
/// @return Left and right substrings.
////////////////////////////////////////////////////////////
std::tuple<std::string, std::string> SplitStringFirstDelimiter(
    const std::string& str,
    char delimiter);

////////////////////////////////////////////////////////////
/// @brief Joins strings while replacing occurrences of a specific token with empty text.
///
/// @param strings Strings to join.
/// @param rejectString Token to exclude.
/// @param delimiter Delimiter inserted between all original positions, including excluded tokens.
/// @return Joined string.
////////////////////////////////////////////////////////////
std::string JoinStringsExcept(
    const std::vector<std::string>& strings,
    const std::string& rejectString,
    const std::string& delimiter = "");

////////////////////////////////////////////////////////////
/// @brief Joins strings with a delimiter.
///
/// @param strings Strings to join.
/// @param delimiter Delimiter inserted between strings.
/// @return Joined string.
////////////////////////////////////////////////////////////
std::string JoinStrings(
    const std::vector<std::string>& strings,
    const std::string& delimiter = "");

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Sanitizes free-form text into a filename-safe token.
///
/// @param input Raw text token.
/// @return Filename-safe token.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::string SanitizeFilenameToken(const std::string& input);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Sanitizes a string for safe filesystem path-segment usage.
///
/// @param input Raw text token.
/// @return Filesystem-safe token.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::string FilesystemPathSanitizer(const std::string& input);

#endif  // STRINGS_HPP
