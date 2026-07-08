////////////////////////////////////////////////////////////
/// @file Strings.cpp
/// @brief Identifier parsing, string splitting, joining, and filename sanitizing helpers.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <system_error>

std::string RemoveWhitespace(
    std::string input) {
  std::erase_if(input, [](unsigned char character) {
    return std::isspace(character);
  });
  return input;
}

std::pair<std::string, std::string> ParseParameterizedIdentifier(
    std::string identifier,
    const std::string& bracketType) {
  if (bracketType.size() != 2) {
    throw std::invalid_argument("ParseParameterizedIdentifier: bracketType must be exactly two characters: " + bracketType + "\n");
  }

  identifier = RemoveWhitespace(identifier);

  char openToken = bracketType[0];
  char closeToken = bracketType[1];

  std::size_t openPos = identifier.find(openToken);
  if (openPos == std::string::npos) {
    return {identifier, ""};
  }

  std::size_t closePos = identifier.rfind(closeToken);
  if (closePos == std::string::npos ||
      closePos < openPos) {
    throw std::invalid_argument("ParseParameterizedIdentifier: missing closing delimiter \"" +
        std::string(1, bracketType[1]) + "\" after \"" + std::string(1, bracketType[0]) + "\" in \"" + identifier + "\"\n");
  }

  std::string suffix = identifier.substr(closePos + 1);
  if (!suffix.empty()) {
    if (std::isalnum(static_cast<unsigned char>(suffix.front())) ||
        std::isalnum(static_cast<unsigned char>(suffix.back()))) {
      throw std::invalid_argument("ParseParameterizedIdentifier: the substring \"" + suffix + "\" after \"" + std::string(1, bracketType[1]) +
          "\" must start and end with non-alphanumeric characters.\n");
    }
  }

  std::string parameters = identifier.substr(openPos + 1, closePos - openPos - 1);
  std::string root = identifier.substr(0, openPos) + identifier.substr(closePos + 1);
  return {root, parameters};
}

std::string ConstructParameterizedIdentifier(
    const std::string& typeName,
    const std::string& parameters,
    const std::string& bracketType,
    const bool filesystemSafe) {
  if (bracketType.size() != 2) {
    throw std::invalid_argument(
        "ConstructParameterizedIdentifier: bracketType must be exactly two characters: " + bracketType);
  }
  const auto SanitizeToken = [](std::string token) {
    std::replace_if(
        token.begin(),
        token.end(),
        [](unsigned char c) { return !(std::isalnum(c) || c == '_' || c == '-'); },
        '_');
    return token;
  };
  const std::string sanitizedTypeName =
      filesystemSafe ? SanitizeToken(typeName) : typeName;
  const std::string sanitizedParameters =
      filesystemSafe ? SanitizeToken(parameters) : parameters;
  if (parameters.empty()) {
    return sanitizedTypeName;
  }
  const std::string openBracket = filesystemSafe ? SanitizeToken(std::string(1, bracketType[0])) : std::string(1, bracketType[0]);
  const std::string closeBracket = filesystemSafe ? SanitizeToken(std::string(1, bracketType[1])) : std::string(1, bracketType[1]);
  return sanitizedTypeName + openBracket + sanitizedParameters + closeBracket;
}

std::string PhysicalMetricDisplayLabel(
    const std::string& physicalMetric) {
  if (physicalMetric == "ChannelInfidelity" || physicalMetric == "ChannelInfidelity(WRST)") {
    return "Worst-Case Channel Infidelity";
  }
  if (physicalMetric == "ChannelInfidelity(AVG)") {
    return "Average Channel Infidelity";
  }
  throw std::invalid_argument("PhysicalMetricDisplayLabel: unsupported physical metric: " + physicalMetric);
}

bool IsInteger(
    const std::string& token) {
  if (token.empty()) {
    return false;
  }
  std::size_t digitStart = 0;
  if (token.front() == '+' || token.front() == '-') {
    digitStart = 1;
  }
  if (digitStart == token.size()) {
    return false;
  }
  return std::all_of(token.begin() + static_cast<std::ptrdiff_t>(digitStart), token.end(), [](unsigned char c) {
    return std::isdigit(c);
  });
}

bool IsFloatingPoint(
    const std::string& token) {
  try {
    (void)ParseFloatingPoint(token, "IsFloatingPoint");
    return true;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

double ParseFloatingPoint(
    const std::string& token,
    const std::string& context) {
  try {
    std::string normalizedToken = token;
    std::transform(
        normalizedToken.begin(),
        normalizedToken.end(),
        normalizedToken.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (normalizedToken.find("nan") != std::string::npos ||
        normalizedToken.find("inf") != std::string::npos) {
      throw std::invalid_argument("non-finite floating-point token");
    }
    std::size_t parsedLength = 0;
    const double value = std::stod(token, &parsedLength);
    if (parsedLength != token.size() || !std::isfinite(value)) {
      throw std::invalid_argument("invalid floating-point token");
    }
    return value;
  } catch (const std::exception&) {
    throw std::invalid_argument(
        context + ": expected a finite floating-point value, got '" + token + "'.");
  }
}

std::size_t ParseSize(
    const std::string& token,
    const std::string& context) {
  if (token.empty() || token.front() == '-') {
    throw std::invalid_argument(
        context + ": expected a non-negative integer, got '" + token + "'.");
  }
  const char* begin = token.data();
  const char* end = token.data() + token.size();
  if (*begin == '+') {
    ++begin;
  }
  if (begin == end) {
    throw std::invalid_argument(
        context + ": expected a non-negative integer, got '" + token + "'.");
  }
  std::size_t value = 0;
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end) {
    throw std::invalid_argument(
        context + ": expected a non-negative integer, got '" + token + "'.");
  }
  return value;
}

std::size_t ParsePositiveSize(
    const std::string& token,
    const std::string& context) {
  const std::size_t value = ParseSize(token, context);
  if (value == 0) {
    throw std::invalid_argument(
        context + ": expected a positive integer, got '" + token + "'.");
  }
  return value;
}

std::uint64_t ParseUInt64(
    const std::string& token,
    const std::string& context) {
  if (token.empty() || token.front() == '-') {
    throw std::invalid_argument(
        context + ": expected a non-negative 64-bit integer, got '" + token + "'.");
  }
  const char* begin = token.data();
  const char* end = token.data() + token.size();
  if (*begin == '+') {
    ++begin;
  }
  if (begin == end) {
    throw std::invalid_argument(
        context + ": expected a non-negative 64-bit integer, got '" + token + "'.");
  }
  std::uint64_t value = 0;
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end) {
    throw std::invalid_argument(
        context + ": expected a non-negative 64-bit integer, got '" + token + "'.");
  }
  return value;
}

std::uint64_t ParsePositiveUInt64(
    const std::string& token,
    const std::string& context) {
  const std::uint64_t value = ParseUInt64(token, context);
  if (value == 0) {
    throw std::invalid_argument(
        context + ": expected a positive 64-bit integer, got '" + token + "'.");
  }
  return value;
}

double ParsePositiveFloatingPoint(
    const std::string& token,
    const std::string& context) {
  const double value = ParseFloatingPoint(token, context);
  if (value <= 0.0) {
    throw std::invalid_argument(
        context + ": expected a positive floating-point value, got '" + token + "'.");
  }
  return value;
}

double ParseNonNegativeFloatingPoint(
    const std::string& token,
    const std::string& context) {
  const double value = ParseFloatingPoint(token, context);
  if (value < 0.0) {
    throw std::invalid_argument(
        context + ": expected a non-negative floating-point value, got '" + token + "'.");
  }
  return value;
}

std::vector<std::string> SplitStringEveryDelimiter(
    const std::string& str,
    char delimiter) {
  std::vector<std::string> result;
  std::string current;
  
  for (char c : str) {
    if (c == delimiter) {
      // Trim whitespace from current substring
      current.erase(0, current.find_first_not_of(" \t\n\r\f\v"));
      current.erase(current.find_last_not_of(" \t\n\r\f\v") + 1);
      result.push_back(current);
      current.clear();
    } else {
      current += c;
    }
  }
  
  // Handle the last substring
  current.erase(0, current.find_first_not_of(" \t\n\r\f\v"));
  current.erase(current.find_last_not_of(" \t\n\r\f\v") + 1);
  result.push_back(current);
  
  return result;
}

std::tuple<std::string, std::string> SplitStringFirstDelimiter(
    const std::string& str,
    char delimiter) {
  std::size_t pos = str.find(delimiter);
  
  if (pos == std::string::npos) {
    // No delimiter found, return original string as left part and empty string as right part
    std::string trimmed = str;
    trimmed.erase(0, trimmed.find_first_not_of(" \t\n\r\f\v"));
    trimmed.erase(trimmed.find_last_not_of(" \t\n\r\f\v") + 1);
    return {trimmed, ""};
  }
  
  // Split at first occurrence
  std::string left = str.substr(0, pos);
  std::string right = str.substr(pos + 1);
  
  // Trim whitespace from both parts
  left.erase(0, left.find_first_not_of(" \t\n\r\f\v"));
  left.erase(left.find_last_not_of(" \t\n\r\f\v") + 1);
  
  right.erase(0, right.find_first_not_of(" \t\n\r\f\v"));
  right.erase(right.find_last_not_of(" \t\n\r\f\v") + 1);
  
  return {left, right};
}

std::string JoinStringsExcept(
    const std::vector<std::string>& strings,
    const std::string& rejectString,
    const std::string& delimiter) {
  std::string result;
  int i = 0;
  for (const auto& string : strings) {
    if (i > 0) {
      result += delimiter;
    }
    if (string != rejectString) {
      result += string;
    }
    i++;
  }
  return result;
}

std::string JoinStrings(
    const std::vector<std::string>& strings,
    const std::string& delimiter) {
  if (strings.empty()) {
    return "";
  }
  if (strings.size() == 1) {
    return strings[0];
  }
  std::string result;
  for (std::size_t i = 0; i < strings.size(); ++i) {
    if (i > 0) {
      result += delimiter;
    }
    result += strings[i];
  }
  return result;
}

std::string SanitizeFilenameToken(const std::string& input) {
  std::string out = input;
  std::replace_if(
      out.begin(),
      out.end(),
      [](unsigned char c) { return !(std::isalnum(c) || c == '_' || c == '-'); },
      '_');
  return out;
}

std::string FilesystemPathSanitizer(const std::string& input) {
  return SanitizeFilenameToken(input);
}
