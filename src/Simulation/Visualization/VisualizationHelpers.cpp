////////////////////////////////////////////////////////////
/// @file VisualizationHelpers.cpp
/// @brief Internal plotting helper implementations for visualization.
///
/// This file implements helper routines shared by visualization entry points
/// and focused visualization tests.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "VisualizationHelpers.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Collation/FaultCountData.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <cairo.h>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <execution>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <syncstream>
#include <sys/mman.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "FastPng.h"

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for placing and merging log-scale tic values.
////////////////////////////////////////////////////////////
static constexpr double LOG_TIC_RELATIVE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Number of labeled decades aimed for on a wide log-scale axis; the label stride is the decade span divided
///        by it, rounded up.
////////////////////////////////////////////////////////////
static constexpr int LOG_TIC_LABELED_DECADES = 8;

////////////////////////////////////////////////////////////
/// @brief Terminal width, in pixels, assumed for heading wrapping when the plot size cannot be used.
////////////////////////////////////////////////////////////
static constexpr double GNUPLOT_HEADING_DEFAULT_WIDTH = 3240.0;

////////////////////////////////////////////////////////////
/// @brief Font size assumed for heading wrapping when the plot font cannot be used.
////////////////////////////////////////////////////////////
static constexpr double GNUPLOT_HEADING_DEFAULT_FONT_SIZE = 32.0;

////////////////////////////////////////////////////////////
/// @brief Terminal width, in pixels, at or below which a parsed plot size falls back to the heading defaults.
////////////////////////////////////////////////////////////
static constexpr int GNUPLOT_HEADING_MINIMUM_WIDTH = 100;

////////////////////////////////////////////////////////////
/// @brief Fewest characters allowed on one wrapped heading line.
////////////////////////////////////////////////////////////
static constexpr std::size_t GNUPLOT_HEADING_MINIMUM_LINE_CHARACTERS = 20;

////////////////////////////////////////////////////////////
/// @brief Fraction of the terminal width available to heading text.
////////////////////////////////////////////////////////////
static constexpr double GNUPLOT_HEADING_USABLE_WIDTH_FRACTION = 0.85;

////////////////////////////////////////////////////////////
/// @brief Approximate heading character width as a multiple of the font size.
////////////////////////////////////////////////////////////
static constexpr double GNUPLOT_HEADING_CHARACTER_WIDTH = 0.75;

////////////////////////////////////////////////////////////
/// @brief Smallest coverage target used when choosing an automatic fault-count range.
////////////////////////////////////////////////////////////
static constexpr double FAULT_COUNT_MINIMUM_COVERAGE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Margin used when rounding half-bin plot bounds to the integer fault counts they contain.
////////////////////////////////////////////////////////////
static constexpr double FAULT_COUNT_BOUND_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Smallest upper bound of a variance plot's y-axis, which keeps the axis nonempty when every variance is
///        zero.
////////////////////////////////////////////////////////////
static constexpr double VARIANCE_PLOT_MINIMUM_Y_MAX = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Factor applied to the smallest plotted fault-count probability to set the lower end of the probability axis
///        when no probability threshold is given.
////////////////////////////////////////////////////////////
static constexpr double FAULT_COUNT_PROBABILITY_AXIS_LOWER_FACTOR = 0.1;

////////////////////////////////////////////////////////////
/// @brief Smallest upper end of the fault-count axis of acceptance figures, so that counts 0 to 10 are always shown.
////////////////////////////////////////////////////////////
static constexpr double ACCEPTANCE_PLOT_MINIMUM_FAULT_COUNT_AXIS_MAX = 10.5;

////////////////////////////////////////////////////////////
/// @brief Upper end of the acceptance-probability axis of acceptance figures, above one so that full bars stay inside.
////////////////////////////////////////////////////////////
static constexpr double ACCEPTANCE_PLOT_PROBABILITY_AXIS_MAX = 1.05;

////////////////////////////////////////////////////////////
/// @brief Significant digits of numeric values written into GNUplot commands.
////////////////////////////////////////////////////////////
static constexpr int GNUPLOT_VALUE_DIGITS = 12;

////////////////////////////////////////////////////////////
/// @brief Size of the stack buffer for a formatted tic label; longer labels use a heap buffer.
////////////////////////////////////////////////////////////
static constexpr std::size_t TIC_LABEL_BUFFER_SIZE = 128;

////////////////////////////////////////////////////////////
/// @brief zlib compression level of composed plot frames (1 is the fastest).
////////////////////////////////////////////////////////////
static constexpr int PLOT_PNG_COMPRESSION_LEVEL = 1;

////////////////////////////////////////////////////////////
/// @brief Rows converted per chunk when streaming packed red-green-blue-alpha (RGBA) frame pixels.
////////////////////////////////////////////////////////////
static constexpr int PLOT_FRAME_CHUNK_ROWS = 32;

////////////////////////////////////////////////////////////
/// @brief Random directory names tried before renderer scratch creation fails.
////////////////////////////////////////////////////////////
static constexpr unsigned RENDER_SCRATCH_CREATE_ATTEMPTS = 32;

void ValidateFaultCountExpectationPlotSeries(
    const std::vector<std::vector<double>>& plotSeries,
    const std::string& context) {
  constexpr double tolerance = 1e-12;
  if (plotSeries.size() < 4) {
    throw std::invalid_argument(context + ": expected columns {faultCount, mean, lowerCI, upperCI}.");
  }
  const std::size_t rowCount = plotSeries[0].size();
  for (std::size_t columnIndex = 1; columnIndex < 4; ++columnIndex) {
    if (plotSeries[columnIndex].size() != rowCount) {
      std::ostringstream message;
      message << context << ": mismatched column sizes in fault-count expectation plot data.";
      throw std::invalid_argument(message.str());
    }
  }
  for (std::size_t rowIndex = 0; rowIndex < rowCount; ++rowIndex) {
    const double faultCount = plotSeries[0][rowIndex];
    const double mean = plotSeries[1][rowIndex];
    const double lowerCI = plotSeries[2][rowIndex];
    const double upperCI = plotSeries[3][rowIndex];
    if (!std::isfinite(faultCount) || !std::isfinite(mean) || !std::isfinite(lowerCI) || !std::isfinite(upperCI) ||
        lowerCI > upperCI + tolerance || mean < lowerCI - tolerance || mean > upperCI + tolerance) {
      std::ostringstream message;
      message << std::setprecision(VISUALIZATION_ROUND_TRIP_DIGITS) << context
              << ": invalid confidence band at fault count " << faultCount << " (mean=" << mean
              << ", lowerCI=" << lowerCI << ", upperCI=" << upperCI << ")";
      throw std::runtime_error(message.str());
    }
  }
}

std::string BuildLogScaleTics(double axisMin, double axisMax, const std::string& labelFormat) {
  if (!std::isfinite(axisMin) || !std::isfinite(axisMax) || axisMin <= 0.0 || axisMax <= 0.0 || axisMin >= axisMax) {
    return "";
  }

  std::vector<LogTic> tics;
  const int minDecade = std::floor(std::log10(axisMin));
  const int maxDecade = std::floor(std::log10(axisMax));

  if (minDecade == maxDecade) {
    const double decadeScale = std::pow(10.0, minDecade);
    AddLogTic(tics, axisMin, FormatTicLabel(axisMin, labelFormat), 0, axisMin, axisMax);
    AddLogTic(tics, axisMax, FormatTicLabel(axisMax, labelFormat), 0, axisMin, axisMax);

    const int firstMajorMantissaCandidate = std::ceil(axisMin / decadeScale - LOG_TIC_RELATIVE_TOLERANCE);
    const int lastMajorMantissaCandidate = std::floor(axisMax / decadeScale + LOG_TIC_RELATIVE_TOLERANCE);
    const int firstMajorMantissa = std::max(1, firstMajorMantissaCandidate);
    const int lastMajorMantissa = std::min(9, lastMajorMantissaCandidate);
    for (int mantissa = firstMajorMantissa; mantissa <= lastMajorMantissa; ++mantissa) {
      AddLogTic(tics, mantissa * decadeScale, "", 0, axisMin, axisMax);
    }

    const int firstMinorMantissaCandidate = std::ceil(axisMin / decadeScale * 10.0 - LOG_TIC_RELATIVE_TOLERANCE);
    const int lastMinorMantissaCandidate = std::floor(axisMax / decadeScale * 10.0 + LOG_TIC_RELATIVE_TOLERANCE);
    const int firstMinorMantissa = std::max(10, firstMinorMantissaCandidate);
    const int lastMinorMantissa = std::min(99, lastMinorMantissaCandidate);
    for (int mantissa = firstMinorMantissa; mantissa <= lastMinorMantissa; ++mantissa) {
      if (mantissa % 10 == 0) {
        continue;
      }
      AddLogTic(tics, (mantissa / 10.0) * decadeScale, "", 1, axisMin, axisMax);
    }
  } else {
    const int firstLabeledDecade = std::ceil(std::log10(axisMin) - LOG_TIC_RELATIVE_TOLERANCE);
    const int labelStride =
        std::max(1, (maxDecade - firstLabeledDecade + LOG_TIC_LABELED_DECADES - 1) / LOG_TIC_LABELED_DECADES);
    for (int decade = minDecade; decade <= maxDecade; ++decade) {
      const double decadeScale = std::pow(10.0, decade);
      const bool labelDecade =
          (decade >= firstLabeledDecade && ((decade - firstLabeledDecade) % labelStride == 0 || decade == maxDecade));
      AddLogTic(tics, decadeScale, labelDecade ? FormatTicLabel(decadeScale, labelFormat) : "", 0, axisMin, axisMax);
      for (int mantissa = 2; mantissa <= 9; ++mantissa) {
        AddLogTic(tics, mantissa * decadeScale, "", 1, axisMin, axisMax);
      }
    }
  }

  if (tics.empty()) {
    return "";
  }

  std::sort(tics.begin(), tics.end(), [](const LogTic& lhs, const LogTic& rhs) { return lhs.value < rhs.value; });

  std::ostringstream stream;
  stream << "(";
  for (std::size_t i = 0; i < tics.size(); ++i) {
    if (i != 0) {
      stream << ", ";
    }
    stream << "\"" << tics[i].label << "\" " << FormatGnuplotValue(tics[i].value) << " " << tics[i].level;
  }
  stream << ")";
  return stream.str();
}

void MapCollatedInfidelityToSweepPlotMetric(bool plotInfidelity, double& mean, double& lowerCi, double& upperCi) {
  if (plotInfidelity) {
    return;
  }
  const double fidMean = 1.0 - mean;
  const double fidLower = 1.0 - upperCi;
  const double fidUpper = 1.0 - lowerCi;
  mean = fidMean;
  lowerCi = fidLower;
  upperCi = fidUpper;
}

std::vector<std::vector<double>> FilterNonNegativeXSeries(const std::vector<std::vector<double>>& inSeries) {
  if (inSeries.empty()) {
    return {};
  }
  std::vector<std::vector<double>> outSeries(inSeries.size());
  for (std::size_t i = 0; i < inSeries[0].size(); ++i) {
    if (inSeries[0][i] < 0.0) {
      continue;
    }
    for (std::size_t col = 0; col < inSeries.size(); ++col) {
      outSeries[col].push_back(inSeries[col][i]);
    }
  }
  return outSeries;
}

std::vector<std::vector<double>> FilterPlotRange(
    const std::vector<std::vector<double>>& series,
    double xMin,
    double xMax) {
  if (series.empty()) {
    return {};
  }
  if (xMin > xMax) {
    throw std::invalid_argument("Invalid plot range.");
  }
  const auto& x = series.front();
  for (const auto& column : series) {
    if (column.size() != x.size()) {
      throw std::invalid_argument("Plot columns must have equal lengths.");
    }
  }
  std::vector<bool> keep(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    keep[i] = (keep[i] || (x[i] >= xMin && x[i] <= xMax));
    for (const auto& column : series) {
      if (!std::isfinite(column[i])) {
        keep[i] = true;
      }
    }
    if (i && std::isfinite(x[i - 1]) && std::isfinite(x[i]) && std::min(x[i - 1], x[i]) <= xMax &&
        std::max(x[i - 1], x[i]) >= xMin) {
      keep[i - 1] = true;
      keep[i] = true;
    }
  }
  std::vector<std::vector<double>> result(series.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (keep[i]) {
      for (std::size_t c = 0; c < series.size(); ++c) {
        result[c].push_back(series[c][i]);
      }
    }
  }
  return result;
}

std::string FormatGnuplotHeading(const std::string& text, const std::string& plotSize, const std::string& plotFont) {
  double width = GNUPLOT_HEADING_DEFAULT_WIDTH;
  double fontSize = GNUPLOT_HEADING_DEFAULT_FONT_SIZE;
  try {
    const double parsedWidth =
        ParseFloatingPoint(plotSize.substr(0, plotSize.find(',')), "FormatGnuplotHeading plot width");
    const double parsedFont =
        ParseFloatingPoint(plotFont.substr(plotFont.rfind(',') + 1), "FormatGnuplotHeading font size");
    if (std::isfinite(parsedWidth) && parsedWidth > GNUPLOT_HEADING_MINIMUM_WIDTH && std::isfinite(parsedFont) &&
        parsedFont > 0) {
      width = parsedWidth;
      fontSize = parsedFont;
    }
  } catch (const std::exception&) {
    // Approximate defaults also cover terminals whose dimensions are not pixels.
  }
  const std::size_t limit = std::max<std::size_t>(
      GNUPLOT_HEADING_MINIMUM_LINE_CHARACTERS,
      GNUPLOT_HEADING_USABLE_WIDTH_FRACTION * width / (GNUPLOT_HEADING_CHARACTER_WIDTH * fontSize));
  std::string normalized;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size() && text[i + 1] == 'n') {
      normalized += '\n';
      ++i;
    } else {
      normalized += text[i];
    }
  }
  std::string wrapped;
  std::size_t start = 0;
  do {
    const auto end = normalized.find('\n', start);
    std::string line = normalized.substr(start, (end == std::string::npos) ? end : end - start);
    while (line.size() > limit) {
      const std::size_t target = ((line.size() <= 2 * limit) ? line.size() / 2 : limit);
      std::size_t split = std::string::npos;
      std::size_t distance = std::string::npos;
      for (std::size_t pos = line.find(" | "); pos != std::string::npos && pos <= limit;
           pos = line.find(" | ", pos + 3)) {
        const auto delta = ((pos > target) ? pos - target : target - pos);
        if (delta < distance) {
          split = pos;
          distance = delta;
        }
      }
      std::size_t skip = 3;
      if (split == std::string::npos || split == 0) {
        split = line.rfind(' ', target);
        skip = 1;
      }
      if (split == std::string::npos || split == 0) {
        split = limit;
        skip = 0;
      }
      wrapped += line.substr(0, split) + '\n';
      line.erase(0, split + skip);
    }
    wrapped += line;
    if (end == std::string::npos) {
      break;
    }
    wrapped += '\n';
    start = end + 1;
  } while (start <= normalized.size());
  std::string quoted = "\"";
  for (const char c : wrapped) {
    if (c == '\n') {
      quoted += "\\n";
    } else {
      if (c == '\\' || c == '"') {
        quoted += '\\';
      }
      quoted += ((c == '\r') ? ' ' : c);
    }
  }
  return quoted + '"';
}

std::string GnuplotSingleQuoted(const std::string& text) {
  std::string quoted = "'";
  for (const char c : text) {
    if (c == '\n' || c == '\r') {
      throw std::invalid_argument("GnuplotSingleQuoted: line break in GNUplot string: " + text);
    }
    if (c == '\'') {
      quoted += '\'';
    }
    quoted += c;
  }
  return quoted + '\'';
}

std::optional<std::vector<std::vector<double>>> ReadCollatedDataIfReadable(const std::filesystem::path& file) {
  if (!std::filesystem::exists(file)) {
    return std::nullopt;
  }
  try {
    return ReadData(file);
  } catch (const std::runtime_error&) {
    return std::nullopt;
  }
}

EstimatorStats InterpolateCollatedColumns(const std::vector<std::vector<double>>& columns, double targetX) {
  if (columns.size() < COLLATED_SERIES_COLUMNS) {
    throw std::invalid_argument(
        "InterpolateCollatedColumns: collated data needs " + std::to_string(COLLATED_SERIES_COLUMNS) + " columns.");
  }
  if (!std::isfinite(targetX)) {
    throw std::invalid_argument("InterpolateCollatedColumns: the target x-coordinate must be finite.");
  }
  const auto& xValues = columns[0];
  for (std::size_t column = 1; column < COLLATED_SERIES_COLUMNS; ++column) {
    if (columns[column].size() != xValues.size()) {
      throw std::invalid_argument("InterpolateCollatedColumns: collated columns differ in length.");
    }
  }
  const auto& means = columns[1];
  const auto& variances = columns[2];
  const auto& lowerBounds = columns[3];
  const auto& upperBounds = columns[4];
  const std::int64_t targetLane = QuantizeDouble(targetX);
  bool hasPrevious = false;
  for (std::size_t row = 0; row < xValues.size(); ++row) {
    const double x = xValues[row];
    if (!std::isfinite(x)) {
      hasPrevious = false;
      continue;
    }
    if (QuantizeDouble(x) == targetLane) {
      return {means[row], variances[row], lowerBounds[row], upperBounds[row]};
    }
    if (hasPrevious) {
      const double previousX = xValues[row - 1];
      if ((previousX < targetX && x > targetX) || (previousX > targetX && x < targetX)) {
        const double t = (targetX - previousX) / (x - previousX);
        const auto Interpolate = [&](const std::vector<double>& column) {
          return column[row - 1] + t * (column[row] - column[row - 1]);
        };
        return {Interpolate(means), Interpolate(variances), Interpolate(lowerBounds), Interpolate(upperBounds)};
      }
    }
    hasPrevious = true;
  }
  throw std::runtime_error(
      "InterpolateCollatedColumns: no collated row matches or brackets x = " + ToScientificString(targetX) + ".");
}

std::string ConfiguredCollationSettings(const Configurator& cfg, const std::string& simulatorIdentifier) {
  return BuildCollationSettings(
      {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution},
      simulatorIdentifier,
      cfg.confidenceLevel,
      cfg.quickSimulation,
      cfg.curveFittingMode,
      cfg.estimators,
      cfg.useRejectionSampling,
      cfg.minimumRejectionAcceptance,
      cfg.interpolateFaultCounts,
      cfg.useFaultCountRange,
      cfg.minFaultCount,
      cfg.maxFaultCount,
      cfg.convergenceThreshold);
}

bool CollatedFolderIsCurrent(
    const std::filesystem::path& folder,
    const std::string& settings,
    std::set<std::filesystem::path>& warnedFolders) {
  if (CollationSettingsMatch(folder, settings)) {
    return true;
  }
  if (warnedFolders.insert(folder).second && Verbose()) {
    std::cerr << "Warning: skipping collated outputs in " << folder.string() << " because its "
              << COLLATION_SETTINGS_FILE << " is missing or differs from the current collation settings.\n";
  }
  return false;
}

std::pair<double, double> ComputeSignificantFaultCountRange(
    const std::vector<std::vector<double>>& probabilitySeries,
    double coverageTarget,
    const std::string& faultCountRangeAttribute) {
  const auto fullBounds = ProbabilitySeriesFullBounds(probabilitySeries);
  if (probabilitySeries.size() < 2 || probabilitySeries[0].empty()) {
    return fullBounds;
  }

  if (!faultCountRangeAttribute.empty() && faultCountRangeAttribute.find(':') != std::string::npos) {
    const auto colonPos = faultCountRangeAttribute.find(':');
    const std::string minToken = faultCountRangeAttribute.substr(0, colonPos);
    const std::string maxToken = faultCountRangeAttribute.substr(colonPos + 1);
    if (minToken.empty() || maxToken.empty()) {
      throw std::invalid_argument("FaultCount range attribute must be of the form 'a:b'.");
    }
    const std::size_t rangeMin = ParseSize(minToken, "FaultCount fixed range minimum");
    const std::size_t rangeMax = ParseSize(maxToken, "FaultCount fixed range maximum");
    if (rangeMin > rangeMax) {
      throw std::invalid_argument("FaultCount fixed range requires a <= b.");
    }
    const auto likely = ComputeSignificantFaultCountRange(probabilitySeries, coverageTarget);
    return {std::min(rangeMin - 0.5, likely.first), std::max(rangeMax + 0.5, likely.second)};
  }

  std::vector<std::pair<std::size_t, double>> massByFaultCount;
  const auto& probabilityX = probabilitySeries[0];
  const auto& probabilityY = probabilitySeries[1];
  for (std::size_t i = 0; i < probabilityX.size() && i < probabilityY.size(); ++i) {
    const auto roundedFaultCount = std::llround(probabilityX[i]);
    if (roundedFaultCount < 0) {
      continue;
    }
    const std::size_t faultCount = roundedFaultCount;
    const double probability = probabilityY[i];
    if (probability > 0.0) {
      massByFaultCount.emplace_back(faultCount, probability);
    }
  }

  std::pair<double, double> minimumLikelyBounds = fullBounds;
  if (!massByFaultCount.empty()) {
    std::sort(massByFaultCount.begin(), massByFaultCount.end(), [](const auto& a, const auto& b) {
      if (a.second == b.second) {
        return a.first < b.first;
      }
      return a.second > b.second;
    });
    constexpr std::size_t minimumLikelyFaultCounts = 3;
    const std::size_t keepCount = std::min(minimumLikelyFaultCounts, massByFaultCount.size());
    std::size_t minFaultCount = massByFaultCount.front().first;
    std::size_t maxFaultCount = massByFaultCount.front().first;
    for (std::size_t index = 0; index < keepCount; ++index) {
      minFaultCount = std::min(minFaultCount, massByFaultCount[index].first);
      maxFaultCount = std::max(maxFaultCount, massByFaultCount[index].first);
    }
    minimumLikelyBounds = {minFaultCount - 0.5, maxFaultCount + 0.5};
  }

  if (!faultCountRangeAttribute.empty()) {
    if (IsInteger(faultCountRangeAttribute)) {
      const std::size_t topK = ParsePositiveSize(faultCountRangeAttribute, "FaultCount top-k attribute");
      if (massByFaultCount.empty()) {
        return fullBounds;
      }
      const std::size_t keepCount = std::min(topK, massByFaultCount.size());
      std::size_t minFaultCount = massByFaultCount.front().first;
      std::size_t maxFaultCount = massByFaultCount.front().first;
      for (std::size_t index = 0; index < keepCount; ++index) {
        minFaultCount = std::min(minFaultCount, massByFaultCount[index].first);
        maxFaultCount = std::max(maxFaultCount, massByFaultCount[index].first);
      }
      return {minFaultCount - 0.5, maxFaultCount + 0.5};
    }

    if (IsFloatingPoint(faultCountRangeAttribute)) {
      const double threshold = ParseFloatingPoint(faultCountRangeAttribute, "FaultCount probability threshold");
      if (threshold <= 0.0 || threshold > 1.0) {
        throw std::invalid_argument("FaultCount probability threshold must be in (0, 1].");
      }
      std::size_t minFaultCount = 0;
      std::size_t maxFaultCount = 0;
      bool foundFaultCount = false;
      for (const auto& [faultCount, probability] : massByFaultCount) {
        if (probability <= threshold) {
          continue;
        }
        if (!foundFaultCount) {
          minFaultCount = faultCount;
          maxFaultCount = faultCount;
          foundFaultCount = true;
        } else {
          minFaultCount = std::min(minFaultCount, faultCount);
          maxFaultCount = std::max(maxFaultCount, faultCount);
        }
      }
      if (!foundFaultCount) {
        throw std::invalid_argument("FaultCount probability threshold selected no fault counts.");
      }
      return {minFaultCount - 0.5, maxFaultCount + 0.5};
    }

    throw std::invalid_argument(
        "FaultCount attribute must be empty, a:b, positive integer N, or probability threshold.");
  }

  // Plot coverage follows the full distribution, including ideal and unsampled strata.
  if (massByFaultCount.empty()) {
    return minimumLikelyBounds;
  }
  double totalMass = 0.0;
  for (const auto& [faultCount, probability] : massByFaultCount) {
    (void)faultCount;
    totalMass += probability;
  }

  double accumulatedMass = 0.0;
  std::size_t rangeMinK = massByFaultCount.front().first;
  std::size_t rangeMaxK = massByFaultCount.front().first;
  const double clampedCoverageTarget = std::clamp(coverageTarget, FAULT_COUNT_MINIMUM_COVERAGE, 1.0);
  for (const auto& [faultCount, probability] : massByFaultCount) {
    accumulatedMass += probability;
    rangeMinK = std::min(rangeMinK, faultCount);
    rangeMaxK = std::max(rangeMaxK, faultCount);
    if ((accumulatedMass / totalMass) >= clampedCoverageTarget) {
      break;
    }
  }

  return {std::min(rangeMinK - 0.5, minimumLikelyBounds.first), std::max(rangeMaxK + 0.5, minimumLikelyBounds.second)};
}

std::string MakeMonoSubtitle(
    bool monoCircuit,
    const std::string& circuit,
    bool monoDecoder,
    const std::string& decoder,
    bool monoNoise,
    const std::string& noise,
    bool monoEncoding,
    const std::string& encoding) {
  std::string subtitle;

  auto Add = [&](bool active, const std::string& text) {
    if (!active) {
      return;
    }
    if (!subtitle.empty()) {
      subtitle += " | ";
    }
    subtitle += text;
  };

  Add(monoEncoding, "Encoding: " + encoding);
  Add(monoDecoder, "Decoder: " + decoder);
  Add(monoNoise, "Noise: " + noise);
  Add(monoCircuit, "Circuit: " + circuit);

  return subtitle;
}

////////////////////////////////////////////////////////////
/// @brief Reads one two-digit hexadecimal channel of a `#RRGGBB` color.
///
/// @param color Color text whose characters after the `#` are hexadecimal digits.
/// @param offset Index of the channel's first digit.
/// @return Channel value from 0 to 255, or 0 when the two characters are not hexadecimal digits.
////////////////////////////////////////////////////////////
static int HexColorChannel(const std::string& color, std::size_t offset) {
  int value = 0;
  const auto parsed = std::from_chars(color.data() + offset, color.data() + offset + 2, value, 16);
  return ((parsed.ec == std::errc{}) ? value : 0);
}

std::string ThemePlotColor(const std::string& color, bool darkMode) {
  if (!darkMode) {
    return color;
  }
  if (color == "black") {
    return "white";
  }
  if (color == "white") {
    return "black";
  }
  if (color == "gray" || color == "grey") {
    return color;
  }
  if (color.size() == 7 && color.front() == '#' &&
      std::all_of(color.begin() + 1, color.end(), [](unsigned char c) { return std::isxdigit(c); })) {
    const int red = HexColorChannel(color, 1);
    const int green = HexColorChannel(color, 3);
    const int blue = HexColorChannel(color, 5);
    if (red == green && green == blue) {
      std::ostringstream resolved;
      resolved << '#' << std::hex << std::setfill('0');
      for (std::size_t component = 0; component < 3; ++component) {
        resolved << std::setw(2) << 255 - red;
      }
      return resolved.str();
    }
  }
  return color;
}

void WriteGnuplotTheme(std::ostream& out, bool darkMode) {
  const auto foreground = ThemePlotColor("black", darkMode);
  out << "set border lc rgb '" << foreground << "'\n"
      << "set tics textcolor rgb '" << foreground << "'\n"
      << "set title textcolor rgb '" << foreground << "'\n";
  for (const auto* axis : {"x", "x2", "y", "y2", "z", "cb"}) {
    out << "set " << axis << "label textcolor rgb '" << foreground << "'\n";
  }
}

void WriteLatexTheme(std::ostream& out, bool darkMode) {
  out << "\\definecolor{fsBackground}{HTML}{" << (darkMode ? "000000" : "FFFFFF") << "}\n"
      << "\\definecolor{fsForeground}{HTML}{" << (darkMode ? "FFFFFF" : "000000") << "}\n"
      << "\\colorlet{fsWire}{fsForeground!40!fsBackground}\n"
      << "\\colorlet{fsMuted}{fsForeground!55!fsBackground}\n"
      << "\\colorlet{fsGrid}{fsForeground!25!fsBackground}\n"
      << "\\colorlet{fsPanel}{fsForeground!5!fsBackground}\n"
      << "\\pagecolor{fsBackground}\n\\color{fsForeground}\n";
}

std::string BuildRejectionRangesGnuplotCommand(
    const std::string& filename,
    const std::string& dataFile,
    const std::string& title,
    std::unordered_map<int, std::string> schemeLabels,
    const std::string& plotExtension,
    const std::string& xAxisLabel,
    double minNoiseParameter,
    double maxNoiseParameter,
    bool darkMode) {
  std::stringstream gnuplotCommand;

  std::string terminal = PLOT_EXTENSIONS.at(plotExtension);
  const int plotHeight = std::max(720, 500 + 170 * static_cast<int>(schemeLabels.size()));
  gnuplotCommand << "set terminal " << terminal << " enhanced font 'Arial,22' size 3000," << plotHeight
                 << " background rgb '" << ThemePlotColor("white", darkMode) << "'\n";
  WriteGnuplotTheme(gnuplotCommand, darkMode);
  gnuplotCommand << "set output " << GnuplotSingleQuoted(filename) << "\n";

  gnuplotCommand << "set title " << FormatGnuplotHeading(title, "3000,720", "Arial,22") << "\n";

  gnuplotCommand << "set xlabel " << GnuplotSingleQuoted(xAxisLabel) << "\n";
  gnuplotCommand << "set ylabel ''\n";

  gnuplotCommand << "set ytics (";
  for (const auto& [yPos, label] : schemeLabels) {
    gnuplotCommand << " " << GnuplotSingleQuoted(label) << " " << yPos << ", ";
  }
  gnuplotCommand << ")\n";
  gnuplotCommand << "set ytics font 'Arial,17'\n";

  gnuplotCommand << "set format x '%1.1e'\n";
  gnuplotCommand << "set logscale x\n";
  const std::string xTics = BuildLogScaleTics(minNoiseParameter, maxNoiseParameter, "%1.1e");
  if (!xTics.empty()) {
    gnuplotCommand << "set xtics " << xTics << "\n";
  }

  const double logarithmicSpan = std::abs(std::log(maxNoiseParameter / minNoiseParameter));
  const double rangePadding = std::exp(std::max(0.02 * logarithmicSpan, 0.02));
  gnuplotCommand << "set xrange [" << minNoiseParameter / rangePadding << ":" << maxNoiseParameter * rangePadding
                 << "]\n";
  int minimumYPosition = std::numeric_limits<int>::max();
  int maximumYPosition = std::numeric_limits<int>::min();
  for (const auto& [yPosition, label] : schemeLabels) {
    (void)label;
    minimumYPosition = std::min(minimumYPosition, yPosition);
    maximumYPosition = std::max(maximumYPosition, yPosition);
  }
  gnuplotCommand << "set yrange [" << minimumYPosition - 0.6 << ":" << maximumYPosition + 1.3 << "]\n";

  gnuplotCommand << "set style fill transparent solid 0.8 border lc rgb '" << (darkMode ? "#dfdfdf" : "#263238")
                 << "'\n";
  gnuplotCommand << "unset key\n";

  // Plot intervals and reference points. Detailed diagnostics remain in the data file.
  gnuplotCommand << "plot " << GnuplotSingleQuoted(dataFile)
                 << " u 1:2:3:4:5:6:(rgbcolor(strcol(7))) w boxxyerror fc rgb variable notitle, \\\n"
                 << "'' u 1:2 w points pt 7 ps 1.6 lc rgb '" << ThemePlotColor("#111111", darkMode) << "' notitle\n";

  return gnuplotCommand.str();
}

std::string GetTimestamp() {
  auto now = std::chrono::system_clock::now();

  auto inTimeT = std::chrono::system_clock::to_time_t(now);

  auto microsec = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()) % 1000000;

  std::stringstream ss;
  ss << std::put_time(std::localtime(&inTimeT), "%m-%d-%Y-%H-%M-%S");

  ss << "-" << std::setw(6) << std::setfill('0') << microsec.count();

  return ss.str();
}

std::tuple<int, int, int> HEXtoRGB(const std::string& hexColor) {
  int r = 0;
  int g = 0;
  int b = 0;
  if (hexColor[0] == '#') {
    std::stringstream ss;
    ss << std::hex << hexColor.substr(1);
    unsigned hexValue;
    ss >> hexValue;
    r = (hexValue >> 16) & 0xFF;
    g = (hexValue >> 8) & 0xFF;
    b = hexValue & 0xFF;
  }
  return std::make_tuple(r, g, b);
}

std::string RGBtoHEX(const std::tuple<int, int, int>& rgb) {
  std::stringstream ss;
  ss << "#" << std::hex << std::setfill('0') << std::setw(2) << std::uppercase << std::get<0>(rgb) << std::setw(2)
     << std::get<1>(rgb) << std::setw(2) << std::get<2>(rgb);
  return ss.str();
}

std::tuple<double, double, double> RGBtoHSV(const std::tuple<int, int, int>& rgb) {
  double r = std::get<0>(rgb) / 255.0;
  double g = std::get<1>(rgb) / 255.0;
  double b = std::get<2>(rgb) / 255.0;

  double max = std::max({r, g, b});
  double min = std::min({r, g, b});
  double delta = max - min;
  double h = 0.0;
  double s = 0.0;
  double v = max;

  if (delta > 0.0) {
    s = delta / max;
    if (max == r) {
      h = 60 * std::fmod((g - b) / delta, 6.0);
    } else if (max == g) {
      h = 60 * ((b - r) / delta + 2.0);
    } else {
      h = 60 * ((r - g) / delta + 4.0);
    }
  }

  if (h < 0.0) {
    h += 360.0;
  }

  return std::make_tuple(h, s, v);
}

std::tuple<int, int, int> HSVtoRGB(const std::tuple<double, double, double>& hsv) {
  double h = std::get<0>(hsv);
  double s = std::get<1>(hsv);
  double v = std::get<2>(hsv);

  double c = v * s;
  double x = c * (1 - std::fabs(std::fmod(h / 60.0, 2) - 1));
  double m = v - c;

  double rPrime = 0;
  double gPrime = 0;
  double bPrime = 0;

  if (h < 60) {
    rPrime = c;
    gPrime = x;
  } else if (h < 120) {
    rPrime = x;
    gPrime = c;
  } else if (h < 180) {
    gPrime = c;
    bPrime = x;
  } else if (h < 240) {
    gPrime = x;
    bPrime = c;
  } else if (h < 300) {
    rPrime = x;
    bPrime = c;
  } else {
    rPrime = c;
    bPrime = x;
  }

  int r = std::round((rPrime + m) * 255);
  int g = std::round((gPrime + m) * 255);
  int b = std::round((bPrime + m) * 255);

  return std::make_tuple(r, g, b);
}

std::pair<std::string, std::size_t> MetricEncodingGroup(const std::string& encoding) {
  const std::string prefix = "RotatedSurfaceCode(";
  if (encoding.starts_with(prefix) && encoding.ends_with(')')) {
    const auto value = encoding.substr(prefix.size(), encoding.size() - prefix.size() - 1);
    if (!value.empty() && std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isdigit(c); })) {
      return {"RotatedSurfaceCode", ParseUInt64(value, "MetricEncodingGroup distance")};
    }
  }
  return {encoding, 0};
}

std::string MetricBaseColor(std::size_t index) {
  if (index < COLORS.size()) {
    return COLORS[index];
  }
  std::vector<double> hues;
  for (const auto& color : COLORS) {
    hues.push_back(std::get<0>(RGBtoHSV(HEXtoRGB(color))));
  }
  double hue = 0;
  for (std::size_t next = COLORS.size(); next <= index; ++next) {
    std::sort(hues.begin(), hues.end());
    double largestGap = -1;
    for (std::size_t i = 0; i < hues.size(); ++i) {
      const double end = ((i + 1 < hues.size()) ? hues[i + 1] : hues[0] + 360);
      if (end - hues[i] > largestGap) {
        largestGap = end - hues[i];
        hue = std::fmod(hues[i] + largestGap / 2, 360.0);
      }
    }
    hues.push_back(hue);
  }
  return RGBtoHEX(HSVtoRGB({hue, 1.0, 1.0}));
}

void MetricSeriesStyles::Register(
    const std::string& circuit,
    const std::string& noise,
    const std::string& encoding,
    const std::string& simulator) {
  const auto [family, distance] = MetricEncodingGroup(encoding);
  groups[{circuit, noise, family, simulator}].insert(distance);
  const auto separator = noise.find('[');
  channels.insert({noise.substr(0, separator), simulator});
  encodings[family].insert(distance);
  patterns.insert({family, (separator == std::string::npos) ? "" : noise.substr(separator)});
}

MetricSeriesStyle MetricSeriesStyles::Get(
    const std::string& circuit,
    const std::string& noise,
    const std::string& encoding,
    const std::string& simulator,
    const std::string& decoder,
    const std::string& estimator,
    bool darkMode) const {
  const auto [family, distance] = MetricEncodingGroup(encoding);
  const auto group = groups.find({circuit, noise, family, simulator});
  if (group == groups.end() || !group->second.contains(distance)) {
    throw std::invalid_argument("MetricSeriesStyles: unregistered context");
  }
  const auto separator = noise.find('[');
  const auto channel = channels.find({noise.substr(0, separator), simulator});
  auto color = MetricBaseColor(std::distance(channels.begin(), channel));
  const auto& distances = encodings.at(family);
  if (distances.size() > 1) {
    const double rank = static_cast<double>(std::distance(distances.begin(), distances.find(distance))) /
        static_cast<double>(distances.size() - 1);
    const double hue = std::get<0>(RGBtoHSV(HEXtoRGB(color)));
    // Light-to-dark distance ordering, with a brighter floor on black backgrounds.
    color = RGBtoHEX(HSVtoRGB({hue, 0.45 + 0.45 * rank, darkMode ? 1.0 - 0.22 * rank : 0.9 - 0.35 * rank}));
  }
  const auto normalizedDecoder = Decoding::ConstructDecoderIdentifier(decoder);
  const auto decoderFamily = ParseParameterizedIdentifier(normalizedDecoder).first;
  if (decoderFamily != "MWPM" && normalizedDecoder != "NATIVE") {
    throw std::invalid_argument("MetricSeriesStyles: unsupported decoder " + decoder);
  }
  const auto pattern = patterns.find({family, (separator == std::string::npos) ? "" : noise.substr(separator)});
  const std::map<std::string, int> estimators{{"", 0}, {"NIS", 0}, {"IS", 1}, {"RIS", 2}};
  const int patternIndex = static_cast<int>(std::distance(patterns.begin(), pattern)) +
      static_cast<int>(patterns.size()) * estimators.at(estimator);
  const std::map<std::string, int> decoderPatterns{
      {"NATIVE", 0}, {"MWPM", 1}, {"MWPM(UniformGeneral)", 2}, {"MWPM(UniformPauli)", 3}};
  const int dash =
      1 + patternIndex * (compareDecoders ? 4 : 1) + (compareDecoders ? decoderPatterns.at(normalizedDecoder) : 0);
  const std::array<int, 6> markers{7, 5, 9, 13, 11, 3};
  const auto encodingIndex = static_cast<std::size_t>(std::distance(encodings.begin(), encodings.find(family)));
  int marker = markers[encodingIndex % markers.size()];
  if ((simulator == "StateVector" || simulator == "DensityMatrix" || simulator == "FrameFactoredStateVector") &&
      marker != 3) {
    --marker;
  }
  return {color, dash, marker};
}

MetricSeriesStyles BuildMetricSeriesStyles(const Configurator& cfg) {
  MetricSeriesStyles styles(cfg.decoders.size() > 1);
  for (const auto& parent : cfg.circuitConfigs) {
    auto circuits = Circuit::GetComponentCircuitConfigurations(parent);
    circuits.push_back(parent);
    for (const auto& circuit : circuits) {
      for (const auto& noise : cfg.noises) {
        for (const auto& encoding : cfg.encodings) {
          for (const auto& simulator : cfg.simulators) {
            styles.Register(circuit, noise, encoding, simulator);
          }
        }
      }
    }
  }
  return styles;
}

std::vector<std::string> GetColorShades(const std::string& hexColor, std::size_t numShades) {
  if (numShades == 0) {
    throw std::invalid_argument("GetColorShades: numShades must be positive.");
  }

  auto [h, s, v] = RGBtoHSV(HEXtoRGB(hexColor));
  const std::size_t numLightShades = (numShades - 1) / 2;
  const std::size_t numDarkShades = numShades - 1 - numLightShades;
  double minSaturation = 0.5;
  double minValue = 0.5;
  double darkStepV = (1.0 - minValue) / std::max(numDarkShades, std::size_t{1});
  double lightStepS = (1.0 - minSaturation) / std::max(numLightShades, std::size_t{1});
  std::vector<std::string> shades;

  for (std::size_t i = 0; i < numLightShades; i++) {
    double lightS = minSaturation + (i * lightStepS);
    shades.push_back(RGBtoHEX(HSVtoRGB(std::make_tuple(h, lightS, v))));
  }
  shades.push_back(hexColor);
  for (std::size_t i = 1; i <= numDarkShades; i++) {
    double darkV = 1.0 - (i * darkStepV);
    shades.push_back(RGBtoHEX(HSVtoRGB(std::make_tuple(h, s, darkV))));
  }

  return shades;
}

std::vector<std::pair<std::size_t, std::string>> BuildFaultCountTrialCountLabels(
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        exactByEstimator,
    const std::string& estimator,
    const std::vector<std::string>& sourceCircuits,
    double xMin,
    double xMax) {
  std::map<std::size_t, std::vector<double>> trialCountsByFaultCount;
  if (!exactByEstimator.contains(estimator)) {
    return {};
  }
  for (const auto& sourceCircuit : sourceCircuits) {
    if (!exactByEstimator.at(estimator).contains(sourceCircuit)) {
      continue;
    }
    const auto& collatedSeries = exactByEstimator.at(estimator).at(sourceCircuit);
    if (collatedSeries.size() < 6 || collatedSeries[0].empty()) {
      continue;
    }
    const auto& faultCountColumn = collatedSeries[0];
    const auto& trialCountColumn = collatedSeries[5];
    for (std::size_t rowIndex = 0; rowIndex < faultCountColumn.size() && rowIndex < trialCountColumn.size();
         ++rowIndex) {
      const auto roundedFaultCount = std::llround(faultCountColumn[rowIndex]);
      if (roundedFaultCount < 0) {
        continue;
      }
      const std::size_t faultCount = roundedFaultCount;
      if (faultCount < xMin || faultCount > xMax) {
        continue;
      }
      if (trialCountColumn[rowIndex] <= 0.0) {
        continue;
      }
      trialCountsByFaultCount[faultCount].push_back(trialCountColumn[rowIndex]);
    }
  }

  std::vector<std::pair<std::size_t, std::string>> labels;
  labels.reserve(trialCountsByFaultCount.size());
  for (const auto& [faultCount, trialCounts] : trialCountsByFaultCount) {
    if (trialCounts.empty()) {
      continue;
    }
    const double averageTrialCount = std::accumulate(trialCounts.begin(), trialCounts.end(), 0.0) / trialCounts.size();
    labels.emplace_back(faultCount, std::to_string(std::llround(averageTrialCount)));
  }
  return labels;
}

std::vector<std::string> PrepareFaultCountPlotsForTarget(
    const Configurator& cfg,
    const std::string& targetCircuit,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& decoderScheme,
    const std::filesystem::path& targetChannelDir,
    const std::string& expectationImageStem,
    const std::string& varianceImageStem,
    const std::vector<std::vector<double>>& probabilitySeries,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        exactByEstimator,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        fitByEstimator,
    const std::vector<std::string>& trialCountSourceCircuits,
    const std::string& trialCountLookupEstimator,
    double referenceNoiseParameter,
    double coverageTarget,
    const std::string& sweepFactorAttribute,
    const std::string& probabilitySeriesLabel,
    const MetricSeriesStyles* sharedStyles) {
  MetricSeriesStyles localStyles;
  if (!sharedStyles) {
    localStyles = BuildMetricSeriesStyles(cfg);
    localStyles.Register(targetCircuit, noiseScheme, encodingScheme, "StabilizerState");
  }
  const auto& styles = (sharedStyles ? *sharedStyles : localStyles);
  const auto probabilityStyle =
      styles.Get(targetCircuit, noiseScheme, encodingScheme, "StabilizerState", decoderScheme, "", cfg.darkMode);
  std::filesystem::create_directories(targetChannelDir);
  const std::string safeTargetCircuit = SanitizeFilenameToken(targetCircuit);
  const std::string subtitle = "Circuit: " + targetCircuit + " | Encoding: " + encodingScheme +
      " | Decoder: " + decoderScheme + "\\nNoise: " + noiseScheme + " | Simulator: StabilizerState" +
      " | Noise Placement: " + NoisePlacementToString(cfg.noisePlacement) + "\\n" + cfg.physicalMetric + ": " +
      ToScientificString(referenceNoiseParameter);

  const std::pair<double, double> xRange =
      ComputeSignificantFaultCountRange(probabilitySeries, coverageTarget, sweepFactorAttribute);

  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> rangedFits;
  for (const auto& [estimator, targets] : fitByEstimator) {
    if (targets.contains(targetCircuit)) {
      rangedFits[estimator][targetCircuit] = SliceFaultCountFit(targets.at(targetCircuit), xRange);
    }
  }

  auto MinPositiveProbabilityInRange = [](const std::vector<std::vector<double>>& series, double xMin, double xMax) {
    if (series.size() < 2) {
      return 1.0;
    }
    const auto& x = series[0];
    const auto& y = series[1];
    double minPositive = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < x.size() && i < y.size(); ++i) {
      if (x[i] < xMin || x[i] > xMax || y[i] <= 0.0) {
        continue;
      }
      minPositive = std::min(minPositive, y[i]);
    }
    if (!std::isfinite(minPositive)) {
      for (const auto& value : y) {
        if (value > 0.0) {
          minPositive = std::min(minPositive, value);
        }
      }
    }
    return std::isfinite(minPositive) ? minPositive : 1.0;
  };

  PlotCommandConfig expectationPlot;
  expectationPlot.darkMode = cfg.darkMode;
  expectationPlot.plotExtension = cfg.plotExtension;
  expectationPlot.imageFilename = (targetChannelDir / (expectationImageStem + "." + cfg.plotExtension)).string();
  expectationPlot.independentVariable = "Fault Count";
  expectationPlot.dependentVariable = "Logical Fidelity";
  expectationPlot.subtitle = subtitle;
  expectationPlot.xLogScale = false;
  expectationPlot.yLogScale = false;
  expectationPlot.yMin = 0.0;
  expectationPlot.yMax = 1.0;
  expectationPlot.enableY2Axis = true;
  expectationPlot.y2Label = "Fault Probability";
  expectationPlot.y2LogScale = true;
  expectationPlot.y2Max = 1.0;
  expectationPlot.barFillPattern = 1;
  expectationPlot.barBoxWidth = 0.8;
  expectationPlot.barBoxWidthIsRelative = false;
  expectationPlot.xMin = xRange.first;
  expectationPlot.xMax = xRange.second;
  expectationPlot.xLabelFormat = "%.0f";
  {
    const int minFaultCount = std::ceil(xRange.first + 0.5 - FAULT_COUNT_BOUND_TOLERANCE);
    const int maxFaultCount = std::floor(xRange.second - 0.5 + FAULT_COUNT_BOUND_TOLERANCE);
    if (minFaultCount <= maxFaultCount) {
      std::ostringstream xTicStream;
      xTicStream << "(";
      for (int faultCount = minFaultCount; faultCount <= maxFaultCount; ++faultCount) {
        if (faultCount > minFaultCount) {
          xTicStream << ", ";
        }
        xTicStream << '"' << faultCount << "\" " << faultCount;
      }
      xTicStream << ")";
      expectationPlot.xTics = xTicStream.str();
    }
  }
  const auto plotProbabilitySeries = FilterProbabilitySeriesToXRange(probabilitySeries, xRange.first, xRange.second);
  const std::filesystem::path plotProbabilityDataFile =
      targetChannelDir / (safeTargetCircuit + "_FaultProbability_PlotData.txt");
  WriteData(plotProbabilityDataFile, plotProbabilitySeries);
  const double minProbability = MinPositiveProbabilityInRange(plotProbabilitySeries, xRange.first, xRange.second);
  if (!sweepFactorAttribute.empty() && sweepFactorAttribute.find(':') == std::string::npos &&
      !IsInteger(sweepFactorAttribute) && IsFloatingPoint(sweepFactorAttribute)) {
    expectationPlot.y2Min = ParseFloatingPoint(sweepFactorAttribute, "FaultCount probability threshold");
  } else {
    expectationPlot.y2Min =
        std::max(minProbability * FAULT_COUNT_PROBABILITY_AXIS_LOWER_FACTOR, std::numeric_limits<double>::min());
  }
  expectationPlot.dataFileInfo.emplace_back(
      plotProbabilityDataFile.string(), "1:2", probabilitySeriesLabel, probabilityStyle.color, -1);
  expectationPlot.dataSeriesStyles[0] = "boxes";
  expectationPlot.dataSeriesAxes[0] = "x1y2";
  expectationPlot.faultCountTrialCountLabels = BuildFaultCountTrialCountLabels(
      exactByEstimator, trialCountLookupEstimator, trialCountSourceCircuits, xRange.first, xRange.second);

  PlotCommandConfig variancePlot = expectationPlot;
  variancePlot.imageFilename = (targetChannelDir / (varianceImageStem + "." + cfg.plotExtension)).string();
  variancePlot.dependentVariable = "Variance";
  variancePlot.enableY2Axis = false;
  variancePlot.yLogScale = false;
  variancePlot.dataFileInfo.clear();
  variancePlot.dataSeriesStyles.clear();
  variancePlot.dataSeriesPointTypes.clear();
  variancePlot.dataSeriesAxes.clear();
  variancePlot.faultCountTrialCountLabels.clear();

  // Bars, estimates and bands share the context color; estimators differ by fit and variance line pattern.
  double maxVarianceY = 0.0;
  const auto UpdateMaxVariance = [&](const auto& series) {
    if (series.size() < 3) {
      return;
    }
    const auto pointCount = std::min(series[0].size(), series[2].size());
    for (std::size_t i = 0; i < pointCount; ++i) {
      if (series[0][i] + 0.5 < xRange.first || series[0][i] - 0.5 > xRange.second) {
        continue;
      }
      maxVarianceY = std::max(maxVarianceY, series[2][i]);
    }
  };
  std::size_t expectationSeriesIndex = 1;
  std::size_t varianceSeriesIndex = 0;
  for (const auto& estimator : cfg.estimators) {
    const auto style = styles.Get(
        targetCircuit, noiseScheme, encodingScheme, "StabilizerState", decoderScheme, estimator, cfg.darkMode);
    const auto& estimatorColor = style.color;
    const int estimatorDash = style.dashType;

    if (exactByEstimator.contains(estimator) && exactByEstimator.at(estimator).contains(targetCircuit)) {
      const auto plotExactCollated = FilterCollatedSeriesToFaultCountRange(
          exactByEstimator.at(estimator).at(targetCircuit), xRange.first, xRange.second);
      UpdateMaxVariance(plotExactCollated);
      const auto estimatorExactFile = targetChannelDir / (safeTargetCircuit + "_" + estimator + "_Exact.txt");
      if (plotExactCollated.size() >= 3 && !plotExactCollated[0].empty()) {
        WriteData(estimatorExactFile, plotExactCollated);
      }
      if (plotExactCollated.size() >= 5 && !plotExactCollated[0].empty()) {
        const auto plotExactExpectationSeries = ExtractColumns(plotExactCollated, {0, 1, 3, 4});
        ValidateFaultCountExpectationPlotSeries(plotExactExpectationSeries, estimatorExactFile.string());
        expectationPlot.dataFileInfo.emplace_back(
            estimatorExactFile.string(), "1:2:4:5", "Exact (" + estimator + ")", estimatorColor, -1);
        expectationPlot.dataSeriesStyles[expectationSeriesIndex] = "yerrorbars";
        expectationPlot.dataSeriesPointTypes[expectationSeriesIndex] = style.pointType;
        expectationPlot.dataSeriesAxes[expectationSeriesIndex] = "x1y1";
        expectationSeriesIndex++;
      }
      if (plotExactCollated.size() >= 3 && !plotExactCollated[0].empty()) {
        variancePlot.dataFileInfo.emplace_back(
            estimatorExactFile.string(), "1:3", "Exact Variance (" + estimator + ")", estimatorColor, estimatorDash);
        variancePlot.dataSeriesStyles[varianceSeriesIndex] = "linespoints";
        variancePlot.dataSeriesPointTypes[varianceSeriesIndex] = style.pointType;
        variancePlot.dataSeriesAxes[varianceSeriesIndex] = "x1y1";
        varianceSeriesIndex++;
      }
    }

    if (rangedFits.contains(estimator) && rangedFits.at(estimator).contains(targetCircuit)) {
      const auto plotFitCollated = FilterPlotRange(
          FilterNonNegativeXSeries(rangedFits.at(estimator).at(targetCircuit)), xRange.first, xRange.second);
      UpdateMaxVariance(plotFitCollated);
      const auto estimatorFitFile = targetChannelDir / (safeTargetCircuit + "_" + estimator + "_Fit.txt");
      if (plotFitCollated.size() >= 3 && !plotFitCollated[0].empty()) {
        WriteData(estimatorFitFile, plotFitCollated);
      }
      if (plotFitCollated.size() >= 5 && !plotFitCollated[0].empty()) {
        const auto plotFitExpectationSeries = ExtractColumns(plotFitCollated, {0, 1, 3, 4});
        ValidateFaultCountExpectationPlotSeries(plotFitExpectationSeries, estimatorFitFile.string());
        expectationPlot.dataFileInfo.emplace_back(estimatorFitFile.string(), "1:4:5", "", estimatorColor, -1);
        expectationPlot.dataSeriesStyles[expectationSeriesIndex] = "filledcurves";
        expectationPlot.dataSeriesAxes[expectationSeriesIndex] = "x1y1";
        expectationSeriesIndex++;
        expectationPlot.dataFileInfo.emplace_back(
            estimatorFitFile.string(), "1:2", "Fit (" + estimator + ")", estimatorColor, estimatorDash);
        expectationPlot.dataSeriesStyles[expectationSeriesIndex] = "linespoints-key";
        expectationPlot.dataSeriesPointTypes[expectationSeriesIndex] = style.pointType;
        expectationPlot.dataSeriesAxes[expectationSeriesIndex] = "x1y1";
        expectationSeriesIndex++;
      }
      if (plotFitCollated.size() >= 3 && !plotFitCollated[0].empty()) {
        variancePlot.dataFileInfo.emplace_back(
            estimatorFitFile.string(), "1:3", "Fit Variance (" + estimator + ")", estimatorColor, estimatorDash);
        variancePlot.dataSeriesStyles[varianceSeriesIndex] = "linespoints-key";
        variancePlot.dataSeriesPointTypes[varianceSeriesIndex] = style.pointType;
        variancePlot.dataSeriesAxes[varianceSeriesIndex] = "x1y1";
        varianceSeriesIndex++;
      }
    }
  }

  if (!variancePlot.dataFileInfo.empty()) {
    variancePlot.yMin = 0.0;
    variancePlot.yMax = std::max(maxVarianceY * VISUALIZATION_Y_RANGE_UPPER_FACTOR, VARIANCE_PLOT_MINIMUM_Y_MAX);
  }

  std::vector<std::string> commands;
  commands.push_back(BuildGnuplotCommand(expectationPlot));
  if (!variancePlot.dataFileInfo.empty()) {
    commands.push_back(BuildGnuplotCommand(variancePlot));
  }
  return commands;
}

std::string PrepareAcceptanceProbabilityPlot(
    const Configurator& cfg,
    const FaultCountData& data,
    const std::filesystem::path& directory,
    const std::string& stem,
    const std::string& caption) {
  if (data.acceptance.at(0).empty()) {
    return {};
  }
  std::filesystem::create_directories(directory);
  const auto probabilityFile = directory / (stem + "_Data.txt");
  const auto observedFile = directory / (stem + "_Observed.txt");
  WriteData(probabilityFile, data.acceptance);
  WriteData(observedFile, data.acceptanceObservations);
  const auto range =
      ComputeSignificantFaultCountRange({data.acceptance[0], data.acceptance[1]}, cfg.confidenceLevel / 100.0);
  std::ostringstream command;
  const std::string foreground = " textcolor rgb '" + ThemePlotColor("black", cfg.darkMode) + "'";
  command << "reset\nset terminal " << PLOT_EXTENSIONS.at(cfg.plotExtension)
          << " enhanced font 'Arial,20' size 1800,1100 background rgb '" << ThemePlotColor("white", cfg.darkMode)
          << "'\n";
  WriteGnuplotTheme(command, cfg.darkMode);
  command << "set output " << GnuplotSingleQuoted((directory / (stem + "." + cfg.plotExtension)).string()) << "\n"
          << "set multiplot layout 2,1 title " << FormatGnuplotHeading(caption, "1800,1100", "Arial,20") << foreground
          << "\n"
          << "set key" << foreground << "\n"
          << "set xrange [-0.5:" << std::max(ACCEPTANCE_PLOT_MINIMUM_FAULT_COUNT_AXIS_MAX, range.second)
          << "]\nset xlabel 'Fault Count k'" << foreground << "\n"
          << "set grid ytics\nset boxwidth 0.8 absolute\nset style fill solid 0.4\n"
          << "set yrange [0:*]\nset ylabel 'P(k)'" << foreground << "\nplot "
          << GnuplotSingleQuoted(probabilityFile.string()) << " using 1:2 with boxes lc rgb '#3399cc' title '"
          << (data.averagedAcceptance ? "Mean constituent P(k)" : "Unconditional P(k)") << "'\n"
          << "set yrange [0:" << ACCEPTANCE_PLOT_PROBABILITY_AXIS_MAX << "]\nset ylabel 'P(A|k)'" << foreground
          << "\nset tics" << foreground << "\nset title '"
          << (data.averagedAcceptance ? "Independent component means; not a conditioning identity"
                                      : "Fitted acceptance; acceptance-model uncertainty excluded")
          << "'" << foreground << "\n"
          << "plot " << GnuplotSingleQuoted(probabilityFile.string())
          << " using 1:3 with boxes lc rgb '#ee9933' title 'Predicted P(A|k)'";
  if (!data.acceptanceObservations[0].empty()) {
    command << ", " << GnuplotSingleQuoted(observedFile.string()) << " using 1:($2/$3) with points pt 7 ps 1.4 lc rgb '"
            << ThemePlotColor("black", cfg.darkMode) << "' title 'Observed accepted / attempted'";
  }
  command << "\nunset multiplot\nunset output\n";
  std::ofstream script(directory / (stem + ".gnuplot"));
  script << command.str();
  return command.str();
}

std::vector<std::vector<double>> SortProbabilitySeriesByFaultCount(
    const std::vector<std::vector<double>>& probabilitySeries) {
  if (probabilitySeries.size() < 2 || probabilitySeries[0].empty()) {
    return probabilitySeries;
  }
  const auto& probabilityX = probabilitySeries[0];
  const auto& probabilityY = probabilitySeries[1];
  std::map<std::size_t, double> massByFaultCount;
  for (std::size_t i = 0; i < probabilityX.size() && i < probabilityY.size(); ++i) {
    const auto roundedFaultCount = std::llround(probabilityX[i]);
    if (roundedFaultCount >= 0) {
      const std::size_t faultCount = roundedFaultCount;
      massByFaultCount[faultCount] += probabilityY[i];
    }
  }
  std::vector<double> sortedX;
  std::vector<double> sortedY;
  sortedX.reserve(massByFaultCount.size());
  sortedY.reserve(massByFaultCount.size());
  for (const auto& [faultCount, probability] : massByFaultCount) {
    sortedX.push_back(faultCount);
    sortedY.push_back(probability);
  }
  return {sortedX, sortedY};
}

std::vector<std::vector<double>> FilterProbabilitySeriesToXRange(
    const std::vector<std::vector<double>>& probabilitySeries,
    double xMin,
    double xMax) {
  const auto sortedSeries = SortProbabilitySeriesByFaultCount(probabilitySeries);
  if (sortedSeries.size() < 2 || sortedSeries[0].empty()) {
    return sortedSeries;
  }
  const int minFaultCount = std::ceil(xMin + 0.5 - FAULT_COUNT_BOUND_TOLERANCE);
  const int maxFaultCount = std::floor(xMax - 0.5 + FAULT_COUNT_BOUND_TOLERANCE);
  if (minFaultCount > maxFaultCount) {
    return {};
  }
  const auto& probabilityX = sortedSeries[0];
  const auto& probabilityY = sortedSeries[1];
  std::vector<double> filteredX;
  std::vector<double> filteredY;
  for (std::size_t i = 0; i < probabilityX.size() && i < probabilityY.size(); ++i) {
    const int faultCount = std::llround(probabilityX[i]);
    if (faultCount < minFaultCount || faultCount > maxFaultCount || probabilityY[i] <= 0.0) {
      continue;
    }
    filteredX.push_back(faultCount);
    filteredY.push_back(probabilityY[i]);
  }
  return {filteredX, filteredY};
}

std::vector<std::vector<double>> FilterCollatedSeriesToFaultCountRange(
    const std::vector<std::vector<double>>& collatedSeries,
    double xMin,
    double xMax) {
  if (collatedSeries.empty() || collatedSeries[0].empty()) {
    return collatedSeries;
  }
  const int minFaultCount = std::ceil(xMin + 0.5 - FAULT_COUNT_BOUND_TOLERANCE);
  const int maxFaultCount = std::floor(xMax - 0.5 + FAULT_COUNT_BOUND_TOLERANCE);
  if (minFaultCount > maxFaultCount) {
    return {};
  }
  const auto& faultCountColumn = collatedSeries[0];
  std::vector<std::size_t> keptRowIndices;
  keptRowIndices.reserve(faultCountColumn.size());
  for (std::size_t rowIndex = 0; rowIndex < faultCountColumn.size(); ++rowIndex) {
    const int faultCount = std::llround(faultCountColumn[rowIndex]);
    if (faultCount >= minFaultCount && faultCount <= maxFaultCount) {
      keptRowIndices.push_back(rowIndex);
    }
  }
  std::vector<std::vector<double>> filteredSeries(collatedSeries.size());
  for (std::size_t columnIndex = 0; columnIndex < collatedSeries.size(); ++columnIndex) {
    filteredSeries[columnIndex].reserve(keptRowIndices.size());
    for (const std::size_t rowIndex : keptRowIndices) {
      if (rowIndex < collatedSeries[columnIndex].size()) {
        filteredSeries[columnIndex].push_back(collatedSeries[columnIndex][rowIndex]);
      }
    }
  }
  return filteredSeries;
}

std::pair<double, double> ProbabilitySeriesFullBounds(const std::vector<std::vector<double>>& probabilitySeries) {
  if (probabilitySeries.size() < 2 || probabilitySeries[0].empty()) {
    return {0.0, 0.0};
  }
  const auto& probabilityX = probabilitySeries[0];
  const double fullMin = *std::min_element(probabilityX.begin(), probabilityX.end()) - 0.5;
  const double fullMax = *std::max_element(probabilityX.begin(), probabilityX.end()) + 0.5;
  return {fullMin, fullMax};
}

std::string FormatGnuplotValue(double value) {
  std::ostringstream stream;
  stream << std::setprecision(GNUPLOT_VALUE_DIGITS) << value;
  return stream.str();
}

std::string FormatTicLabel(double value, const std::string& labelFormat) {
  const std::string format = (labelFormat.empty() ? "%g" : labelFormat);
  char buffer[TIC_LABEL_BUFFER_SIZE];
  const int written = std::snprintf(buffer, sizeof(buffer), format.c_str(), value);
  if (written < 0) {
    return FormatGnuplotValue(value);
  }
  constexpr int bufferCapacity = sizeof(buffer);
  if (written < bufferCapacity) {
    return std::string(buffer);
  }

  std::vector<char> largeBuffer(written + 1);
  std::snprintf(largeBuffer.data(), largeBuffer.size(), format.c_str(), value);
  return std::string(largeBuffer.data());
}

void AddLogTic(
    std::vector<LogTic>& tics,
    double value,
    const std::string& label,
    int level,
    double axisMin,
    double axisMax) {
  if (!std::isfinite(value) || value <= 0.0 || value < axisMin * (1.0 - LOG_TIC_RELATIVE_TOLERANCE) ||
      value > axisMax * (1.0 + LOG_TIC_RELATIVE_TOLERANCE)) {
    return;
  }
  for (auto& tic : tics) {
    if (std::abs(tic.value - value) > LOG_TIC_RELATIVE_TOLERANCE * std::max(std::abs(tic.value), std::abs(value))) {
      continue;
    }
    if (tic.label.empty() && !label.empty()) {
      tic.label = label;
    }
    tic.level = std::min(tic.level, level);
    return;
  }
  tics.push_back({value, label, level});
}

PlotHeaderCache::PlotHeaderCache() : storage(std::make_unique<Storage>()) {
}
PlotHeaderCache::~PlotHeaderCache() {
  if (!Quiet() && storage->generation) {
    std::osyncstream(std::cout) << "Pixel cache: loads=" << storage->generation
                                << " live_bytes=" << storage->liveBytes->load() << " peak_bytes=" << storage->peakBytes
                                << " | " << storage->scratch->directory.string() << '\n';
  }
}

PlotFramesImage PlotFramesReadImage(const std::filesystem::path& path) {
  PlotFramesImage image(cairo_image_surface_create_from_png(path.c_str()), cairo_surface_destroy);
  if (cairo_surface_status(image.get()) != CAIRO_STATUS_SUCCESS) {
    throw std::runtime_error("Cannot read plot frame: " + path.string());
  }
  const auto format = cairo_image_surface_get_format(image.get());
  if (format != CAIRO_FORMAT_RGB24 && format != CAIRO_FORMAT_ARGB32) {
    throw std::runtime_error("Unsupported plot frame pixels: " + path.string());
  }
  cairo_surface_flush(image.get());
  return image;
}

std::shared_ptr<const PlotHeaderCache::Storage::Pixels> PlotFramesLoadLayer(
    PlotHeaderCache::Storage& cache,
    const std::filesystem::path& path,
    std::size_t& stagedBytes) {
  using Pixels = PlotHeaderCache::Storage::Pixels;
  std::promise<std::shared_ptr<const Pixels>> producer;
  std::shared_future<std::shared_ptr<const Pixels>> future;
  std::filesystem::path raw;
  bool owned;
  {
    std::lock_guard lock(cache.mutex);
    if (const auto found = cache.loaded.find(path); found != cache.loaded.end()) {
      if (auto value = found->second.lock()) {
        return value;
      }
    }
    const auto [entry, inserted] = cache.headers.try_emplace(path, producer.get_future().share());
    future = entry->second;
    owned = inserted;
    if (owned) {
      raw = cache.scratch->directory / (std::to_string(++cache.generation) + ".pixels");
    }
  }
  if (!owned) {
    return future.get();
  }
  try {
    auto image = PlotFramesReadImage(path);
    auto value = std::make_shared<Pixels>();
    value->width = cairo_image_surface_get_width(image.get());
    value->height = cairo_image_surface_get_height(image.get());
    value->format = cairo_image_surface_get_format(image.get());
    const auto stride = static_cast<std::size_t>(value->width) * 4;
    const auto size = stride * value->height;
    std::string bytes(size, '\0');
    const auto data = cairo_image_surface_get_data(image.get());
    const auto background = *reinterpret_cast<const std::uint32_t*>(data);
    value->blankRows = value->height;
    for (int y = 0; y < value->height; ++y) {
      const auto row = reinterpret_cast<const std::uint32_t*>(data + y * cairo_image_surface_get_stride(image.get()));
      std::memcpy(bytes.data() + y * stride, row, stride);
      for (int x = 0; x < value->width; ++x) {
        const auto pixel = row[x];
        if (pixel != background) {
          value->blankRows = std::min(value->blankRows, y);
        }
        if ((pixel >> 24) != 255) {
          value->lastNonopaqueRow = y;
        }
      }
    }
    RenderScratch::PublishBytes(bytes, raw);
    stagedBytes += bytes.size();
    const int fd = open(raw.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("Cannot open shared plot pixels.");
    }
    void* address = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (address == MAP_FAILED) {
      throw std::runtime_error("Cannot map shared plot pixels.");
    }
    cache.liveBytes->fetch_add(size);
    value->bytes = {
        static_cast<const char*>(address),
        [size, raw, scratch = cache.scratch, live = cache.liveBytes](const char* pixels) {
          munmap(const_cast<char*>(pixels), size);
          std::error_code error;
          std::filesystem::remove(raw, error);
          if (error && Verbose()) {
            std::osyncstream(std::cerr) << "Warning: cannot remove plot pixels: " << raw << ": " << error.message()
                                        << '\n';
          }
          live->fetch_sub(size);
        }};
    {
      std::lock_guard lock(cache.mutex);
      cache.peakBytes = std::max(cache.peakBytes, cache.liveBytes->load());
      cache.loaded[path] = value;
      producer.set_value(value);
      cache.headers.erase(path);
    }
    return value;
  } catch (...) {
    std::error_code error;
    std::filesystem::remove(raw, error);
    std::lock_guard lock(cache.mutex);
    producer.set_exception(std::current_exception());
    cache.headers.erase(path);
    throw;
  }
}

std::string PlotFramesWriteImage(cairo_surface_t* image, const std::filesystem::path& path) {
  std::string bytes;
  const auto Append = [](void* target, const unsigned char* data, unsigned size) noexcept {
    try {
      static_cast<std::string*>(target)->append(reinterpret_cast<const char*>(data), size);
    } catch (...) {
      return CAIRO_STATUS_WRITE_ERROR;
    }
    return CAIRO_STATUS_SUCCESS;
  };
  if (faultsim_write_png(image, Append, &bytes) != CAIRO_STATUS_SUCCESS) {
    throw std::runtime_error("Cannot encode plot frame: " + path.string());
  }
  RenderScratch::PublishBytes(bytes, path);
  return bytes;
}

void PlotFramesConvertRow(
    const std::uint32_t* source,
    unsigned char* target,
    int width,
    cairo_format_t format,
    int channels,
    bool clamp) {
  for (int x = 0; x < width; ++x) {
    const auto pixel = source[x];
    const unsigned a = ((format == CAIRO_FORMAT_RGB24) ? 255 : pixel >> 24);
    if (a == 255) {
      target[x * channels] = (pixel >> 16) & 255;
      target[x * channels + 1] = (pixel >> 8) & 255;
      target[x * channels + 2] = pixel & 255;
    } else {
      for (int c = 0; c < 3; ++c) {
        const unsigned channel = (pixel >> (16 - 8 * c)) & 255;
        const unsigned straight = (a ? (channel * 255 + a / 2) / a : 0);
        target[x * channels + c] = (clamp ? std::min(255u, straight) : straight);
      }
    }
    if (channels == 4) {
      target[x * channels + 3] = a;
    }
  }
}

std::string PlotFramesWriteLayers(
    const PlotHeaderCache::Storage::Pixels& body,
    const PlotHeaderCache::Storage::Pixels& header,
    const std::filesystem::path& path,
    double& encoding,
    double& publication) {
  const auto start = std::chrono::steady_clock::now();
  const bool opaque =
      (body.format == CAIRO_FORMAT_RGB24 || (body.lastNonopaqueRow < header.height && header.lastNonopaqueRow < 0));
  const int channels = (opaque ? 3 : 4);
  std::string bytes;
  std::vector<unsigned char> row(body.width * 4);
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = (png ? png_create_info_struct(png) : nullptr);
  if (!png || !info) {
    if (png) {
      png_destroy_write_struct(&png, nullptr);
    }
    throw std::runtime_error("Cannot allocate plot PNG writer.");
  }
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_write_struct(&png, &info);
    throw std::runtime_error("Cannot encode plot frame: " + path.string());
  }
  png_set_write_fn(
      png,
      &bytes,
      [](png_structp writer, png_bytep data, png_size_t size) {
        bool failed = false;
        try {
          static_cast<std::string*>(png_get_io_ptr(writer))->append(reinterpret_cast<char*>(data), size);
        } catch (...) {
          failed = true;
        }
        if (failed) {
          png_error(writer, "PNG output failed");
        }
      },
      nullptr);
  png_set_compression_level(png, PLOT_PNG_COMPRESSION_LEVEL);
  png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_NONE);
  png_set_IHDR(
      png,
      info,
      body.width,
      body.height,
      8,
      opaque ? PNG_COLOR_TYPE_RGB : PNG_COLOR_TYPE_RGBA,
      PNG_INTERLACE_NONE,
      PNG_COMPRESSION_TYPE_DEFAULT,
      PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  for (int y = 0; y < body.height; ++y) {
    const auto& layer = ((y < header.height) ? header : body);
    const auto source = reinterpret_cast<const std::uint32_t*>(layer.bytes.get()) + y * body.width;
    PlotFramesConvertRow(source, row.data(), body.width, body.format, channels, false);
    png_write_row(png, row.data());
  }
  png_write_end(png, info);
  png_destroy_write_struct(&png, &info);
  const auto encoded = std::chrono::steady_clock::now();
  RenderScratch::PublishBytes(bytes, path);
  encoding += std::chrono::duration<double>(encoded - start).count();
  publication += std::chrono::duration<double>(std::chrono::steady_clock::now() - encoded).count();
  return bytes;
}

void CropPlotHeader(const std::filesystem::path& path, std::optional<unsigned> requestedHeight) {
  auto original = PlotFramesReadImage(path);
  const int width = cairo_image_surface_get_width(original.get());
  unsigned height = requestedHeight.value_or(1);
  if (!requestedHeight) {
    const auto pixels = cairo_image_surface_get_data(original.get());
    const auto background = *reinterpret_cast<const std::uint32_t*>(pixels);
    for (int y = 0; y < cairo_image_surface_get_height(original.get()); ++y) {
      const auto row =
          reinterpret_cast<const std::uint32_t*>(pixels + y * cairo_image_surface_get_stride(original.get()));
      for (int x = 0; x < width; ++x) {
        if (row[x] != background) {
          height = y + 1;
          break;
        }
      }
    }
  }
  if (!height || height >= static_cast<unsigned>(cairo_image_surface_get_height(original.get()))) {
    throw std::runtime_error("Invalid plot header height.");
  }
  PlotFramesImage cropped(
      cairo_image_surface_create(cairo_image_surface_get_format(original.get()), width, height), cairo_surface_destroy);
  if (cairo_surface_status(cropped.get()) != CAIRO_STATUS_SUCCESS) {
    throw std::runtime_error("Cannot allocate plot header.");
  }
  for (unsigned y = 0; y < height; ++y) {
    std::memcpy(
        cairo_image_surface_get_data(cropped.get()) + y * cairo_image_surface_get_stride(cropped.get()),
        cairo_image_surface_get_data(original.get()) + y * cairo_image_surface_get_stride(original.get()),
        width * 4);
  }
  cairo_surface_mark_dirty(cropped.get());
  PlotFramesWriteImage(cropped.get(), path);
}

void ComposePlotFrames(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& layers,
    const std::vector<std::filesystem::path>& outputs,
    const std::function<void(const std::string&)>& write,
    PlotHeaderCache* cache,
    const std::function<void(int, int, const PlotFrameProducer&)>& consumePixels) {
  if (!outputs.empty() && layers.size() != outputs.size()) {
    throw std::invalid_argument("Plot layers must match frame outputs.");
  }
  const auto localCache = (cache ? nullptr : std::make_unique<PlotHeaderCache>());
  auto& storage = *(cache ? cache : localCache.get())->storage;
  const auto start = std::chrono::steady_clock::now();
  double loading = 0;
  double encoding = 0;
  double publication = 0;
  double pipe = 0;
  double rawSeconds = 0;
  std::size_t stagedBytes = 0;
  std::map<std::filesystem::path, std::size_t> remaining;
  for (const auto& [body, header] : layers) {
    ++remaining[body];
    ++remaining[header];
  }
  std::map<std::filesystem::path, std::shared_ptr<const PlotHeaderCache::Storage::Pixels>> active;
  const auto Load = [&](const auto& path) {
    auto& value = active[path];
    if (!value) {
      value = PlotFramesLoadLayer(storage, path, stagedBytes);
    }
    return value;
  };
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const auto loadStart = std::chrono::steady_clock::now();
    const auto& [bodyPath, headerPath] = layers[i];
    const auto body = Load(bodyPath);
    const auto header = Load(headerPath);
    const int width = body->width;
    const int height = header->height;
    if (width != header->width || height >= body->height) {
      throw std::runtime_error("Plot header dimensions do not match graph body.");
    }
    if (height > body->blankRows) {
      throw std::runtime_error("Plot header overlaps graph artwork.");
    }
    const auto stride = static_cast<std::size_t>(width) * 4;
    loading += std::chrono::duration<double>(std::chrono::steady_clock::now() - loadStart).count();
    const auto bytes =
        (outputs.empty() ? std::string{} : PlotFramesWriteLayers(*body, *header, outputs[i], encoding, publication));
    if (consumePixels) {
      const auto rawStart = std::chrono::steady_clock::now();
      // Convert small row groups only when consumed; no second mapped raster.
      consumePixels(width, body->height, [body, header, stride](const auto& emit) {
        std::string chunk(stride * PLOT_FRAME_CHUNK_ROWS, '\0');
        for (int first = 0; first < body->height; first += PLOT_FRAME_CHUNK_ROWS) {
          const int rows = std::min(PLOT_FRAME_CHUNK_ROWS, body->height - first);
          chunk.resize(rows * stride);
          for (int r = 0; r < rows; ++r) {
            const int y = first + r;
            const auto& layer = ((y < header->height) ? header : body);
            PlotFramesConvertRow(
                reinterpret_cast<const std::uint32_t*>(layer->bytes.get()) + y * body->width,
                reinterpret_cast<unsigned char*>(chunk.data()) + r * stride,
                body->width,
                body->format,
                4,
                true);
          }
          emit(chunk);
        }
      });
      rawSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - rawStart).count();
    }
    const auto pipeStart = std::chrono::steady_clock::now();
    if (write) {
      write(bytes);
    }
    pipe += std::chrono::duration<double>(std::chrono::steady_clock::now() - pipeStart).count();
    if (--remaining[bodyPath] == 0) {
      active.erase(bodyPath);
    }
    if (--remaining[headerPath] == 0) {
      active.erase(headerPath);
    }
  }
  if (!Quiet() && !layers.empty()) {
    std::osyncstream(std::cout)
        << "Frame composition: frames=" << layers.size()
        << " elapsed=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
        << " load=" << loading << " encode=" << encoding << " publish=" << publication << " consumer=" << pipe
        << " raw=" << rawSeconds << " layer_bytes=" << stagedBytes << " | "
        << (outputs.empty() ? layers.front().first.parent_path() : outputs.front().parent_path()).string() << '\n';
  }
}

MetricSeriesStyles::MetricSeriesStyles(bool compareDecoders) : compareDecoders(compareDecoders) {
}

RenderScratch::RenderScratch() : RenderScratch(std::filesystem::absolute(LOGGING_PATH / "Temporary")) {
}

RenderScratch::RenderScratch(const std::filesystem::path& root) {
  std::filesystem::create_directories(root);
  std::random_device random;
  for (unsigned attempt = 0; attempt < RENDER_SCRATCH_CREATE_ATTEMPTS; ++attempt) {
    std::ostringstream name;
    name << "faultsim-render-" << std::hex << random() << '-' << random() << '-' << random();
    const auto candidate = root / name.str();
    std::error_code error;
    if (std::filesystem::create_directory(candidate, error)) {
      std::filesystem::permissions(candidate, std::filesystem::perms::owner_all, error);
      if (error) {
        const auto permissionError = error;
        std::filesystem::remove(candidate, error);
        throw std::filesystem::filesystem_error("Cannot protect renderer scratch", candidate, permissionError);
      }
      directory = candidate;
      return;
    }
    if (error && error != std::errc::file_exists) {
      throw std::filesystem::filesystem_error("Cannot create renderer scratch", candidate, error);
    }
  }
  throw std::runtime_error("Cannot allocate an exclusive renderer scratch directory under " + root.string());
}

RenderScratch::~RenderScratch() {
  std::error_code error;
  std::filesystem::remove_all(directory, error);
  if (error && Verbose()) {
    std::osyncstream(std::cerr) << "Warning: cannot remove renderer scratch: " << directory << ": " << error.message()
                                << '\n';
  }
}

void RenderScratch::PublishBytes(const std::string& bytes, const std::filesystem::path& target) {
  RenderScratch staging(std::filesystem::absolute(target).parent_path());
  const auto partial = staging.directory / "artifact.part";
  try {
    std::ofstream out(partial, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) {
      throw std::runtime_error("Cannot publish renderer bytes: " + target.string());
    }
    Publish(partial, target);
  } catch (...) {
    std::error_code error;
    std::filesystem::remove(partial, error);
    throw;
  }
}

void RenderScratch::Publish(const std::filesystem::path& source, const std::filesystem::path& target) {
  if (source == target) {
    return;
  }
  std::error_code error;
  std::filesystem::rename(source, target, error);
  if (!error) {
    return;
  }
  if (error != std::errc::cross_device_link) {
    throw std::filesystem::filesystem_error("Cannot publish renderer artifact", source, target, error);
  }
  RenderScratch staging(std::filesystem::absolute(target).parent_path());
  const auto partial = staging.directory / "artifact.part";
  try {
    std::filesystem::copy_file(source, partial, std::filesystem::copy_options::overwrite_existing);
    Publish(partial, target);
    std::filesystem::remove(source);
  } catch (...) {
    std::error_code error;
    std::filesystem::remove(partial, error);
    throw;
  }
}
