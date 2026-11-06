////////////////////////////////////////////////////////////
/// @file DataIO.cpp
/// @brief Circuit-layout persistence, tabular I/O, interpolation, and aggregation helpers.
///
/// Provides binary circuit-layout storage and column-oriented numeric text I/O.
/// Interpolation and aggregation helpers operate on the persisted result tables
/// used by experiment collation and plotting.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/DataIO.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Serialization.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

void SaveCircuitLayout(const CircuitLayout& circuitLayout, const std::filesystem::path& filePath) {
  std::filesystem::create_directories(filePath.parent_path());
  std::ofstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("SaveCircuitLayout : Failed to open circuit file for writing.");
  }

  std::size_t circuitDepth = circuitLayout.size();
  file.write(reinterpret_cast<const char*>(&circuitDepth), sizeof(std::size_t));

  for (const auto& instructionCycle : circuitLayout) {
    std::size_t numOperationTypes = instructionCycle.size();
    file.write(reinterpret_cast<const char*>(&numOperationTypes), sizeof(std::size_t));

    for (const auto& [operationType, qubits] : instructionCycle) {
      std::size_t operationTypeLength = operationType.size();
      file.write(reinterpret_cast<const char*>(&operationTypeLength), sizeof(std::size_t));
      file.write(operationType.data(), operationTypeLength);

      std::size_t numQubits = qubits.size();
      file.write(reinterpret_cast<const char*>(&numQubits), sizeof(std::size_t));

      for (const auto& qubit : qubits) {
        std::size_t qubitDimension = qubit.size();
        file.write(reinterpret_cast<const char*>(&qubitDimension), sizeof(std::size_t));
        for (std::uint16_t cord : qubit) {
          file.write(reinterpret_cast<const char*>(&cord), sizeof(std::uint16_t));
        }
      }
    }
  }
}

CircuitLayout LoadCircuitLayout(const std::filesystem::path& filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("LoadCircuitLayout : Failed to open circuit file for reading.");
  }

  const auto circuitDepth = ReadBinaryPod<std::size_t>(file, filePath);
  ValidateBinaryPayloadSize(file, circuitDepth, sizeof(std::size_t), filePath);
  CircuitLayout circuitLayout(circuitDepth);

  for (std::size_t cycle = 0; cycle < circuitDepth; cycle++) {
    const auto numOperationTypes = ReadBinaryPod<std::size_t>(file, filePath);
    ValidateBinaryPayloadSize(file, numOperationTypes, 2 * sizeof(std::size_t), filePath);

    for (std::size_t operationIndex = 0; operationIndex < numOperationTypes; operationIndex++) {
      const auto operationTypeLength = ReadBinaryPod<std::size_t>(file, filePath);
      ValidateBinaryPayloadSize(file, operationTypeLength, 1, filePath);

      std::string operationType(operationTypeLength, ' ');
      file.read(operationType.data(), static_cast<std::streamsize>(operationTypeLength));

      const auto numQubits = ReadBinaryPod<std::size_t>(file, filePath);
      ValidateBinaryPayloadSize(file, numQubits, sizeof(std::size_t), filePath);

      circuitLayout[cycle][operationType].resize(numQubits);
      for (std::size_t qubitIndex = 0; qubitIndex < numQubits; qubitIndex++) {
        const auto qubitDimension = ReadBinaryPod<std::size_t>(file, filePath);
        ValidateBinaryPayloadSize(file, qubitDimension, sizeof(std::uint16_t), filePath);
        QubitCoordinates qubit(qubitDimension);
        for (std::size_t cord = 0; cord < qubitDimension; cord++) {
          qubit[cord] = ReadBinaryPod<std::uint16_t>(file, filePath);
        }
        circuitLayout[cycle][operationType][qubitIndex] = qubit;
      }
    }
  }
  return circuitLayout;
}

void WriteData(const std::filesystem::path& filename, const std::vector<std::vector<double>>& columns) {
  if (columns.empty()) {
    return;
  }

  std::size_t rowCount = columns[0].size();
  for (const auto& col : columns) {
    if (col.size() != rowCount) {
      throw std::runtime_error("WriteData: All columns must have the same number of rows.");
    }
  }

  std::filesystem::create_directories(filename.parent_path());
  std::ofstream out(filename);
  if (!out.is_open()) {
    throw std::runtime_error("WriteData: Failed to open file for writing: " + filename.string());
  }

  // Preserve the table's scientific precision without constructing a locale-aware
  // stream for every value. Filenames and identifier formatting are unchanged.
  std::string buffer;
  buffer.reserve(65536);
  for (std::size_t row = 0; row < rowCount; row++) {
    for (std::size_t col = 0; col < columns.size(); col++) {
      const double value = columns[col][row];
      int precision = std::numeric_limits<double>::max_digits10;
      const double delta = 1.0 - value;
      if (value > 0.0 && value < 1.0 && delta > 1e-12 && delta < 1e-3) {
        precision = std::max(precision, static_cast<int>(std::ceil(-std::log10(delta))) + precision - 3);
      }
      char number[128];
      const auto result =
          std::to_chars(number, number + sizeof(number), value, std::chars_format::scientific, precision);
      if (result.ec != std::errc{}) {
        throw std::runtime_error("WriteData: Cannot format numeric value.");
      }
      buffer.append(number, result.ptr);
      if (col + 1 < columns.size()) {
        buffer += '\t';
      }
    }
    buffer += '\n';
    if (buffer.size() >= 65536) {
      out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
      buffer.clear();
    }
  }
  out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
  out.close();
  if (!out) {
    throw std::runtime_error("WriteData: Failed writing file: " + filename.string());
  }
}

std::string FormatLogGroupedPointColumns(const std::vector<double>& points, int precision) {
  if (points.empty()) {
    return "";
  }

  constexpr int nonPositiveColumn = std::numeric_limits<int>::min();
  std::vector<double> sortedPoints = points;
  std::sort(sortedPoints.begin(), sortedPoints.end());

  std::map<int, std::vector<std::string>> formattedColumns;
  std::size_t longestCell = 0;
  for (const double point : sortedPoints) {
    int decade = nonPositiveColumn;
    if (point > 0.0) {
      decade = std::floor(std::log10(point));
      const double normalized = point / std::pow(10.0, decade);
      if (std::abs(normalized - 10.0) <= 1e-12) {
        ++decade;
      } else if (std::abs(normalized - 1.0) <= 1e-12) {
        // Keep exact powers of ten in their natural decade.
      } else if (normalized < 1.0) {
        --decade;
      }
    }

    std::string formattedPoint = ToScientificString(point, precision);
    longestCell = std::max(longestCell, formattedPoint.size());
    formattedColumns[decade].push_back(std::move(formattedPoint));
  }

  std::vector<std::vector<std::string>> columns;
  columns.reserve(formattedColumns.size());
  std::size_t rowCount = 0;
  for (auto& [decade, column] : formattedColumns) {
    (void)decade;
    rowCount = std::max(rowCount, column.size());
    columns.push_back(std::move(column));
  }

  const std::size_t cellWidth = longestCell + 4;
  std::ostringstream out;
  for (std::size_t row = 0; row < rowCount; ++row) {
    std::size_t lastNonEmptyColumn = 0;
    bool hasNonEmptyCell = false;
    for (std::size_t col = 0; col < columns.size(); ++col) {
      if (row < columns[col].size()) {
        lastNonEmptyColumn = col;
        hasNonEmptyCell = true;
      }
    }
    if (!hasNonEmptyCell) {
      continue;
    }

    out << "  ";
    for (std::size_t col = 0; col <= lastNonEmptyColumn; ++col) {
      const std::string cell = ((row < columns[col].size()) ? columns[col][row] : "");
      if (col < lastNonEmptyColumn) {
        out << std::left << std::setw(cellWidth) << cell;
      } else {
        out << cell;
      }
    }
    if (row + 1 < rowCount) {
      out << "\n";
    }
  }

  return out.str();
}

std::vector<std::vector<double>> ReadData(const std::filesystem::path& filename) {
  std::ifstream in(filename);
  if (!in.is_open()) {
    throw std::runtime_error("ReadData: Failed to open file for reading: " + filename.string());
  }

  std::vector<std::vector<double>> columns;
  std::string line;
  std::size_t expectedCols = 0;

  while (std::getline(in, line)) {
    std::size_t colIndex = 0;
    const char* cursor = line.data();
    const char* end = cursor + line.size();
    while (cursor != end) {
      while (cursor != end && std::isspace(static_cast<unsigned char>(*cursor))) {
        ++cursor;
      }
      if (cursor == end) {
        break;
      }
      const char* tokenEnd = cursor;
      while (tokenEnd != end && !std::isspace(static_cast<unsigned char>(*tokenEnd))) {
        ++tokenEnd;
      }
      // Floating from_chars is locale-independent and does not accept a leading '+'.
      if (*cursor == '+') {
        ++cursor;
        if (cursor == tokenEnd || *cursor == '-' || *cursor == '+') {
          throw std::runtime_error("ReadData: Invalid number in " + filename.string());
        }
      }
      double value;
      const auto parsed = std::from_chars(cursor, tokenEnd, value);
      if (parsed.ec != std::errc{} || parsed.ptr != tokenEnd) {
        throw std::runtime_error("ReadData: Invalid number in " + filename.string());
      }
      cursor = tokenEnd;
      if (colIndex >= columns.size()) {
        columns.emplace_back();
      }
      columns[colIndex].push_back(value);
      ++colIndex;
    }

    if (expectedCols == 0) {
      expectedCols = colIndex;
    } else if (colIndex != expectedCols) {
      throw std::runtime_error("ReadData: Inconsistent number of columns in rows.");
    }
  }

  return columns;
}

EstimatorStats InterpolateFromFile(
    const std::filesystem::path& filename,
    double targetX,
    std::size_t xCol,
    std::size_t yCol,
    std::size_t varianceCol,
    std::size_t yLowerCol,
    std::size_t yUpperCol) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("InterpolateFromFile: Could not open file: " + filename.string());
  }

  const std::size_t maxRelColumn = std::max({xCol, yCol, varianceCol, yLowerCol, yUpperCol});

  bool hasPrevious = false;
  double prevX = 0.0;
  double prevY = 0.0;
  double prevVariance = 0.0;
  double prevLower = 0.0;
  double prevUpper = 0.0;

  std::string line;
  while (std::getline(file, line)) {
    std::istringstream ss(line);
    std::vector<double> row;
    double val;
    while (ss >> val) {
      row.push_back(val);
    }

    if (row.size() <= maxRelColumn) {
      throw std::runtime_error("InterpolateFromFile: Inconsistent number of columns in rows.");
    }

    double curX = row[xCol];
    double curY = row[yCol];
    double curVariance = row[varianceCol];
    double curLower = row[yLowerCol];
    double curUpper = row[yUpperCol];

    if (QuantizeDouble(curX) == QuantizeDouble(targetX)) {
      return {curY, curVariance, curLower, curUpper};
    }

    if (hasPrevious && ((prevX < targetX && curX > targetX) || (prevX > targetX && curX < targetX))) {
      double t = (targetX - prevX) / (curX - prevX);
      auto InterpolateBetweenBracketValues = [t](double a, double b) { return a + t * (b - a); };

      return {
          InterpolateBetweenBracketValues(prevY, curY),
          InterpolateBetweenBracketValues(prevVariance, curVariance),
          InterpolateBetweenBracketValues(prevLower, curLower),
          InterpolateBetweenBracketValues(prevUpper, curUpper)};
    }

    prevX = curX;
    prevY = curY;
    prevVariance = curVariance;
    prevLower = curLower;
    prevUpper = curUpper;
    hasPrevious = true;
  }

  throw std::runtime_error("InterpolateFromFile: targetX not bracketed in file: " + filename.string());
}

std::unordered_map<std::string, std::vector<std::vector<double>>> RestrictComponentResultsToCommonXGrid(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    const std::string& context) {
  if (componentResults.empty()) {
    throw std::invalid_argument(context + ": empty component data.");
  }

  std::unordered_map<std::string, std::map<double, std::size_t>> indexByComponentX;
  std::set<double> commonXValues;
  bool hasReferenceGrid = false;

  for (const auto& [componentName, componentData] : componentResults) {
    if (componentData.size() < 2) {
      throw std::invalid_argument(context + ": component '" + componentName + "' must have at least x and y columns.");
    }
    const std::size_t rowCount = componentData[0].size();
    if (rowCount == 0) {
      throw std::invalid_argument(context + ": component '" + componentName + "' has no x-values.");
    }
    for (const auto& column : componentData) {
      if (column.size() != rowCount) {
        throw std::invalid_argument(context + ": component '" + componentName + "' has inconsistent column sizes.");
      }
    }

    // WriteData uses max_digits10, so values originating from one configured grid survive text
    // round-tripping exactly. Compare those values directly: quantization could otherwise merge
    // two distinct physical points and silently collate one point under the other's statistics.
    std::map<double, std::size_t> componentXIndex;
    for (std::size_t rowIndex = 0; rowIndex < rowCount; ++rowIndex) {
      const double xValue = componentData[0][rowIndex];
      if (componentXIndex.contains(xValue)) {
        throw std::invalid_argument(context + ": component '" + componentName + "' has duplicate x-values.");
      }
      componentXIndex[xValue] = rowIndex;
    }

    std::set<double> componentXValues;
    for (const auto& [xValue, rowIndex] : componentXIndex) {
      (void)rowIndex;
      componentXValues.insert(xValue);
    }

    if (!hasReferenceGrid) {
      commonXValues = std::move(componentXValues);
      hasReferenceGrid = true;
    } else {
      std::set<double> intersection;
      std::set_intersection(
          commonXValues.begin(),
          commonXValues.end(),
          componentXValues.begin(),
          componentXValues.end(),
          std::inserter(intersection, intersection.begin()));
      commonXValues = std::move(intersection);
    }

    indexByComponentX[componentName] = std::move(componentXIndex);
  }

  if (commonXValues.empty()) {
    throw std::invalid_argument(context + ": no common x-values across component data.");
  }

  std::unordered_map<std::string, std::vector<std::vector<double>>> restrictedResults;
  for (const auto& [componentName, componentData] : componentResults) {
    std::vector<std::vector<double>> restrictedData(componentData.size());
    for (const double xValue : commonXValues) {
      const auto rowIndex = indexByComponentX.at(componentName).at(xValue);
      for (std::size_t columnIndex = 0; columnIndex < componentData.size(); ++columnIndex) {
        restrictedData[columnIndex].push_back(componentData[columnIndex][rowIndex]);
      }
    }
    restrictedResults[componentName] = std::move(restrictedData);
  }

  return restrictedResults;
}

void ValidateUncertaintyColumn(
    const int column,
    const std::size_t numDataVectors,
    const std::string& label,
    const std::string& context) {
  if (column < -1) {
    throw std::invalid_argument(context + ": invalid " + label + " column index");
  }
  if (column >= 0 && (column < 2 || static_cast<std::size_t>(column) >= numDataVectors)) {
    throw std::invalid_argument(context + ": " + label + " column index is out of range");
  }
}

std::vector<std::vector<double>> UniformAverageKeyedDataVectors(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& perKeyData,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel) {
  if (perKeyData.empty()) {
    throw std::invalid_argument("UniformAverageKeyedDataVectors: empty input map");
  }
  if (perKeyData.size() == 1) {
    return perKeyData.begin()->second;
  }
  const auto alignedPerKeyData = RestrictComponentResultsToCommonXGrid(perKeyData, "UniformAverageKeyedDataVectors");
  const double w = 1.0 / alignedPerKeyData.size();
  const std::size_t numDataVectors = alignedPerKeyData.begin()->second.size();
  if (numDataVectors == 0) {
    throw std::invalid_argument("UniformAverageKeyedDataVectors: empty component matrix");
  }
  const std::size_t numDataPoints = alignedPerKeyData.begin()->second[0].size();
  const auto [varianceCol, lowerCICol, upperCICol] = uncertaintyColumns;
  const bool hasVariance = (varianceCol >= 0);
  const bool hasLowerCI = (lowerCICol >= 0);
  const bool hasUpperCI = (upperCICol >= 0);
  if (hasLowerCI != hasUpperCI) {
    throw std::invalid_argument(
        "UniformAverageKeyedDataVectors: lower and upper CI columns must both be present or absent");
  }
  ValidateUncertaintyColumn(varianceCol, numDataVectors, "variance", "UniformAverageKeyedDataVectors");
  ValidateUncertaintyColumn(lowerCICol, numDataVectors, "lower CI", "UniformAverageKeyedDataVectors");
  ValidateUncertaintyColumn(upperCICol, numDataVectors, "upper CI", "UniformAverageKeyedDataVectors");
  const double zScore = (hasLowerCI ? NormalDistributionQuantile(confidenceLevel) : 0.0);

  std::vector<std::vector<double>> out(numDataVectors, std::vector<double>(numDataPoints, 0.0));
  for (const auto& [key, rows] : alignedPerKeyData) {
    (void)(key);
    if (rows.size() != numDataVectors) {
      throw std::invalid_argument("UniformAverageKeyedDataVectors: inconsistent matrix shapes");
    }
    for (const auto& row : rows) {
      if (row.size() != numDataPoints) {
        throw std::invalid_argument("UniformAverageKeyedDataVectors: inconsistent matrix shapes");
      }
    }
    for (std::size_t i = 0; i < numDataVectors; i++) {
      for (std::size_t k = 0; k < numDataPoints; k++) {
        out[i][k] += rows[i][k] * w;
      }
    }
  }
  if (hasVariance || hasLowerCI) {
    for (std::size_t k = 0; k < numDataPoints; k++) {
      double withinVariance = 0.0;
      double withinLowerVariance = 0.0;
      double withinUpperVariance = 0.0;
      double averageEstimatorVariance = 0.0;
      double componentMeanSquaredDeviation = 0.0;
      for (const auto& [key, rows] : alignedPerKeyData) {
        (void)(key);
        const double componentMean = rows[1][k];
        double lowerEquivalentVariance = 0.0;
        double upperEquivalentVariance = 0.0;
        if (hasLowerCI) {
          lowerEquivalentVariance = std::pow((componentMean - rows[lowerCICol][k]) / zScore, 2);
          upperEquivalentVariance = std::pow((rows[upperCICol][k] - componentMean) / zScore, 2);
        }

        const double componentVariance =
            (hasVariance ? std::max(0.0, rows[varianceCol][k])
                         : 0.5 * (lowerEquivalentVariance + upperEquivalentVariance));
        if (!hasLowerCI) {
          lowerEquivalentVariance = componentVariance;
          upperEquivalentVariance = componentVariance;
        }

        withinVariance += w * w * componentVariance;
        withinLowerVariance += w * w * lowerEquivalentVariance;
        withinUpperVariance += w * w * upperEquivalentVariance;
        averageEstimatorVariance += w * componentVariance;
        const double meanDifference = componentMean - out[1][k];
        componentMeanSquaredDeviation += meanDifference * meanDifference;
      }

      const double observedComponentMeanVariance =
          componentMeanSquaredDeviation / static_cast<double>(alignedPerKeyData.size() - 1);
      const double betweenComponentVariance = std::max(0.0, observedComponentMeanVariance - averageEstimatorVariance);
      const double betweenMeanVariance = betweenComponentVariance / static_cast<double>(alignedPerKeyData.size());
      const double aggregateVariance = withinVariance + betweenMeanVariance;
      if (hasVariance) {
        out[varianceCol][k] = aggregateVariance;
      }
      if (hasLowerCI) {
        const double aggregateLowerHalfCI =
            zScore * std::sqrt(std::max(0.0, withinLowerVariance + betweenMeanVariance));
        const double aggregateUpperHalfCI =
            zScore * std::sqrt(std::max(0.0, withinUpperVariance + betweenMeanVariance));
        out[lowerCICol][k] = std::clamp(out[1][k] - aggregateLowerHalfCI, 0.0, 1.0);
        out[upperCICol][k] = std::clamp(out[1][k] + aggregateUpperHalfCI, 0.0, 1.0);
      }
    }
  }
  return out;
}
