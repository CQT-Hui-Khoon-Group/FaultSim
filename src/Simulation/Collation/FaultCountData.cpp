////////////////////////////////////////////////////////////
/// @file FaultCountData.cpp
/// @brief Checked binary persistence and range reads for collated fault-count curves.
///
/// Stores the exact observations, fitted curves and fault probabilities produced
/// by collation. Indexed table reads let visualization load the required interval
/// without repeating statistical processing.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FaultCountData.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Utility/DataIO.hpp>
#include <Simulation/Utility/Serialization.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

////////////////////////////////////////////////////////////
/// @brief Number of doubles and columns for a contiguous column-major table.
////////////////////////////////////////////////////////////
using FaultCountDataDimensions = std::array<std::uint64_t, 2>;

////////////////////////////////////////////////////////////
/// @brief Binary marker identifying a collated fault-count product.
////////////////////////////////////////////////////////////
static constexpr std::uint64_t FAULT_COUNT_DATA_SIGNATURE = 0x4641554c54444132ULL;

////////////////////////////////////////////////////////////
/// @brief Number of tables in a product: exact, probability, fit, acceptance and acceptance observations.
////////////////////////////////////////////////////////////
static constexpr std::size_t FAULT_COUNT_TABLE_COUNT = 5;

////////////////////////////////////////////////////////////
/// @brief Fixed header size before the table data.
////////////////////////////////////////////////////////////
static constexpr std::uint64_t FAULT_COUNT_DATA_HEADER_BYTES = sizeof(std::uint64_t) * 13 + sizeof(double);

////////////////////////////////////////////////////////////
/// @brief Absolute part of the tolerance within which two components' probability-table entries count as equal.
////////////////////////////////////////////////////////////
static constexpr double PROBABILITY_TABLE_ABSOLUTE_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative part of the tolerance within which two components' probability-table entries count as equal.
////////////////////////////////////////////////////////////
static constexpr double PROBABILITY_TABLE_RELATIVE_TOLERANCE = 1e-9;

void WriteFaultCountData(const std::filesystem::path& path, const FaultCountData& data) {
  const std::array tables{&data.exact, &data.probability, &data.fit, &data.acceptance, &data.acceptanceObservations};
  std::array<FaultCountDataDimensions, FAULT_COUNT_TABLE_COUNT> dimensions{};
  for (std::size_t t = 0; t < tables.size(); ++t) {
    const auto& table = *tables[t];
    dimensions[t] = {table.size(), table.empty() ? 0 : table.front().size()};
    for (const auto& column : table) {
      if (column.size() != dimensions[t][1]) {
        throw std::runtime_error("Unequal fault-count columns: " + path.string());
      }
    }
    if (!table.empty()) {
      for (std::size_t i = 0; i < table.front().size(); ++i) {
        // Probability tables retain the sampler's probability-ranked order. Only
        // observed/fitted curves use ordered coordinates; range reads apply to fits.
        if (!(table[0][i] >= 0) || (t != 1 && t != 3 && i && !(table[0][i] > table[0][i - 1]))) {
          throw std::runtime_error("Unordered fault-count coordinates: " + path.string());
        }
      }
    }
  }
  if (data.exact.size() != FAULT_COUNT_EXACT_COLUMNS || data.probability.size() != FAULT_COUNT_PROBABILITY_COLUMNS ||
      data.fit.size() != FAULT_COUNT_FIT_COLUMNS || data.acceptance.size() != FAULT_COUNT_ACCEPTANCE_COLUMNS ||
      data.acceptanceObservations.size() != FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS) {
    throw std::runtime_error("Incomplete fault-count collation: " + path.string());
  }
  WriteFileAtomically(path, [&](std::ostream& out) {
    WriteBinaryPod(out, FAULT_COUNT_DATA_SIGNATURE);
    WriteBinaryPod(out, data.confidenceLevel);
    WriteBinaryPod(out, std::uint64_t(data.conditional));
    WriteBinaryPod(out, std::uint64_t(data.averagedAcceptance));
    for (const auto& dims : dimensions) {
      for (auto value : dims) {
        WriteBinaryPod(out, value);
      }
    }
    for (const auto* table : tables) {
      for (const auto& column : *table) {
        out.write(reinterpret_cast<const char*>(column.data()), column.size() * sizeof(double));
      }
    }
  });
}

bool FaultCountDataMatches(const std::filesystem::path& path, double confidenceLevel) {
  try {
    ReadProduct(path, confidenceLevel, std::nullopt, false, false);
    return true;
  } catch (const std::runtime_error&) {
    return false;
  }
}

FaultCountData ReadProduct(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::optional<std::pair<double, double>> range,
    bool readFit,
    bool readMetadata) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Missing fault-count collation; run collation: " + path.string());
  }
  const auto bytes = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  if (ReadBinaryPod<std::uint64_t>(in, path) != FAULT_COUNT_DATA_SIGNATURE) {
    throw std::runtime_error("Invalid fault-count collation: " + path.string());
  }
  FaultCountData data;
  data.confidenceLevel = ReadBinaryPod<double>(in, path);
  if (data.confidenceLevel != confidenceLevel) {
    throw std::runtime_error("Fault-count confidence changed; run collation: " + path.string());
  }
  data.conditional = (ReadBinaryPod<std::uint64_t>(in, path) != 0);
  data.averagedAcceptance = (ReadBinaryPod<std::uint64_t>(in, path) != 0);
  std::array<FaultCountDataDimensions, FAULT_COUNT_TABLE_COUNT> dimensions{};
  std::uint64_t required = FAULT_COUNT_DATA_HEADER_BYTES;
  for (auto& dims : dimensions) {
    for (auto& value : dims) {
      value = ReadBinaryPod<std::uint64_t>(in, path);
    }
    if (dims[0] > FAULT_COUNT_EXACT_COLUMNS || dims[1] > bytes / sizeof(double) / std::max<std::uint64_t>(1, dims[0])) {
      throw std::runtime_error("Invalid fault-count table size: " + path.string());
    }
    required += dims[0] * dims[1] * sizeof(double);
  }
  if (required != bytes || dimensions[0][0] != FAULT_COUNT_EXACT_COLUMNS ||
      dimensions[1][0] != FAULT_COUNT_PROBABILITY_COLUMNS || dimensions[2][0] != FAULT_COUNT_FIT_COLUMNS ||
      dimensions[3][0] != FAULT_COUNT_ACCEPTANCE_COLUMNS ||
      dimensions[4][0] != FAULT_COUNT_ACCEPTANCE_OBSERVATION_COLUMNS) {
    throw std::runtime_error("Incomplete fault-count tables: " + path.string());
  }
  const std::array tables{&data.exact, &data.probability, &data.fit, &data.acceptance, &data.acceptanceObservations};
  std::uint64_t offset = FAULT_COUNT_DATA_HEADER_BYTES;
  for (std::size_t t = 0; t < tables.size(); ++t) {
    const auto [columns, rows] = dimensions[t];
    if ((t == 2 && !readFit) || (t != 2 && !readMetadata)) {
      offset += columns * rows * sizeof(double);
      continue;
    }
    auto& table = *tables[t];
    table.resize(columns);
    std::uint64_t first = 0;
    std::uint64_t last = rows;
    if (t == 2 && range && rows) {
      if (range->first > range->second) {
        throw std::invalid_argument("Reversed fault-count range.");
      }
      // One sequential coordinate read avoids a seek per binary-search probe on slow drives.
      std::vector<double> coordinates(rows);
      in.seekg(offset);
      in.read(reinterpret_cast<char*>(coordinates.data()), rows * sizeof(double));
      if (!in) {
        throw std::runtime_error("Cannot read fault-count coordinates: " + path.string());
      }
      first = std::lower_bound(coordinates.begin(), coordinates.end(), range->first) - coordinates.begin();
      last = std::upper_bound(coordinates.begin(), coordinates.end(), range->second) - coordinates.begin();
      if (first) {
        --first;
      }
      if (last < rows) {
        ++last;
      }
      table[0].assign(coordinates.begin() + first, coordinates.begin() + last);
    }
    for (std::size_t c = 0; c < columns; ++c) {
      if (t == 2 && range && rows && c == 0) {
        continue;
      }
      table[c].resize(last - first);
      in.seekg(offset + (c * rows + first) * sizeof(double));
      in.read(reinterpret_cast<char*>(table[c].data()), (last - first) * sizeof(double));
      if (!in) {
        throw std::runtime_error("Cannot read fault-count table: " + path.string());
      }
    }
    offset += columns * rows * sizeof(double);
  }
  return data;
}

std::vector<std::vector<double>> AverageAcceptanceDiagnostics(
    const std::vector<std::vector<std::vector<double>>>& tables) {
  std::map<double, std::array<double, 3>> sums;
  for (const auto& table : tables) {
    for (std::size_t i = 0; i < table.at(0).size(); ++i) {
      auto& sum = sums[table[0][i]];
      sum[0] += table.at(1).at(i);
      sum[1] += table.at(2).at(i);
      sum[2] += 1;
    }
  }
  std::vector<std::vector<double>> result(FAULT_COUNT_ACCEPTANCE_COLUMNS);
  for (const auto& [k, sum] : sums) {
    result[0].push_back(k);
    result[1].push_back(sum[0] / tables.size());
    result[2].push_back(sum[1] / sum[2]);
  }
  return result;
}

FaultCountData ReadFaultCountData(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::optional<std::pair<double, double>> range,
    bool readFit) {
  return ReadProduct(path, confidenceLevel, range, readFit, true);
}

std::vector<std::vector<double>> SliceFaultCountFit(
    const std::vector<std::vector<double>>& fit,
    std::pair<double, double> range) {
  if (range.first > range.second) {
    throw std::invalid_argument("Reversed fault-count range.");
  }
  if (fit.empty() || fit.front().empty()) {
    return fit;
  }
  const auto& coordinates = fit.front();
  auto first = std::lower_bound(coordinates.begin(), coordinates.end(), range.first) - coordinates.begin();
  auto last = std::upper_bound(coordinates.begin(), coordinates.end(), range.second) - coordinates.begin();
  if (first) {
    --first;
  }
  if (last < static_cast<std::ptrdiff_t>(coordinates.size())) {
    ++last;
  }
  std::vector<std::vector<double>> result;
  for (const auto& column : fit) {
    if (column.size() != coordinates.size()) {
      throw std::runtime_error("Unequal fitted columns.");
    }
    result.emplace_back(column.begin() + first, column.begin() + last);
  }
  return result;
}

std::vector<std::vector<double>> ReadFaultCountFit(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::pair<double, double> range) {
  return ReadProduct(path, confidenceLevel, range, true, false).fit;
}

void ComplementFaultCountExpectationSpace(std::vector<std::vector<double>>& series) {
  if (series.size() >= 2) {
    for (double& mean : series[1]) {
      mean = std::clamp(1.0 - mean, 0.0, 1.0);
    }
  }

  if (series.size() >= 5) {
    const std::size_t pointCount = std::min(series[3].size(), series[4].size());
    for (std::size_t index = 0; index < pointCount; ++index) {
      const double lowerCI = series[3][index];
      const double upperCI = series[4][index];
      series[3][index] = std::clamp(1.0 - upperCI, 0.0, 1.0);
      series[4][index] = std::clamp(1.0 - lowerCI, 0.0, 1.0);
    }
  }
}

std::vector<std::size_t> FaultCountGrid(const std::vector<std::vector<double>>& collatedSeries) {
  std::vector<std::size_t> grid;
  if (collatedSeries.empty()) {
    return grid;
  }
  grid.reserve(collatedSeries[0].size());
  for (const double faultCountValue : collatedSeries[0]) {
    const auto roundedFaultCount = std::llround(faultCountValue);
    if (roundedFaultCount < 0) {
      return {};
    }
    grid.push_back(roundedFaultCount);
  }
  return grid;
}

bool CanAggregateFaultCountAcrossComponents(const std::vector<FaultCountData>& components) {
  if (components.size() < 2) {
    return false;
  }
  const auto& reference = components.front();
  if (reference.exact.empty() || reference.exact[0].empty() || reference.fit.empty() || reference.fit[0].empty() ||
      reference.averagedAcceptance) {
    return false;
  }
  const auto SameProbabilityTable = [](const auto& left, const auto& right) {
    if (left.size() != right.size() || left.empty() || left[0].empty() || left[0].size() != right[0].size()) {
      return false;
    }
    std::map<double, std::vector<double>> a;
    std::map<double, std::vector<double>> b;
    const auto Index = [](const auto& table, auto& indexed) {
      const auto IsFinite = [](double value) {
        return (std::bit_cast<std::uint64_t>(value) & DOUBLE_EXPONENT_FIELD) != DOUBLE_EXPONENT_FIELD;
      };
      for (const auto& column : table) {
        if (column.size() != table[0].size()) {
          return false;
        }
      }
      for (std::size_t i = 0; i < table[0].size(); ++i) {
        std::vector<double> values;
        for (std::size_t c = 1; c < table.size(); ++c) {
          if (!IsFinite(table[c][i])) {
            return false;
          }
          values.push_back(table[c][i]);
        }
        if (!IsFinite(table[0][i]) || !indexed.emplace(table[0][i], values).second) {
          return false;
        }
      }
      return true;
    };
    if (!Index(left, a) || !Index(right, b)) {
      return false;
    }
    auto j = b.begin();
    for (const auto& [k, values] : a) {
      if (j == b.end() || k != j->first) {
        return false;
      }
      for (std::size_t c = 0; c < values.size(); ++c) {
        if (std::abs(values[c] - j->second[c]) > PROBABILITY_TABLE_ABSOLUTE_TOLERANCE +
                PROBABILITY_TABLE_RELATIVE_TOLERANCE * std::max(std::abs(values[c]), std::abs(j->second[c]))) {
          return false;
        }
      }
      ++j;
    }
    return true;
  };
  for (const auto& data : components) {
    if (data.averagedAcceptance || data.conditional != reference.conditional || data.exact.empty() ||
        data.fit.empty() || FaultCountGrid(data.exact) != FaultCountGrid(reference.exact) ||
        FaultCountGrid(data.fit) != FaultCountGrid(reference.fit) ||
        !SameProbabilityTable(data.probability, reference.probability)) {
      return false;
    }
    if (reference.conditional && !SameProbabilityTable(data.acceptance, reference.acceptance)) {
      return false;
    }
  }
  return true;
}

void AggregateCompositeFaultCountMaps(
    const std::string& circuitConfig,
    const std::vector<std::string>& estimators,
    double confidenceLevel,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        exactByEstimator,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>&
        fitByEstimator) {
  const auto [circuitRoot, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
  const bool aggregateMemoryWrstInInfidelitySpace = (circuitRoot == "Memory" && circuitArgs == "WRST");

  if (aggregateMemoryWrstInInfidelitySpace) {
    for (const auto& estimator : estimators) {
      if (exactByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : exactByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
      if (fitByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : fitByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
    }
  }

  for (const auto& estimator : estimators) {
    if (exactByEstimator.contains(estimator) && !exactByEstimator.at(estimator).empty()) {
      exactByEstimator[estimator][circuitConfig] = Circuit::AggregateData(
          circuitConfig, exactByEstimator.at(estimator), SERIES_UNCERTAINTY_COLUMNS, confidenceLevel);
    }
    if (fitByEstimator.contains(estimator) && !fitByEstimator.at(estimator).empty()) {
      fitByEstimator[estimator][circuitConfig] = Circuit::AggregateData(
          circuitConfig, fitByEstimator.at(estimator), SERIES_UNCERTAINTY_COLUMNS, confidenceLevel);
    }
  }

  if (aggregateMemoryWrstInInfidelitySpace) {
    for (const auto& estimator : estimators) {
      if (exactByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : exactByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
      if (fitByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : fitByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
    }
  }
}
