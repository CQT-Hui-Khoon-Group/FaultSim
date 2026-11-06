////////////////////////////////////////////////////////////
/// @file FaultCountData.cpp
/// @brief Checked binary persistence and range reads for collated fault-count curves.
///
/// Stores the exact observations, fitted curves and fault probabilities produced
/// by collation. Indexed table reads and shared-fit references let visualization
/// load the required interval without repeating statistical processing.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FaultCountData.hpp"

#include <Simulation/Circuit/Circuit.hpp>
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
constexpr std::uint64_t signature = 0x4641554c54444154ULL;

////////////////////////////////////////////////////////////
/// @brief Fixed header size before the shared-fit reference and table data.
////////////////////////////////////////////////////////////
constexpr std::uint64_t headerBytes = sizeof(std::uint64_t) * 13 + sizeof(double);

void WriteFaultCountData(const std::filesystem::path& path, const FaultCountData& data) {
  const std::array tables{&data.exact, &data.probability, &data.fit, &data.acceptance, &data.acceptanceObservations};
  std::array<FaultCountDataDimensions, 5> dimensions{};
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
  if (data.exact.size() != 6 || data.probability.size() != 2 || data.fit.size() != 5 || data.acceptance.size() != 3 ||
      data.acceptanceObservations.size() != 3) {
    throw std::runtime_error("Incomplete fault-count collation: " + path.string());
  }
  std::filesystem::create_directories(path.parent_path());
  const auto partial = std::filesystem::path(path.string() + ".part");
  try {
    std::ofstream out(partial, std::ios::binary);
    WriteBinaryPod(out, signature);
    WriteBinaryPod(out, data.confidenceLevel);
    WriteBinaryPod(out, std::uint64_t(data.conditional));
    WriteBinaryPod(out, std::uint64_t(data.averagedAcceptance));
    for (const auto& dims : dimensions) {
      for (auto value : dims) {
        WriteBinaryPod(out, value);
      }
    }
    WriteBinaryString(out, data.fitSource);
    for (const auto* table : tables) {
      for (const auto& column : *table) {
        out.write(reinterpret_cast<const char*>(column.data()), column.size() * sizeof(double));
      }
    }
    out.close();
    if (!out) {
      throw std::runtime_error("Cannot write fault-count collation: " + path.string());
    }
    std::filesystem::rename(partial, path);
  } catch (...) {
    std::error_code error;
    std::filesystem::remove(partial, error);
    throw;
  }
}

bool FaultCountDataMatches(const std::filesystem::path& path, double confidenceLevel) {
  try {
    std::ifstream in(path, std::ios::binary);
    return (ReadBinaryPod<std::uint64_t>(in, path) == signature && ReadBinaryPod<double>(in, path) == confidenceLevel);
  } catch (const std::runtime_error&) {
    return false;
  }
}

FaultCountData ReadProduct(
    const std::filesystem::path& path,
    double confidenceLevel,
    std::optional<std::pair<double, double>> range,
    bool readFit,
    bool follow,
    bool readMetadata,
    FaultCountFitCache* cache) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Missing fault-count collation; run collation: " + path.string());
  }
  const auto bytes = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  if (ReadBinaryPod<std::uint64_t>(in, path) != signature) {
    throw std::runtime_error("Invalid fault-count collation: " + path.string());
  }
  FaultCountData data;
  data.confidenceLevel = ReadBinaryPod<double>(in, path);
  if (data.confidenceLevel != confidenceLevel) {
    throw std::runtime_error("Fault-count confidence changed; run collation: " + path.string());
  }
  data.conditional = (ReadBinaryPod<std::uint64_t>(in, path) != 0);
  data.averagedAcceptance = (ReadBinaryPod<std::uint64_t>(in, path) != 0);
  std::array<FaultCountDataDimensions, 5> dimensions{};
  std::uint64_t required = headerBytes;
  for (auto& dims : dimensions) {
    for (auto& value : dims) {
      value = ReadBinaryPod<std::uint64_t>(in, path);
    }
    if (dims[0] > 6 || dims[1] > bytes / sizeof(double) / std::max<std::uint64_t>(1, dims[0])) {
      throw std::runtime_error("Invalid fault-count table size: " + path.string());
    }
    required += dims[0] * dims[1] * sizeof(double);
  }
  const auto referenceBytes = ReadBinaryPod<std::uint64_t>(in, path);
  if (referenceBytes > bytes || headerBytes + sizeof(std::uint64_t) + referenceBytes > bytes) {
    throw std::runtime_error("Invalid shared-fit reference: " + path.string());
  }
  data.fitSource.resize(referenceBytes);
  if (!in.read(data.fitSource.data(), referenceBytes)) {
    throw std::runtime_error("Truncated shared-fit reference.");
  }
  required += sizeof(std::uint64_t) + referenceBytes;
  if ((!data.fitSource.empty() &&
       (!follow || dimensions[2][1] != 0 || std::filesystem::path(data.fitSource).is_absolute())) ||
      required != bytes || dimensions[0][0] != 6 || dimensions[1][0] != 2 || dimensions[2][0] != 5 ||
      dimensions[3][0] != 3 || dimensions[4][0] != 3) {
    throw std::runtime_error("Incomplete fault-count tables: " + path.string());
  }
  const std::array tables{&data.exact, &data.probability, &data.fit, &data.acceptance, &data.acceptanceObservations};
  std::uint64_t offset = headerBytes + sizeof(std::uint64_t) + referenceBytes;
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
      // One sequential coordinate read replaces dozens of external-drive seeks.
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
  if (readFit && !data.fitSource.empty()) {
    const auto source = (path.parent_path() / data.fitSource).lexically_normal();
    if (!cache) {
      data.fit = ReadProduct(source, confidenceLevel, range, true, false, false).fit;
    } else {
      std::promise<std::vector<std::vector<double>>> producer;
      std::shared_future<std::vector<std::vector<double>>> future;
      bool owned;
      {
        std::lock_guard lock(cache->first);
        const auto [entry, inserted] =
            cache->second.try_emplace(std::make_pair(source, confidenceLevel), producer.get_future().share());
        future = entry->second;
        owned = inserted;
      }
      if (owned) {
        try {
          producer.set_value(ReadProduct(source, confidenceLevel, std::nullopt, true, false, false).fit);
        } catch (...) {
          producer.set_exception(std::current_exception());
        }
      }
      data.fit = (range ? SliceFaultCountFit(future.get(), *range) : future.get());
    }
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
  std::vector<std::vector<double>> result(3);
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
    bool readFit,
    FaultCountFitCache* cache) {
  return ReadProduct(path, confidenceLevel, range, readFit, true, true, cache);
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
  return ReadProduct(path, confidenceLevel, range, true, true, false).fit;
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

bool ComponentFaultCountGridsAlign(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& seriesByComponent,
    const std::vector<std::string>& componentsWithData) {
  bool hasReferenceGrid = false;
  std::vector<std::size_t> referenceGrid;
  for (const auto& componentCircuit : componentsWithData) {
    const auto componentIt = seriesByComponent.find(componentCircuit);
    if (componentIt == seriesByComponent.end()) {
      continue;
    }
    const auto componentGrid = FaultCountGrid(componentIt->second);
    if (componentGrid.empty()) {
      return false;
    }
    if (!hasReferenceGrid) {
      referenceGrid = componentGrid;
      hasReferenceGrid = true;
    } else if (componentGrid != referenceGrid) {
      return false;
    }
  }
  return hasReferenceGrid;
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
        return (std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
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
        if (std::abs(values[c] - j->second[c]) > 1e-12 + 1e-9 * std::max(std::abs(values[c]), std::abs(j->second[c]))) {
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
          circuitConfig, exactByEstimator.at(estimator), std::tuple<int, int, int>{2, 3, 4}, confidenceLevel);
    }
    if (fitByEstimator.contains(estimator) && !fitByEstimator.at(estimator).empty()) {
      fitByEstimator[estimator][circuitConfig] = Circuit::AggregateData(
          circuitConfig, fitByEstimator.at(estimator), std::tuple<int, int, int>{2, 3, 4}, confidenceLevel);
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
