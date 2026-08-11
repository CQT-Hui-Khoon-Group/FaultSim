////////////////////////////////////////////////////////////
/// @file NonunitaryWithUnitaryKraus.cpp
/// @brief Implements a random-unitary CPTP channel with configurable branch probabilities.
///
/// This file implements identifier normalization, indexed random-axis
/// persistence, ensemble-scoped invalidation, and one- and two-qubit Kraus
/// construction for @c NonunitaryWithUnitaryKraus.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "NonunitaryWithUnitaryKraus.hpp"

#include <charconv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>

NonunitaryWithUnitaryKraus::NonunitaryWithUnitaryKraus(
    const std::string& channelArgs,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : ChannelBase(
          ConstructParameterizedIdentifier(
              "NonunitaryWithUnitaryKraus",
              NormalizeArgumentFormat(channelArgs)),
          noiseRange) {
  const std::string normalizedArgs = NormalizeArgumentFormat(channelArgs);
  ParseArgs(normalizedArgs);
  SetRandomAxes();
}

std::string NonunitaryWithUnitaryKraus::NormalizeArgumentFormat(
    const std::string& channelArgs) {
  const std::string normalizedArgs = RemoveWhitespace(channelArgs);
  const auto tokens = SplitStringEveryDelimiter(normalizedArgs, '|');
  if (tokens.size() != 2 && tokens.size() != 3) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::NormalizeArgumentFormat: expected 'count|index' or 'count|index|q'.");
  }

  const std::size_t count = ParseSize(
      tokens[0],
      "NonunitaryWithUnitaryKraus Kraus operator count");
  const std::size_t index = ParseSize(
      tokens[1],
      "NonunitaryWithUnitaryKraus identifier");
  if (count < 2) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::NormalizeArgumentFormat: Kraus operator count must be at least two.");
  }

  const std::string baseArgs =
      std::to_string(count) + "|" + std::to_string(index);
  if (tokens.size() == 2) {
    return baseArgs;
  }

  const double q = ParseFloatingPoint(
      tokens[2],
      "NonunitaryWithUnitaryKraus first Kraus probability");
  if (q < 0.0 || q > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::NormalizeArgumentFormat: q must lie in [0, 1].");
  }

  const double uniformProbability =
      1.0 / static_cast<double>(count);
  const double uniformTolerance =
      32.0 * std::numeric_limits<double>::epsilon();
  if (std::abs(q - uniformProbability) <= uniformTolerance) {
    return baseArgs;
  }
  return baseArgs + "|" + FormatProbability(q);
}

void NonunitaryWithUnitaryKraus::ParseArgs(
    const std::string& channelArgs) {
  const auto tokens = SplitStringEveryDelimiter(channelArgs, '|');
  numKrausOperators = ParseSize(
      tokens.at(0),
      "NonunitaryWithUnitaryKraus Kraus operator count");
  identifier = ParseSize(
      tokens.at(1),
      "NonunitaryWithUnitaryKraus identifier");
  firstKrausProbability = tokens.size() == 3
      ? ParseFloatingPoint(
            tokens.at(2),
            "NonunitaryWithUnitaryKraus first Kraus probability")
      : 1.0 / static_cast<double>(numKrausOperators);

  probabilities.assign(numKrausOperators, 0.0);
  probabilities.front() = firstKrausProbability;
  const double remainingProbability =
      (1.0 - firstKrausProbability) /
      static_cast<double>(numKrausOperators - 1);
  for (std::size_t index = 1;
       index < numKrausOperators;
       ++index) {
    probabilities[index] = remainingProbability;
  }
}

void NonunitaryWithUnitaryKraus::SetRandomAxes() {
  const std::string baseArgs =
      std::to_string(numKrausOperators) + "|" +
      std::to_string(identifier);
  const std::string seedIdentifier =
      ConstructParameterizedIdentifier(
          "NonunitaryWithUnitaryKraus",
          baseArgs);
  const std::filesystem::path seedDirectory =
      GetChannelDir() /
      ConstructParameterizedIdentifier(
          "NonunitaryWithUnitaryKraus",
          baseArgs,
          "()",
          true);
  const std::filesystem::path seedFile =
      seedDirectory / "RandomAxes.bin";

  if (ShouldInvalidateDataCache(
          "Channel",
          GetChannelIdentifier(false)) ||
      ShouldInvalidateDataCache(
          "Channel",
          seedIdentifier)) {
    InvalidateEnsembleCaches();
  }

  if (std::filesystem::exists(seedFile)) {
    LoadRandomAxesFromFile(seedFile);
    return;
  }

  std::filesystem::create_directories(seedDirectory);
  GenerateRandomAxes();
  SaveRandomAxesToFile(seedFile);
}

void NonunitaryWithUnitaryKraus::GenerateRandomAxes() {
  std::random_device randomDevice;
  std::mt19937 generator(randomDevice());
  std::normal_distribution<double> normalDistribution(0.0, 1.0);

  randomAxes.clear();
  randomAxes.reserve(numKrausOperators);
  while (randomAxes.size() < numKrausOperators) {
    Eigen::Vector3d axis(
        normalDistribution(generator),
        normalDistribution(generator),
        normalDistribution(generator));
    const double norm = axis.norm();
    if (!axis.allFinite() ||
        !std::isfinite(norm) ||
        norm <= 1e-12) {
      continue;
    }
    randomAxes.push_back(axis / norm);
  }
}

void NonunitaryWithUnitaryKraus::SaveRandomAxesToFile(
    const std::filesystem::path& filePath) const {
  std::ofstream file(
      filePath,
      std::ios::binary | std::ios::trunc);
  if (!file) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::SaveRandomAxesToFile: unable to open " +
        filePath.string());
  }

  const std::uint64_t count =
      CheckedIntegerCast<std::uint64_t>(
          randomAxes.size(),
          "NonunitaryWithUnitaryKraus axis count");
  file.write(
      reinterpret_cast<const char*>(&count),
      sizeof(count));
  for (const Eigen::Vector3d& axis : randomAxes) {
    for (Eigen::Index component = 0;
         component < axis.size();
         ++component) {
      const double value = axis(component);
      file.write(
          reinterpret_cast<const char*>(&value),
          sizeof(value));
    }
  }
  if (!file) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::SaveRandomAxesToFile: failed while writing " +
        filePath.string());
  }
}

void NonunitaryWithUnitaryKraus::LoadRandomAxesFromFile(
    const std::filesystem::path& filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::LoadRandomAxesFromFile: unable to open " +
        filePath.string());
  }

  std::uint64_t storedCount = 0;
  file.read(
      reinterpret_cast<char*>(&storedCount),
      sizeof(storedCount));
  if (!file ||
      storedCount != numKrausOperators) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::LoadRandomAxesFromFile: invalid axis count.");
  }

  randomAxes.clear();
  randomAxes.reserve(numKrausOperators);
  for (std::size_t axisIndex = 0;
       axisIndex < numKrausOperators;
       ++axisIndex) {
    Eigen::Vector3d axis;
    for (Eigen::Index component = 0;
         component < axis.size();
         ++component) {
      double value = 0.0;
      file.read(
          reinterpret_cast<char*>(&value),
          sizeof(value));
      axis(component) = value;
    }
    const double norm = axis.norm();
    if (!file ||
        !axis.allFinite() ||
        !std::isfinite(norm) ||
        std::abs(norm - 1.0) > 1e-10) {
      throw std::runtime_error(
          "NonunitaryWithUnitaryKraus::LoadRandomAxesFromFile: invalid axis data.");
    }
    randomAxes.push_back(axis);
  }

  char trailingByte = 0;
  if (file.read(&trailingByte, 1) ||
      !file.eof()) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::LoadRandomAxesFromFile: unexpected trailing data.");
  }
}

void NonunitaryWithUnitaryKraus::InvalidateEnsembleCaches() const {
  const std::string baseArgs =
      std::to_string(numKrausOperators) + "|" +
      std::to_string(identifier);
  const std::string seedDirectoryName =
      ConstructParameterizedIdentifier(
          "NonunitaryWithUnitaryKraus",
          baseArgs,
          "()",
          true);
  const std::filesystem::path channelDirectory =
      GetChannelDir();
  if (!std::filesystem::exists(channelDirectory)) {
    return;
  }

  std::vector<std::filesystem::path> matchingCachePaths;
  for (const auto& entry :
       std::filesystem::directory_iterator(channelDirectory)) {
    const std::string entryName =
        entry.path().filename().string();
    if (entryName.starts_with(seedDirectoryName)) {
      matchingCachePaths.push_back(entry.path());
    }
  }
  for (const std::filesystem::path& matchingCachePath :
       matchingCachePaths) {
    ClearCachePath(matchingCachePath);
  }
}

std::string NonunitaryWithUnitaryKraus::FormatProbability(
    double value) {
  char buffer[128];
  const auto result = std::to_chars(
      std::begin(buffer),
      std::end(buffer),
      value,
      std::chars_format::general);
  if (result.ec != std::errc{}) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::FormatProbability: failed to format probability.");
  }
  return std::string(buffer, result.ptr);
}

std::vector<Eigen::MatrixXcd>
NonunitaryWithUnitaryKraus::GenerateKrausOperators(
    double channelStrength,
    std::size_t numQubits) const {
  if (!std::isfinite(channelStrength) ||
      channelStrength < 0.0 ||
      channelStrength > 1.0) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::GenerateKrausOperators: rotation angle must lie in [0, 1].");
  }
  if (numQubits != 1 && numQubits != 2) {
    throw std::invalid_argument(
        "NonunitaryWithUnitaryKraus::GenerateKrausOperators: only one- and two-qubit channels are supported.");
  }
  if (randomAxes.size() != numKrausOperators ||
      probabilities.size() != numKrausOperators) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::GenerateKrausOperators: channel seed is not initialized.");
  }

  const Eigen::Index dimension =
      Eigen::Index{1} << numQubits;
  const Eigen::MatrixXcd identity =
      Eigen::MatrixXcd::Identity(dimension, dimension);
  const std::complex<double> negativeImaginary(0.0, -1.0);
  const double cosine =
      std::cos(channelStrength / 2.0);
  const double sine =
      std::sin(channelStrength / 2.0);

  std::vector<Eigen::MatrixXcd> krausOperators;
  krausOperators.reserve(numKrausOperators);
  for (std::size_t index = 0;
       index < numKrausOperators;
       ++index) {
    const double probability = probabilities[index];
    if (probability == 0.0) {
      continue;
    }

    const Eigen::Vector3d& axis = randomAxes[index];
    const Eigen::MatrixXcd sigma =
        axis(0) * X +
        axis(1) * Y +
        axis(2) * Z;
    const Eigen::MatrixXcd generator = numQubits == 1
        ? sigma
        : Eigen::kroneckerProduct(sigma, sigma).eval();
    const Eigen::MatrixXcd unitary =
        cosine * identity +
        negativeImaginary * sine * generator;
    krausOperators.push_back(
        std::sqrt(probability) * unitary);
  }

  if (krausOperators.empty()) {
    throw std::runtime_error(
        "NonunitaryWithUnitaryKraus::GenerateKrausOperators: no positive-probability branches.");
  }
  return krausOperators;
}

std::unique_ptr<ChannelBase>
NonunitaryWithUnitaryKraus::Clone() const {
  return std::make_unique<NonunitaryWithUnitaryKraus>(*this);
}
