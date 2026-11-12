////////////////////////////////////////////////////////////
/// @file Types.cpp
/// @brief Shared circuit, fault, Pauli, and trial data type implementations.
///
/// Defines the common coordinate, circuit, Pauli, fault-event and trial records
/// shared by simulation, persistence and replay. Associated conversions and
/// serialization helpers preserve their sign, ordering and measurement conventions.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Types.hpp"

#include <Simulation/Utility/Serialization.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

////////////////////////////////////////////////////////////
/// @brief Weight proxy of a fault edge whose combined fault probability is zero, larger than any finite edge's.
////////////////////////////////////////////////////////////
static constexpr double IMPOSSIBLE_EDGE_WEIGHT = 1e9;

NoisePlacement ParseNoisePlacement(const std::string& value) {
  const auto first =
      std::find_if_not(value.begin(), value.end(), [](unsigned char character) { return std::isspace(character); });
  const auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char character) {
                      return std::isspace(character);
                    }).base();
  std::string normalizedValue;
  if (first < last) {
    normalizedValue.assign(first, last);
    std::transform(
        normalizedValue.begin(), normalizedValue.end(), normalizedValue.begin(), [](unsigned char character) {
          return static_cast<char>(std::toupper(character));
        });
  }
  if (normalizedValue == "BEFORE") {
    return NoisePlacement::BEFORE;
  }
  if (normalizedValue == "AFTER") {
    return NoisePlacement::AFTER;
  }
  throw std::invalid_argument("Unsupported NoisePlacement value '" + value + "'. Supported values are Before, After.");
}

std::string NoisePlacementToString(const NoisePlacement noisePlacement) {
  switch (noisePlacement) {
    case NoisePlacement::BEFORE:
      return "Before";
    case NoisePlacement::AFTER:
      return "After";
  }
  throw std::invalid_argument("Unsupported NoisePlacement enum value.");
}

std::string DetectorFamilyToString(const DetectorFamily family) {
  switch (family) {
    case DetectorFamily::GENERIC:
      return "Generic";
    case DetectorFamily::X_CHECK:
      return "XCheck";
    case DetectorFamily::Z_CHECK:
      return "ZCheck";
  }
  throw std::invalid_argument("DetectorFamilyToString: invalid detector family.");
}

DetectorFamily ParseDetectorFamily(const std::string& value) {
  if (value == "Generic") {
    return DetectorFamily::GENERIC;
  }
  if (value == "XCheck") {
    return DetectorFamily::X_CHECK;
  }
  if (value == "ZCheck") {
    return DetectorFamily::Z_CHECK;
  }
  throw std::invalid_argument("ParseDetectorFamily: invalid detector family '" + value + "'.");
}

QubitCoordinates EncodeFlatQubitIndex(std::uint64_t flatIndex) {
  if (flatIndex == 0U) {
    return QubitCoordinates{0};
  }
  QubitCoordinates coords;
  std::uint64_t remaining = flatIndex;
  while (remaining > 0U) {
    coords.push_back(static_cast<std::uint16_t>(remaining & 0xFFFFu));
    remaining >>= 16U;
  }
  return coords;
}

std::uint64_t DecodeFlatQubitIndex(const QubitCoordinates& coords) {
  std::uint64_t flat = 0;
  for (std::size_t i = 0; i < coords.size(); ++i) {
    flat |= static_cast<std::uint64_t>(coords[i]) << (16U * i);
  }
  return flat;
}

std::size_t ProjectHash<PauliEigenstate>::operator()(const PauliEigenstate& m) const noexcept {
  std::size_t seed = m.size();
  for (const auto& [q, axisPlus] : m) {
    seed ^= ProjectHash<QubitCoordinates>{}(q) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
    seed ^= std::hash<char>{}(axisPlus.first) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
    seed ^= std::hash<bool>{}(axisPlus.second) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  }
  return seed;
}

Detector::Detector(std::initializer_list<std::pair<QubitCoordinates, std::vector<std::uint64_t>>> entries) {
  for (const auto& [qubit, cycles] : entries) {
    components.emplace(qubit, cycles);
  }
}

decltype(Detector::components)::iterator Detector::begin() {
  return components.begin();
}

decltype(Detector::components)::const_iterator Detector::begin() const {
  return components.begin();
}

decltype(Detector::components)::iterator Detector::end() {
  return components.end();
}

decltype(Detector::components)::const_iterator Detector::end() const {
  return components.end();
}

decltype(Detector::components)::iterator Detector::find(const QubitCoordinates& qubit) {
  return components.find(qubit);
}

decltype(Detector::components)::const_iterator Detector::find(const QubitCoordinates& qubit) const {
  return components.find(qubit);
}

bool Detector::empty() const {
  return components.empty();
}

std::size_t Detector::size() const {
  return components.size();
}

void Detector::clear() {
  components.clear();
}

std::vector<std::uint64_t>& Detector::operator[](const QubitCoordinates& qubit) {
  return components[qubit];
}

const std::vector<std::uint64_t>& Detector::at(const QubitCoordinates& qubit) const {
  return components.at(qubit);
}

std::size_t ProjectHash<PauliOperator>::operator()(const PauliOperator& p) const noexcept {
  std::size_t seed = std::hash<bool>{}(p.first);
  seed ^= std::hash<std::size_t>{}(p.second.size()) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  for (const auto& [q, ch] : p.second) {
    seed ^= ProjectHash<QubitCoordinates>{}(q) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
    seed ^= std::hash<char>{}(ch) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  }
  return seed;
}

bool CircuitLocation::operator==(const CircuitLocation& rhs) const {
  return cycleIndex == rhs.cycleIndex && operationType == rhs.operationType && qubits == rhs.qubits;
}

bool CircuitLocation::operator<(const CircuitLocation& rhs) const {
  return cycleIndex < rhs.cycleIndex;
}

bool CircuitLocation::operator>(const CircuitLocation& rhs) const {
  return cycleIndex > rhs.cycleIndex;
}

std::size_t std::hash<CircuitLocation>::operator()(const CircuitLocation& loc) const {
  std::size_t h = std::hash<std::uint64_t>()(loc.cycleIndex);
  h ^= std::hash<std::string>()(loc.operationType) + HASH_COMBINE_CONSTANT + (h << 6) + (h >> 2);
  for (const auto& qubit : loc.qubits) {
    for (const auto& cord : qubit) {
      h ^= std::hash<std::uint16_t>()(cord) + HASH_COMBINE_CONSTANT + (h << 6) + (h >> 2);
    }
  }
  return h;
}

void TrialData::SetFaultConfiguration(const SampledFaultConfiguration& faultConfiguration) {
  trialFaultConfiguration.clear();
  trialFaultConfiguration.push_back(faultConfiguration);
}

double TrialData::GetNumConfigs() const {
  return static_cast<double>(std::max<std::size_t>(trialFaultConfiguration.size(), 1));
}

std::ostream& WriteSampledFaultConfiguration(std::ostream& out, const SampledFaultConfiguration& faultConfiguration) {
  WriteVarUint(out, faultConfiguration.size());
  for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
    WriteVarUint(out, cycleIndex);
    const auto WriteCycleFaults =
        [&](const std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>& cycleFaults) {
          WriteVarUint(out, cycleFaults.first.size());
          for (const std::size_t scheduleIndex : cycleFaults.first) {
            WriteVarUint(out, scheduleIndex);
          }
          for (const std::uint16_t labelIndex : cycleFaults.second) {
            WriteVarUint(out, labelIndex);
          }
        };
    WriteCycleFaults(cycleFaultConfiguration.first);
    WriteCycleFaults(cycleFaultConfiguration.second);
  }
  return out;
}

bool ReadSampledFaultConfiguration(std::istream& in, SampledFaultConfiguration& faultConfiguration) {
  faultConfiguration.clear();
  std::uint64_t numCycles = 0;
  if (!ReadVarUint(in, numCycles)) {
    return false;
  }
  for (std::uint64_t cycleFaultConfigurationIndex = 0; cycleFaultConfigurationIndex < numCycles;
       ++cycleFaultConfigurationIndex) {
    std::uint64_t cycleIndex = 0;
    if (!ReadVarUint(in, cycleIndex)) {
      return false;
    }
    std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>> preCycleFaults;
    std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>> postCycleFaults;
    const auto ReadCycleFaults =
        [&](std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>& cycleFaults) -> bool {
      std::uint64_t faultCount = 0;
      if (!ReadVarUint(in, faultCount)) {
        return false;
      }
      std::size_t faultCountSize = 0;
      try {
        faultCountSize = CheckedIntegerCast<std::size_t>(faultCount, "ReadSampledFaultConfiguration fault count");
      } catch (const std::overflow_error&) {
        in.setstate(std::ios::failbit);
        return false;
      }
      // Grow only after consuming a valid value; a corrupt count must not allocate
      // an arbitrary amount of memory before the truncated payload is detected.
      for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
        std::uint64_t scheduleIndex = 0;
        if (!ReadVarUint(in, scheduleIndex)) {
          return false;
        }
        try {
          cycleFaults.first.push_back(
              CheckedIntegerCast<std::size_t>(scheduleIndex, "ReadSampledFaultConfiguration schedule index"));
        } catch (const std::overflow_error&) {
          in.setstate(std::ios::failbit);
          return false;
        }
      }
      for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
        std::uint64_t labelIndex = 0;
        if (!ReadVarUint(in, labelIndex)) {
          return false;
        }
        try {
          cycleFaults.second.push_back(
              CheckedIntegerCast<std::uint16_t>(labelIndex, "ReadSampledFaultConfiguration label index"));
        } catch (const std::overflow_error&) {
          in.setstate(std::ios::failbit);
          return false;
        }
      }
      return true;
    };
    if (!ReadCycleFaults(preCycleFaults) || !ReadCycleFaults(postCycleFaults)) {
      return false;
    }
    if (!faultConfiguration.emplace(cycleIndex, std::make_pair(std::move(preCycleFaults), std::move(postCycleFaults)))
             .second) {
      in.setstate(std::ios::failbit);
      return false;
    }
  }
  return true;
}

std::ostream& TrialData::Write(std::ostream& out) const {
  out.write(reinterpret_cast<const char*>(&randomSeed), sizeof(randomSeed));
  out.write(reinterpret_cast<const char*>(&trialWeight), sizeof(trialWeight));
  out.write(reinterpret_cast<const char*>(&trialExpectation), sizeof(trialExpectation));
  out.write(
      reinterpret_cast<const char*>(&configurationAcceptanceProbability), sizeof(configurationAcceptanceProbability));
  WriteVarUint(out, trialFaultConfiguration.size());
  for (const auto& faultConfiguration : trialFaultConfiguration) {
    WriteSampledFaultConfiguration(out, faultConfiguration);
  }
  return out;
}

std::istream& TrialData::Read(std::istream& in) {
  trialFaultConfiguration.clear();
  if (in.peek() == std::char_traits<char>::eof()) {
    in.setstate(std::ios::eofbit | std::ios::failbit);
    return in;
  }
  in.read(reinterpret_cast<char*>(&randomSeed), sizeof(randomSeed));
  in.read(reinterpret_cast<char*>(&trialWeight), sizeof(trialWeight));
  in.read(reinterpret_cast<char*>(&trialExpectation), sizeof(trialExpectation));
  in.read(reinterpret_cast<char*>(&configurationAcceptanceProbability), sizeof(configurationAcceptanceProbability));
  if (!in) {
    return in;
  }
  std::uint64_t outerSize = 0;
  if (!ReadVarUint(in, outerSize)) {
    return in;
  }
  std::size_t outerSizeCount = 0;
  try {
    outerSizeCount = CheckedIntegerCast<std::size_t>(outerSize, "TrialData::Read trial fault configuration count");
  } catch (const std::overflow_error&) {
    in.setstate(std::ios::failbit);
    return in;
  }
  for (std::size_t index = 0; index < outerSizeCount; ++index) {
    SampledFaultConfiguration faultConfiguration;
    if (!ReadSampledFaultConfiguration(in, faultConfiguration)) {
      return in;
    }
    trialFaultConfiguration.push_back(std::move(faultConfiguration));
  }
  return in;
}

FaultEdgeData::operator double() const {
  double product = 1.0;
  for (const auto& faultEntry : faultEntries) {
    product *= (1.0 - faultEntry.faultWeight);
  }
  double pTotal = 1.0 - product;
  if (pTotal <= 0.0) {
    return IMPOSSIBLE_EDGE_WEIGHT;
  }
  return -std::log(pTotal);
}

bool FaultEdgeData::operator<(const FaultEdgeData& other) const {
  const double lhs = *this;
  const double rhs = other;
  return lhs < rhs;
}

bool FaultEdgeData::operator==(const FaultEdgeData& other) const {
  const double lhs = *this;
  const double rhs = other;
  return lhs == rhs;
}

bool FaultEdgeData::operator>(const FaultEdgeData& other) const {
  return other < *this;
}

std::size_t ProjectHash<StabilizerGate>::operator()(const StabilizerGate& t) const {
  const auto& [cycleIndex, opType, qubitA, qubitB] = t;
  std::size_t h1 = std::hash<std::uint64_t>()(cycleIndex);
  std::size_t h2 = std::hash<std::string>()(opType);
  std::size_t h3 = ProjectHash<std::vector<std::uint16_t>>()(qubitA);
  std::size_t h4 = ProjectHash<std::vector<std::uint16_t>>()(qubitB);
  std::size_t seed = h1;
  seed ^= h2 + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  seed ^= h3 + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  seed ^= h4 + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  return seed;
}

std::size_t ProjectHash<Stabilizer>::operator()(const Stabilizer& stab) const {
  const auto& [ancillaryQubits, dataQubits, opScheduleCandidates] = stab;
  std::size_t seed = 0;
  for (const auto& qubit : ancillaryQubits) {
    seed ^= ProjectHash<std::vector<std::uint16_t>>()(qubit) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  }
  for (const auto& qubit : dataQubits) {
    seed ^= ProjectHash<std::vector<std::uint16_t>>()(qubit) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
  }
  for (const auto& candidate : opScheduleCandidates) {
    for (const auto& gate : candidate) {
      const auto& [cycleIndex, operationType, controlQubits, targetQubits] = gate;
      seed ^= std::hash<std::uint64_t>()(cycleIndex) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
      seed ^= std::hash<char>()(operationType) + HASH_COMBINE_CONSTANT + (seed << 6) + (seed >> 2);
      seed ^= ProjectHash<std::vector<QubitCoordinates>>()(controlQubits) + HASH_COMBINE_CONSTANT + (seed << 6) +
          (seed >> 2);
      seed ^= ProjectHash<std::vector<QubitCoordinates>>()(targetQubits) + HASH_COMBINE_CONSTANT + (seed << 6) +
          (seed >> 2);
    }
  }
  return seed;
}
