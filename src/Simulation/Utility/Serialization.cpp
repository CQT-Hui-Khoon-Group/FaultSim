////////////////////////////////////////////////////////////
/// @file Serialization.cpp
/// @brief Binary varint and operation-label table serialization helpers.
///
/// Encodes the shared binary fields used by saved trials and derived caches.
/// Primitive native-value I/O, compact unsigned integers and operation-label tables
/// are separated from higher-level record ownership and compression.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Utility/Operations.hpp>
#include <Simulation/Utility/Serialization.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <ios>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

void WriteVarUint(std::ostream& out, std::uint64_t value) {
  while (value >= 0x80U) {
    const std::uint8_t byte = static_cast<std::uint8_t>(value) | 0x80U;
    out.put(static_cast<char>(byte));
    value >>= 7U;
  }
  out.put(static_cast<char>(static_cast<std::uint8_t>(value)));
}

bool ReadVarUint(std::istream& in, std::uint64_t& value) {
  value = 0;
  int shift = 0;
  while (shift < 64) {
    int rawByte = in.get();
    if (rawByte == std::char_traits<char>::eof()) {
      in.setstate(std::ios::failbit | std::ios::eofbit);
      return false;
    }
    const std::uint8_t byte = static_cast<std::uint8_t>(rawByte);
    if (shift == 63 && (byte & 0xFEU) != 0) {
      in.setstate(std::ios::failbit);
      return false;
    }
    value |= (static_cast<std::uint64_t>(byte & 0x7FU) << shift);
    if ((byte & 0x80U) == 0) {
      return true;
    }
    shift += 7;
  }

  in.setstate(std::ios::failbit);
  return false;
}

void WriteBinaryString(std::ostream& out, const std::string& value) {
  const auto size = static_cast<std::uint64_t>(value.size());
  WriteBinaryPod(out, size);
  if (!value.empty()) {
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
  }
}

std::string ReadBinaryString(std::istream& in, const std::filesystem::path& path) {
  const auto size = ReadBinaryPod<std::uint64_t>(in, path);
  ValidateBinaryPayloadSize(in, size, 1, path);
  std::string value(size, '\0');
  if (size > 0) {
    in.read(value.data(), static_cast<std::streamsize>(size));
    if (!in) {
      throw std::runtime_error("Binary cache is corrupt or truncated: " + path.string());
    }
  }
  return value;
}

void ValidateBinaryPayloadSize(
    std::istream& in,
    const std::uint64_t count,
    const std::uint64_t minimumElementBytes,
    const std::filesystem::path& path) {
  const auto position = in.tellg();
  if (position < 0 || minimumElementBytes == 0) {
    throw std::runtime_error("Binary cache requires a seekable input: " + path.string());
  }
  in.seekg(0, std::ios::end);
  const auto end = in.tellg();
  in.seekg(position);
  if (!in || end < position || count > static_cast<std::uint64_t>(end - position) / minimumElementBytes ||
      count > std::numeric_limits<std::size_t>::max() ||
      count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / minimumElementBytes) {
    throw std::runtime_error("Binary cache has an invalid payload length: " + path.string());
  }
}

void WriteBinaryQubitCoordinates(std::ostream& out, const QubitCoordinates& qubit) {
  const auto size = static_cast<std::uint64_t>(qubit.size());
  WriteBinaryPod(out, size);
  for (const auto coordinate : qubit) {
    WriteBinaryPod(out, coordinate);
  }
}

QubitCoordinates ReadBinaryQubitCoordinates(std::istream& in, const std::filesystem::path& path) {
  const auto size = ReadBinaryPod<std::uint64_t>(in, path);
  ValidateBinaryPayloadSize(in, size, sizeof(std::uint16_t), path);
  QubitCoordinates qubit;
  qubit.reserve(size);
  for (std::uint64_t index = 0; index < size; ++index) {
    qubit.push_back(ReadBinaryPod<std::uint16_t>(in, path));
  }
  return qubit;
}

void WriteBinaryCircuitLocation(std::ostream& out, const CircuitLocation& location) {
  WriteBinaryPod(out, location.cycleIndex);
  WriteBinaryString(out, location.operationType);
  const auto qubitCount = static_cast<std::uint64_t>(location.qubits.size());
  WriteBinaryPod(out, qubitCount);
  for (const auto& qubit : location.qubits) {
    WriteBinaryQubitCoordinates(out, qubit);
  }
}

CircuitLocation ReadBinaryCircuitLocation(std::istream& in, const std::filesystem::path& path) {
  CircuitLocation location;
  location.cycleIndex = ReadBinaryPod<std::uint64_t>(in, path);
  location.operationType = ReadBinaryString(in, path);
  const auto qubitCount = ReadBinaryPod<std::uint64_t>(in, path);
  ValidateBinaryPayloadSize(in, qubitCount, sizeof(std::uint64_t), path);
  location.qubits.reserve(qubitCount);
  for (std::uint64_t qubitIndex = 0; qubitIndex < qubitCount; ++qubitIndex) {
    location.qubits.push_back(ReadBinaryQubitCoordinates(in, path));
  }
  return location;
}

void WriteBinaryDetector(std::ostream& out, const Detector& detector) {
  WriteBinaryString(out, DetectorFamilyToString(detector.family));
  std::vector<std::pair<QubitCoordinates, std::vector<std::uint64_t>>> entries(detector.begin(), detector.end());
  for (auto& [qubit, cycles] : entries) {
    (void)qubit;
    std::sort(cycles.begin(), cycles.end());
  }
  std::sort(entries.begin(), entries.end());

  const auto entryCount = static_cast<std::uint64_t>(entries.size());
  WriteBinaryPod(out, entryCount);
  for (const auto& [qubit, cycles] : entries) {
    WriteBinaryQubitCoordinates(out, qubit);
    const auto cycleCount = static_cast<std::uint64_t>(cycles.size());
    WriteBinaryPod(out, cycleCount);
    for (const auto cycle : cycles) {
      WriteBinaryPod(out, cycle);
    }
  }
}

Detector ReadBinaryDetector(std::istream& in, const std::filesystem::path& path) {
  Detector detector;
  detector.family = ParseDetectorFamily(ReadBinaryString(in, path));
  const auto entryCount = ReadBinaryPod<std::uint64_t>(in, path);
  ValidateBinaryPayloadSize(in, entryCount, 2 * sizeof(std::uint64_t), path);
  for (std::uint64_t entryIndex = 0; entryIndex < entryCount; ++entryIndex) {
    QubitCoordinates qubit = ReadBinaryQubitCoordinates(in, path);
    const auto cycleCount = ReadBinaryPod<std::uint64_t>(in, path);
    ValidateBinaryPayloadSize(in, cycleCount, sizeof(std::uint64_t), path);
    std::vector<std::uint64_t> cycles;
    cycles.reserve(cycleCount);
    for (std::uint64_t cycleIndex = 0; cycleIndex < cycleCount; ++cycleIndex) {
      cycles.push_back(ReadBinaryPod<std::uint64_t>(in, path));
    }
    detector.emplace(std::move(qubit), std::move(cycles));
  }
  return detector;
}

void EnsureGoodBinaryWrite(const std::ostream& out, const std::filesystem::path& path) {
  if (!out) {
    throw std::runtime_error("Binary cache write failed: " + path.string());
  }
}

std::vector<std::string> BuildSerializedFaultOperationLabelTable() {
  const std::array<std::string, 2> hadamardGroup = {"I", "H"};
  const std::array<std::string, 3> phaseGroup = {"I", "V", "W"};
  const std::array<std::string, 4> pauliGroup = {"I", "X", "Y", "Z"};

  std::vector<std::string> labels;
  labels.reserve(12000);

  for (const auto& clifford : SQ_CLIFFORD_OPERATIONS) {
    labels.push_back(clifford);
  }
  labels.insert(labels.end(), {"RX", "RY", "RZ", "R_X", "R_Y", "R_Z"});

  for (const auto& hOperation0 : hadamardGroup) {
    for (const auto& hOperation1 : hadamardGroup) {
      for (const auto& sOperation0 : phaseGroup) {
        for (const auto& sOperation1 : phaseGroup) {
          for (const auto& pOperation0 : pauliGroup) {
            for (const auto& pOperation1 : pauliGroup) {
              std::string cliffordOperator0 = JoinStringsExcept({hOperation0, sOperation0, pOperation0}, "I");
              std::string cliffordOperator1 = JoinStringsExcept({hOperation1, sOperation1, pOperation1}, "I");
              if (cliffordOperator0.empty()) {
                cliffordOperator0 = "I";
              }
              if (cliffordOperator1.empty()) {
                cliffordOperator1 = "I";
              }

              std::string class1Label = cliffordOperator0 + "|" + cliffordOperator1;
              if (class1Label == "I|I") {
                class1Label = "I";
              }
              labels.push_back(class1Label);

              std::string hsOperator0 = JoinStringsExcept({hOperation0, sOperation0}, "I");
              std::string hsOperator1 = JoinStringsExcept({hOperation1, sOperation1}, "I");
              if (hsOperator0.empty()) {
                hsOperator0 = "I";
              }
              if (hsOperator1.empty()) {
                hsOperator1 = "I";
              }

              labels.push_back(hsOperator0 + "|" + hsOperator1 + "SWAP" + pOperation0 + "|" + pOperation1);

              for (const auto& sOperation0Prime : phaseGroup) {
                for (const auto& sOperation1Prime : phaseGroup) {
                  std::string spOperator0 = JoinStringsExcept({sOperation0Prime, pOperation0}, "I");
                  std::string spOperator1 = JoinStringsExcept({sOperation1Prime, pOperation1}, "I");
                  if (spOperator0.empty()) {
                    spOperator0 = "I";
                  }
                  if (spOperator1.empty()) {
                    spOperator1 = "I";
                  }

                  labels.push_back(hsOperator0 + "|" + hsOperator1 + "CNOT" + spOperator0 + "|" + spOperator1);
                  labels.push_back(hsOperator0 + "|" + hsOperator1 + "iSWAP" + spOperator0 + "|" + spOperator1);
                }
              }
            }
          }
        }
      }
    }
  }

  for (const auto& pauli0 : pauliGroup) {
    for (const auto& pauli1 : pauliGroup) {
      if (pauli0 == "I" && pauli1 == "I") {
        continue;
      }
      labels.push_back("R" + pauli0 + pauli1);
      labels.push_back("R_" + pauli0 + pauli1);
    }
  }

  std::sort(labels.begin(), labels.end());
  labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
  return labels;
}

const std::vector<std::string>& GetSerializedFaultOperationLabelTable() {
  ////////////////////////////////////////////////////////////
  /// @brief Shared sorted operation-label table defining serialized fault label indices.
  ////////////////////////////////////////////////////////////
  static const std::vector<std::string> labels = BuildSerializedFaultOperationLabelTable();
  return labels;
}

std::unordered_map<std::string, std::uint16_t> BuildSerializedStringIndexMap(const std::vector<std::string>& labels) {
  std::unordered_map<std::string, std::uint16_t> indices;
  indices.reserve(labels.size());
  for (std::uint16_t i = 0; i < labels.size(); ++i) {
    indices.emplace(labels[i], i);
  }
  return indices;
}

const std::unordered_map<std::string, std::uint16_t>& GetSerializedFaultOperationLabelIndexMap() {
  ////////////////////////////////////////////////////////////
  /// @brief Shared reverse lookup from operation labels to their serialized indices.
  ////////////////////////////////////////////////////////////
  static const std::unordered_map<std::string, std::uint16_t> indices =
      BuildSerializedStringIndexMap(GetSerializedFaultOperationLabelTable());
  return indices;
}
