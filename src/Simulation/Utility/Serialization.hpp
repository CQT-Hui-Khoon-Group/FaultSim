////////////////////////////////////////////////////////////
/// @file Serialization.hpp
/// @brief Binary varint and operation-label table serialization helpers.
///
/// Encodes the shared binary fields used by saved trials and derived caches.
/// Primitive native-value I/O, compact unsigned integers and operation-label tables
/// are separated from higher-level record ownership and compression.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef SERIALIZATION_HPP
#define SERIALIZATION_HPP

#include <Simulation/Utility/Types.hpp>

#include <cstdint>
#include <filesystem>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Writes a trivially copyable value to a binary stream.
///
/// Writes the native object representation without byte-order conversion or a stream-state check.
/// Call EnsureGoodBinaryWrite after a complete record; readers require a compatible representation.
/// Higher-level serializers should prefer the named helpers below for compound FaultSim types.
///
/// @tparam T Trivially copyable field type.
/// @param out Output stream.
/// @param value Value to write.
////////////////////////////////////////////////////////////
template <typename T>
void WriteBinaryPod(std::ostream& out, const T& value) {
  static_assert(std::is_trivially_copyable_v<T>, "WriteBinaryPod requires a trivially copyable type.");
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

////////////////////////////////////////////////////////////
/// @brief Reads a trivially copyable value from a binary stream.
///
/// @tparam T Trivially copyable field type.
/// @param in Input stream.
/// @param path File path used in corruption/truncation diagnostics.
/// @return Value read from @p in.
/// @throws std::runtime_error If the requested bytes cannot be read; field values are not validated.
////////////////////////////////////////////////////////////
template <typename T>
T ReadBinaryPod(std::istream& in, const std::filesystem::path& path) {
  static_assert(std::is_trivially_copyable_v<T>, "ReadBinaryPod requires a trivially copyable type.");
  T value{};
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!in) {
    throw std::runtime_error("Binary cache is corrupt or truncated: " + path.string());
  }
  return value;
}

////////////////////////////////////////////////////////////
/// @brief Writes an unsigned integer using variable-length encoding.
///
/// Emits least-significant seven-bit groups first, with bit 7 indicating another byte follows.
///
/// @param out Output stream.
/// @param value Value to write.
////////////////////////////////////////////////////////////
void WriteVarUint(std::ostream& out, std::uint64_t value);

////////////////////////////////////////////////////////////
/// @brief Reads an unsigned integer written with WriteVarUint.
///
/// @param in Input stream.
/// @param value Output value.
/// @return True for a representable terminated value; false with failbit at the end of the stream,
///         excessive continuation or overflow. The output may be partial on failure.
///         Nonminimal but representable encodings are accepted.
////////////////////////////////////////////////////////////
bool ReadVarUint(std::istream& in, std::uint64_t& value);

////////////////////////////////////////////////////////////
/// @brief Validates a length against the remaining bytes before allocating a payload.
///
/// Used by owned file/string cache readers. The stream must be seekable; its
/// position is preserved. Division avoids overflow for malformed length fields.
///
/// @param in Seekable binary input at the start of the payload.
/// @param count Number of elements to read.
/// @param minimumElementBytes Minimum serialized bytes required per element, at least one.
/// @param path Cache path included in error messages.
/// @throws std::runtime_error If the length is unrepresentable, truncated or the input is not seekable.
////////////////////////////////////////////////////////////
void ValidateBinaryPayloadSize(
    std::istream& in,
    std::uint64_t count,
    std::uint64_t minimumElementBytes,
    const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Writes a length-prefixed string to a binary stream.
///
/// Format: native uint64_t byte count followed by the string bytes, without a terminator.
///
/// @param out Output stream.
/// @param value String payload to write.
////////////////////////////////////////////////////////////
void WriteBinaryString(std::ostream& out, const std::string& value);

////////////////////////////////////////////////////////////
/// @brief Reads a length-prefixed string from a binary stream.
///
/// @param in Input stream.
/// @param path File path used in corruption/truncation diagnostics.
/// @return String payload.
/// @throws std::runtime_error If the stream is truncated or corrupt.
////////////////////////////////////////////////////////////
std::string ReadBinaryString(std::istream& in, const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Writes qubit coordinates to a binary stream.
///
/// Format: native uint64_t dimension count followed by native uint16_t coordinates.
///
/// @param out Output stream.
/// @param qubit Coordinate vector to write.
////////////////////////////////////////////////////////////
void WriteBinaryQubitCoordinates(std::ostream& out, const QubitCoordinates& qubit);

////////////////////////////////////////////////////////////
/// @brief Reads qubit coordinates from a binary stream.
///
/// @param in Input stream.
/// @param path File path used in corruption/truncation diagnostics.
/// @return Coordinate vector.
////////////////////////////////////////////////////////////
QubitCoordinates ReadBinaryQubitCoordinates(std::istream& in, const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Writes a circuit location to a binary stream.
///
/// Format: native uint64_t cycle index, a binary string operation label, native uint64_t
/// qubit count, then that many WriteBinaryQubitCoordinates records in target order.
///
/// @param out Output stream.
/// @param location Circuit location to write.
////////////////////////////////////////////////////////////
void WriteBinaryCircuitLocation(std::ostream& out, const CircuitLocation& location);

////////////////////////////////////////////////////////////
/// @brief Reads a circuit location from a binary stream.
///
/// @param in Input stream.
/// @param path File path used in corruption/truncation diagnostics.
/// @return Circuit location.
////////////////////////////////////////////////////////////
CircuitLocation ReadBinaryCircuitLocation(std::istream& in, const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Writes a detector identity to a binary stream.
///
/// Detector entries and cycle vectors are sorted before writing so equivalent
/// unordered maps serialize deterministically.
/// Format: binary string family, native uint64_t entry count, then each coordinate record,
/// native uint64_t cycle count, and native uint64_t cycle indices.
///
/// @param out Output stream.
/// @param detector Detector identity to write.
////////////////////////////////////////////////////////////
void WriteBinaryDetector(std::ostream& out, const Detector& detector);

////////////////////////////////////////////////////////////
/// @brief Reads a detector identity from a binary stream.
///
/// @param in Input stream.
/// @param path File path used in corruption/truncation diagnostics.
/// @return Detector identity.
////////////////////////////////////////////////////////////
Detector ReadBinaryDetector(std::istream& in, const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Throws if a binary output stream failed.
///
/// @param out Output stream to inspect.
/// @param path File path used in write-failure diagnostics.
/// @throws std::runtime_error If @p out is in a failed state.
////////////////////////////////////////////////////////////
void EnsureGoodBinaryWrite(const std::ostream& out, const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Builds the deterministic serialized lookup table for sampled fault-operation labels.
///
/// @return Serialized fault-operation label table.
////////////////////////////////////////////////////////////
std::vector<std::string> BuildSerializedFaultOperationLabelTable();

////////////////////////////////////////////////////////////
/// @brief Returns the deterministic serialized fault-operation lookup table.
///
/// @return Process-lifetime label table.
////////////////////////////////////////////////////////////
const std::vector<std::string>& GetSerializedFaultOperationLabelTable();

////////////////////////////////////////////////////////////
/// @brief Builds a reverse lookup map for a deterministic string table.
///
/// @param labels Label table with fewer than 65,536 entries; this size precondition is not checked.
/// @return Label-to-index map; duplicate labels retain their first index.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, std::uint16_t> BuildSerializedStringIndexMap(const std::vector<std::string>& labels);

////////////////////////////////////////////////////////////
/// @brief Returns the reverse lookup map for serialized fault-operation labels.
///
/// @return Label-to-index map.
////////////////////////////////////////////////////////////
const std::unordered_map<std::string, std::uint16_t>& GetSerializedFaultOperationLabelIndexMap();

#endif  // SERIALIZATION_HPP
