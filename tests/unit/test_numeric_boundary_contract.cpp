////////////////////////////////////////////////////////////
/// @file test_numeric_boundary_contract.cpp
/// @brief Checks numerical input boundaries against compiled production helpers.
///
/// Calls the compiled production entry points directly, so compiler-option effects on them are covered.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/Unitary.hpp>
#include <Simulation/Utility/DataIO.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Serialization.hpp>

#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Nonfinite target metrics must be rejected before conversion or caching.
////////////////////////////////////////////////////////////
TEST(ChannelNumericContract, UnitaryRejectsNonfiniteTargetMetrics) {
  Unitary channel("Z", {0.0, 0.1, 2});
  for (const double target :
       {std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()}) {
    SCOPED_TRACE(target);
    EXPECT_THROW(
        static_cast<ChannelBase&>(channel).ResolveChannelInfidelity(target, 1, "ChannelInfidelity(WRST)"),
        std::invalid_argument);
    EXPECT_THROW(
        static_cast<ChannelBase&>(channel).ResolveChannelInfidelity(target, 1, "ChannelInfidelity(AVG)"),
        std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Rejects a terminating varint whose tenth byte exceeds uint64 capacity.
///
/// Nine continuation bytes consume 63 bits; only one payload bit remains in
/// the tenth byte. Silent truncation can turn corrupt lengths into valid zeros.
////////////////////////////////////////////////////////////
TEST(SerializationNumericContract, RejectsOverflowInFinalVarintByte) {
  std::string bytes(9, static_cast<char>(0x80));
  bytes.push_back(static_cast<char>(0x02));
  std::istringstream input(bytes);
  std::uint64_t value = 0;
  EXPECT_FALSE(ReadVarUint(input, value));
  EXPECT_TRUE(input.fail());
}

////////////////////////////////////////////////////////////
/// @brief Quantized keys reject nonfinite and unrepresentable scaled values.
////////////////////////////////////////////////////////////
TEST(ChannelNumericContract, QuantizationChecksFiniteAndIntegerRange) {
  EXPECT_THROW(QuantizeDouble(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
  EXPECT_THROW(QuantizeDouble(std::numeric_limits<double>::infinity()), std::invalid_argument);
  EXPECT_THROW(QuantizeDouble(std::numeric_limits<double>::max()), std::out_of_range);
  EXPECT_THROW(QuantizeDouble(-std::numeric_limits<double>::max()), std::out_of_range);
  EXPECT_EQ(QuantizeDouble(0.0), 0);
  EXPECT_EQ(QuantizeDouble(DOUBLE_CACHE_QUANTUM), 1);
  EXPECT_EQ(QuantizeDouble(-DOUBLE_CACHE_QUANTUM), -1);
}

////////////////////////////////////////////////////////////
/// @brief The largest uint64 value remains a valid ten-byte varint.
////////////////////////////////////////////////////////////
TEST(SerializationNumericContract, LargestVarintRoundTrips) {
  std::stringstream bytes;
  WriteVarUint(bytes, std::numeric_limits<std::uint64_t>::max());
  std::uint64_t value = 0;
  ASSERT_TRUE(ReadVarUint(bytes, value));
  EXPECT_EQ(value, std::numeric_limits<std::uint64_t>::max());
}

////////////////////////////////////////////////////////////
/// @brief Declared trial lengths cannot trigger allocation without corresponding payload bytes.
////////////////////////////////////////////////////////////
TEST(SerializationNumericContract, RejectsOversizedTrialCountsBeforeAllocation) {
  std::stringstream payload;
  WriteVarUint(payload, 1);
  WriteVarUint(payload, 0);
  WriteVarUint(payload, std::numeric_limits<std::uint64_t>::max());
  SampledFaultConfiguration configuration;
  EXPECT_FALSE(ReadSampledFaultConfiguration(payload, configuration));
  EXPECT_TRUE(payload.fail());

  std::stringstream trialBytes;
  WriteBinaryPod(trialBytes, std::uint64_t{0});
  WriteBinaryPod(trialBytes, 1.0);
  WriteBinaryPod(trialBytes, 1.0);
  WriteBinaryPod(trialBytes, 1.0);
  WriteVarUint(trialBytes, std::numeric_limits<std::uint64_t>::max());
  TrialData trial;
  EXPECT_NO_THROW(trial.Read(trialBytes));
  EXPECT_TRUE(trialBytes.fail());
  EXPECT_TRUE(trial.trialFaultConfiguration.empty());
}

////////////////////////////////////////////////////////////
/// @brief Invalid cache sizes fail before allocating a declared oversized payload.
////////////////////////////////////////////////////////////
TEST(SerializationNumericContract, RejectsTruncatedAndOversizedPayloads) {
  std::stringstream bytes;
  WriteBinaryPod(bytes, std::numeric_limits<std::uint64_t>::max());
  EXPECT_THROW(ReadBinaryString(bytes, "invalid-string"), std::runtime_error);
  bytes.clear();
  bytes.seekg(0);
  EXPECT_THROW(ReadBinaryQubitCoordinates(bytes, "invalid-coordinate"), std::runtime_error);
  ApplyTestPathRedirects();
  const auto file = GetTestResourcesPath() / "invalid-circuit-length.bin";
  {
    std::ofstream out(file, std::ios::binary);
    WriteBinaryPod(out, std::numeric_limits<std::size_t>::max());
  }
  EXPECT_THROW(LoadCircuitLayout(file), std::runtime_error);
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.put('\0');
  }
  EXPECT_THROW(LoadCircuitLayout(file), std::runtime_error);
  std::filesystem::remove(file);
}

////////////////////////////////////////////////////////////
/// @brief A failed invalidation may be retried after the blocking filesystem entry is repaired.
////////////////////////////////////////////////////////////
TEST(SerializationNumericContract, CacheInvalidationFailureDoesNotClaimSuccess) {
  // ClearCachePath remembers cleared paths for the whole process, so a repeated run needs its own folder.
  static std::size_t invocation = 0;
  const auto parent = GetTestResourcesPath() / ("cache-invalidation-blocking-file-" + std::to_string(++invocation));
  const auto child = parent / "cache.bin";
  std::filesystem::remove_all(parent);
  {
    std::ofstream out(parent);
    out << "not a directory";
  }
  EXPECT_THROW(ClearCachePath(child), std::filesystem::filesystem_error);
  std::filesystem::remove(parent);
  std::filesystem::create_directory(parent);
  {
    std::ofstream out(child);
    out << "stale";
  }
  EXPECT_TRUE(ClearCachePath(child));
  EXPECT_FALSE(std::filesystem::exists(child));
  EXPECT_FALSE(ClearCachePath(child));
  std::filesystem::remove(parent);
}
