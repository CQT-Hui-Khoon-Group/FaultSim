////////////////////////////////////////////////////////////
/// @file test_channel_implementations.cpp
/// @brief Tests for concrete noise channel implementations in FaultSim.
///
/// This test file checks the specific channel implementations including:
/// - Depolarizing channel with various parameter configurations
/// - Amplitude damping channel
/// - Unitary channel with different rotation axes
/// - Nonunitary channel with different parameters
/// - NonunitaryWithFixedRatios channel
/// - NonunitaryWithUnitaryKraus channel with configurable branch probabilities
/// - NonunitaryWithDilutedUnitaryKraus channel with fixed-angle identity dilution
/// - StochasticStabilizer channel with identifier-generated nonnegative stabilizer mixtures
/// - Mixture channel with recursively composed weighted child channels
/// - JointComposition channel with ordered relative-infidelity child channels
/// - Channel parameter parsing and validation
/// - Channel-specific mathematical properties
///
/// The tests check parsing, Kraus and Pauli transfer matrix (PTM) construction, distribution generation, and selected
/// numerical properties through the public channel application programming interfaces (APIs). Shared-index probes
/// additionally verify byte-based freshness, local overrides, concurrent reuse, and malformed records. WRST and AVG
/// denote worst-case and average channel infidelity.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/AmplitudeDamping.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/ChannelBase.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Channel/Depolarizing.hpp>
#include <Simulation/Noise/Channel/JointComposition.hpp>
#include <Simulation/Noise/Channel/Mixture.hpp>
#include <Simulation/Noise/Channel/Nonunitary.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithDilutedUnitaryKraus.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithFixedRatios.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithUnitaryKraus.hpp>
#include <Simulation/Noise/Channel/PauliTwirling.hpp>
#include <Simulation/Noise/Channel/StochasticStabilizer.hpp>
#include <Simulation/Noise/Channel/Unitary.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <execution>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <test_paths.hpp>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Allowance for values that agree up to last-digit floating-point rounding.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_ROUNDING_TOLERANCE = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Allowance for closed-form and computed values that agree up to accumulated rounding.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_EXACT_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Allowance between a conditional distribution and its reference distribution.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_CONDITIONAL_DISTRIBUTION_TOLERANCE = 1e-11;

////////////////////////////////////////////////////////////
/// @brief Allowance for matrices, states and sums built along different exact routes.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_MATRIX_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Allowance for a strength or composed transfer matrix reproduced from a numerical solve.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_REPRODUCED_SOLVE_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Relative allowance for a metric resolved back to its target through a linear strength map.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_RESOLUTION_RELATIVE_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the stochastic-stabilizer resolution allowance at tiny targets.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_RESOLUTION_ABSOLUTE_FLOOR = 5e-14;

////////////////////////////////////////////////////////////
/// @brief Allowance for decompositions, Kraus sets and strengths that come from numerical solves.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_SOLVER_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Relative residual allowed for the nonidentity part of a stable reference reconstruction.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_NORMALIZED_RECONSTRUCTION_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Allowance for one-qubit Kraus completeness across every channel fixture.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_ONE_QUBIT_COMPLETENESS_TOLERANCE = 5e-9;

////////////////////////////////////////////////////////////
/// @brief Allowance for the first row of a one-qubit trace-preserving Pauli transfer matrix.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_ONE_QUBIT_FIRST_ROW_TOLERANCE = 2e-9;

////////////////////////////////////////////////////////////
/// @brief Allowance for two-qubit Kraus completeness and transfer-matrix first rows across every channel fixture.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_TWO_QUBIT_STRUCTURE_TOLERANCE = 2e-8;

////////////////////////////////////////////////////////////
/// @brief Allowance between a two-qubit transfer matrix and the one rebuilt from its Kraus operators.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_TWO_QUBIT_MATCH_TOLERANCE = 5e-9;

////////////////////////////////////////////////////////////
/// @brief Smallest nonidentity reference coefficient, relative to the nonidentity mass, that a stable region keeps.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_MINIMUM_NORMALIZED_MAGNITUDE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Allowance between depolarizing Kraus operators and Pauli matrices scaled by the square roots of their
///        weights.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_PAULI_KRAUS_TOLERANCE = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Absolute allowance between the one-qubit worst-case infidelity search and an independent search.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_ONE_QUBIT_WRST_ABSOLUTE_TOLERANCE = 2e-8;

////////////////////////////////////////////////////////////
/// @brief Relative allowance between the one-qubit worst-case infidelity search and an independent search.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_ONE_QUBIT_WRST_RELATIVE_TOLERANCE = 2e-3;

////////////////////////////////////////////////////////////
/// @brief Absolute allowance between the two-qubit worst-case infidelity search and an independent multistart search.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_TWO_QUBIT_WRST_ABSOLUTE_TOLERANCE = 2e-6;

////////////////////////////////////////////////////////////
/// @brief Relative allowance between the two-qubit worst-case infidelity search and an independent multistart search.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_TWO_QUBIT_WRST_RELATIVE_TOLERANCE = 2e-2;

////////////////////////////////////////////////////////////
/// @brief Allowance between worst-case infidelities of one map evaluated from Kraus operators and from its transfer
///        matrix.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_WRST_EVALUATION_TOLERANCE = 2e-10;

////////////////////////////////////////////////////////////
/// @brief Allowance on the pinned infidelity of a fixed witness state.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_WITNESS_TOLERANCE = 2e-14;

////////////////////////////////////////////////////////////
/// @brief Relative allowance between a requested channel metric and the metric of the resolved channel.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Relative allowance between a two-qubit target infidelity and the infidelity at its resolved strength.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_TWO_QUBIT_STRENGTH_RELATIVE_TOLERANCE = 5e-3;

////////////////////////////////////////////////////////////
/// @brief Relative allowance between a target and the largest of repeated worst-case infidelity searches.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_REPEATED_WRST_RELATIVE_TOLERANCE = 5e-2;

////////////////////////////////////////////////////////////
/// @brief Allowance between the worst-case infidelity of a mixture child and the common calibrated value.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_COMMON_CHILD_WRST_TOLERANCE = 5e-6;

////////////////////////////////////////////////////////////
/// @brief Allowance between the infidelity of a joint-composition child and its share of the latent strength.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_CHILD_CALIBRATION_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Allowance on the trace of a state after a fixed-ratio channel.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_FIXED_RATIO_TRACE_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Relative allowance between a requested average infidelity and that of the resolved, optionally twirled,
///        channel.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_TWIRLED_AVERAGE_RELATIVE_TOLERANCE = 0.002;

////////////////////////////////////////////////////////////
/// @brief Smallest total negativity that fixed-ratio generation draws.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_MINIMUM_TOTAL_NEGATIVITY = 1e-2;

////////////////////////////////////////////////////////////
/// @brief Largest total negativity that fixed-ratio generation draws.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_MAXIMUM_TOTAL_NEGATIVITY = 0.99;

////////////////////////////////////////////////////////////
/// @brief Largest ratio between a reference proxy weight and the matching adjacent-target proxy weight.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_PROXY_WEIGHT_RATIO_LIMIT = 1e4;

////////////////////////////////////////////////////////////
/// @brief Smallest difference that counts two generated definitions as distinct.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_TEST_DISTINCT_DEFINITION_THRESHOLD = 1e-6;

////////////////////////////////////////////////////////////
/// @class TestChannelImplementationsScopedResourcesPath
/// @brief Resource-acquisition-is-initialization (RAII) resource-directory redirection that preserves failed fixtures.
////////////////////////////////////////////////////////////
class TestChannelImplementationsScopedResourcesPath {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Selects a fresh test directory, archiving any earlier failure at this path.
    ///
    /// @param resourcesPath Isolated resource directory used by the fixture.
    ////////////////////////////////////////////////////////////
    explicit TestChannelImplementationsScopedResourcesPath(std::filesystem::path resourcesPath)
        : priorResourcesPath(RESOURCES_PATH), resourcesPath(std::move(resourcesPath)) {
      if (std::filesystem::exists(this->resourcesPath / "Failure.txt")) {
        std::size_t suffix = 1;
        std::filesystem::path archive;
        do {
          archive = this->resourcesPath.string() + ".failed-" + std::to_string(suffix++);
        } while (std::filesystem::exists(archive));
        std::filesystem::rename(this->resourcesPath, archive);
      }
      std::error_code ec;
      std::filesystem::remove_all(this->resourcesPath, ec);
      std::filesystem::create_directories(this->resourcesPath);
      RESOURCES_PATH = this->resourcesPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the resource root; retains the fixture's caches on assertion failure or exception.
    ////////////////////////////////////////////////////////////
    ~TestChannelImplementationsScopedResourcesPath() {
      RESOURCES_PATH = priorResourcesPath;
      if (::testing::Test::HasFailure() || std::uncaught_exceptions() > exceptionsOnEntry) {
        std::ofstream(resourcesPath / "Failure.txt") << "Failed test fixture; retain its caches.\n";
        std::cerr << "Preserved failed channel fixture: " << resourcesPath << '\n';
        return;
      }
      std::error_code ec;
      std::filesystem::remove_all(resourcesPath, ec);
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Resource root saved for restoration.
    ////////////////////////////////////////////////////////////
    std::filesystem::path priorResourcesPath;

    ////////////////////////////////////////////////////////////
    /// @brief Resource directory owned by this test scope.
    ////////////////////////////////////////////////////////////
    std::filesystem::path resourcesPath;

    ////////////////////////////////////////////////////////////
    /// @brief Exception depth at construction, used to detect unwinding through this scope.
    ////////////////////////////////////////////////////////////
    int exceptionsOnEntry = std::uncaught_exceptions();
};

////////////////////////////////////////////////////////////
/// @brief Failed fixture files survive unwinding and the next use of the same path.
////////////////////////////////////////////////////////////
TEST(ChannelFixturePreservation, ExceptionRetainsFixtureAcrossNextRun) {
  const auto root = std::filesystem::absolute(GetTestScratchPath()) / "ChannelFixturePreservation";
  const auto archive = std::filesystem::path(root.string() + ".failed-1");
  std::filesystem::remove_all(root);
  std::filesystem::remove_all(archive);
  const auto prior = RESOURCES_PATH;
  EXPECT_THROW(
      {
        TestChannelImplementationsScopedResourcesPath scope(root);
        std::ofstream(root / "Cache.bin") << "retained-cache";
        throw std::runtime_error("fixture preservation probe");
      },
      std::runtime_error);
  EXPECT_EQ(RESOURCES_PATH, prior);
  ASSERT_TRUE(std::filesystem::exists(root / "Failure.txt"));
  const auto archivedCache = archive / "Cache.bin";
  {
    TestChannelImplementationsScopedResourcesPath scope(root);
    ASSERT_TRUE(std::filesystem::exists(archivedCache));
    std::ifstream input(archivedCache);
    std::string contents;
    std::getline(input, contents);
    EXPECT_EQ(contents, "retained-cache");
    EXPECT_FALSE(std::filesystem::exists(root / "Cache.bin"));
  }
  EXPECT_EQ(RESOURCES_PATH, prior);
  EXPECT_FALSE(std::filesystem::exists(root));
  EXPECT_TRUE(std::filesystem::exists(archivedCache));
  std::filesystem::remove_all(archive);
}

////////////////////////////////////////////////////////////
/// @class TestChannelImplementationsChannelCacheProbe
/// @brief Exposes per-instance membership and shared snapshot identity without changing channel calculations.
////////////////////////////////////////////////////////////
class TestChannelImplementationsChannelCacheProbe : public Depolarizing {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs the fixed depolarizing channel under the active test resource root.
    ////////////////////////////////////////////////////////////
    TestChannelImplementationsChannelCacheProbe() : Depolarizing("X:1|Y:1|Z:1", {1e-4, 1e-2, 2}) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Exposes payload-index identifiers for fixture assertions.
    ////////////////////////////////////////////////////////////
    using ChannelBase::CacheIndex;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes membership queries for fixture assertions.
    ///
    /// @copydetails ChannelBase::HasCachedIndex
    ////////////////////////////////////////////////////////////
    using ChannelBase::HasCachedIndex;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes local membership overrides for isolation checks.
    ///
    /// @copydetails ChannelBase::SetCachedIndex
    ////////////////////////////////////////////////////////////
    using ChannelBase::SetCachedIndex;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes instance-local clearing for invalidation checks.
    ////////////////////////////////////////////////////////////
    using ChannelBase::ClearCacheIndexes;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the shared snapshot's identity without transferring ownership.
    ///
    /// @return Snapshot address, or null before an index snapshot has been loaded.
    ////////////////////////////////////////////////////////////
    const void* SnapshotIdentity() const {
      return sharedCacheIndexes.get();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Overrides a persisted strength without writing it to disk.
    ///
    /// @param infidelity Canonical infidelity identifying the entry.
    /// @param strength One-qubit strength used only by this instance.
    ////////////////////////////////////////////////////////////
    void SetLocalStrength(double infidelity, double strength) {
      cachedChannelStrengths[1][QuantizeDouble(infidelity)] = strength;
    }
};

////////////////////////////////////////////////////////////
/// @brief Appends one native binary membership or strength record to an isolated fixture.
///
/// @param path Index file to append.
/// @param numQubits Serialized channel arity.
/// @param infidelity Canonical channel infidelity.
/// @param strength Optional third field for a strength-index record.
/// @throws std::runtime_error If the record cannot be written.
////////////////////////////////////////////////////////////
static void TestChannelImplementationsAppendChannelIndexRecord(
    const std::filesystem::path& path,
    std::uint64_t numQubits,
    double infidelity,
    std::optional<double> strength = std::nullopt) {
  std::ofstream file(path, std::ios::binary | std::ios::app);
  file.write(reinterpret_cast<const char*>(&numQubits), sizeof(numQubits));
  file.write(reinterpret_cast<const char*>(&infidelity), sizeof(infidelity));
  if (strength) {
    file.write(reinterpret_cast<const char*>(&*strength), sizeof(*strength));
  }
  if (!file) {
    throw std::runtime_error("Unable to write test channel index.");
  }
}

////////////////////////////////////////////////////////////
/// @brief Identical files share parsed indexes while local additions, suppression, copying, and clearing stay isolated.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, ReusesIndexesAndIsolatesOverrides) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_indexes");
  TestChannelImplementationsChannelCacheProbe seed;
  const auto directory = GetChannelDir() / seed.GetChannelIdentifier(true);
  const std::array<const char*, 4> files = {
      "kraus_cache.bin", "ptm_cache.bin", "quasi_dist_cache.bin", "sampling_dist_cache.bin"};
  for (const auto* file : files) {
    TestChannelImplementationsAppendChannelIndexRecord(directory / file, 1, 0.01);
    TestChannelImplementationsAppendChannelIndexRecord(directory / file, 2, 0.02);
  }
  TestChannelImplementationsChannelCacheProbe first;
  TestChannelImplementationsChannelCacheProbe second;
  ASSERT_NE(first.SnapshotIdentity(), nullptr);
  EXPECT_EQ(first.SnapshotIdentity(), second.SnapshotIdentity());
  for (const auto index :
       {TestChannelImplementationsChannelCacheProbe::CacheIndex::KRAUS,
        TestChannelImplementationsChannelCacheProbe::CacheIndex::PTM,
        TestChannelImplementationsChannelCacheProbe::CacheIndex::QUASI_DISTRIBUTION,
        TestChannelImplementationsChannelCacheProbe::CacheIndex::SAMPLING_DISTRIBUTION}) {
    EXPECT_TRUE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
    EXPECT_TRUE(first.HasCachedIndex(index, 2, QuantizeDouble(0.02)));
    first.SetCachedIndex(index, 1, QuantizeDouble(0.01), false);
    first.SetCachedIndex(index, 1, QuantizeDouble(0.03), true);
    EXPECT_FALSE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
    EXPECT_TRUE(second.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
    EXPECT_FALSE(second.HasCachedIndex(index, 1, QuantizeDouble(0.03)));
    TestChannelImplementationsChannelCacheProbe copy(first);
    copy.SetCachedIndex(index, 1, QuantizeDouble(0.01), true);
    EXPECT_FALSE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
  }
  first.ClearCacheIndexes();
  EXPECT_EQ(first.SnapshotIdentity(), nullptr);
  EXPECT_FALSE(
      first.HasCachedIndex(TestChannelImplementationsChannelCacheProbe::CacheIndex::KRAUS, 1, QuantizeDouble(0.03)));
  EXPECT_TRUE(
      second.HasCachedIndex(TestChannelImplementationsChannelCacheProbe::CacheIndex::KRAUS, 1, QuantizeDouble(0.01)));
}

////////////////////////////////////////////////////////////
/// @brief Concurrent constructors share a snapshot and expose the same persisted membership.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, ReusesSnapshotAcrossConcurrentConstructors) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_concurrent");
  TestChannelImplementationsChannelCacheProbe seed;
  TestChannelImplementationsAppendChannelIndexRecord(
      GetChannelDir() / seed.GetChannelIdentifier(true) / "ptm_cache.bin", 1, 0.01);
  std::array<std::shared_ptr<TestChannelImplementationsChannelCacheProbe>, 16> probes;
  std::array<std::exception_ptr, 16> errors;
  std::array<std::size_t, 16> indices;
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  // Construction acquires the channel-index mutex, so unsequenced execution is unsafe.
  std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t index) {
    try {
      probes[index] = std::make_shared<TestChannelImplementationsChannelCacheProbe>();
    } catch (...) {
      errors[index] = std::current_exception();
    }
  });
  for (std::size_t index = 0; index < probes.size(); ++index) {
    ASSERT_FALSE(errors[index]);
    ASSERT_NE(probes[index], nullptr);
    EXPECT_EQ(probes[index]->SnapshotIdentity(), probes[0]->SnapshotIdentity());
    EXPECT_TRUE(
        probes[index]->HasCachedIndex(
            TestChannelImplementationsChannelCacheProbe::CacheIndex::PTM, 1, QuantizeDouble(0.01)));
  }
}

////////////////////////////////////////////////////////////
/// @brief Exact bytes detect same-size, same-timestamp replacements, appends, and deletion while live snapshots stay
/// stable.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, DetectsContentChangesWithoutRelyingOnTimestamps) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_freshness");
  TestChannelImplementationsChannelCacheProbe seed;
  const auto path = GetChannelDir() / seed.GetChannelIdentifier(true) / "quasi_dist_cache.bin";
  TestChannelImplementationsAppendChannelIndexRecord(path, 1, 0.01);
  TestChannelImplementationsChannelCacheProbe original;
  const auto timestamp = std::filesystem::last_write_time(path);
  const auto size = std::filesystem::file_size(path);
  std::filesystem::remove(path);
  TestChannelImplementationsAppendChannelIndexRecord(path, 1, 0.02);
  std::filesystem::last_write_time(path, timestamp);
  ASSERT_EQ(std::filesystem::file_size(path), size);
  TestChannelImplementationsChannelCacheProbe replacement;
  EXPECT_NE(original.SnapshotIdentity(), replacement.SnapshotIdentity());
  const auto index = TestChannelImplementationsChannelCacheProbe::CacheIndex::QUASI_DISTRIBUTION;
  EXPECT_TRUE(original.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
  EXPECT_FALSE(replacement.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
  EXPECT_TRUE(replacement.HasCachedIndex(index, 1, QuantizeDouble(0.02)));
  TestChannelImplementationsAppendChannelIndexRecord(path, 1, 0.03);
  TestChannelImplementationsChannelCacheProbe appended;
  EXPECT_TRUE(appended.HasCachedIndex(index, 1, QuantizeDouble(0.03)));
  std::filesystem::remove(path);
  TestChannelImplementationsChannelCacheProbe deleted;
  EXPECT_FALSE(deleted.HasCachedIndex(index, 1, QuantizeDouble(0.02)));
  EXPECT_TRUE(appended.HasCachedIndex(index, 1, QuantizeDouble(0.02)));
}

////////////////////////////////////////////////////////////
/// @brief Persisted duplicate strengths retain last-record wins; local unsaved strengths and ordinary writes remain
/// visible correctly.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, PreservesStrengthPrecedenceAndWrites) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_strengths");
  TestChannelImplementationsChannelCacheProbe seed;
  const auto path = GetChannelDir() / seed.GetChannelIdentifier(true) / "channel_strength_cache.bin";
  TestChannelImplementationsAppendChannelIndexRecord(path, 1, 0.02, 0.1);
  TestChannelImplementationsAppendChannelIndexRecord(path, 1, 0.02, 0.2);
  TestChannelImplementationsChannelCacheProbe first;
  TestChannelImplementationsChannelCacheProbe second;
  EXPECT_DOUBLE_EQ(first.GetStrength(0.02, 1), 0.2);
  first.SetLocalStrength(0.02, 0.3);
  EXPECT_DOUBLE_EQ(first.GetStrength(0.02, 1), 0.3);
  EXPECT_DOUBLE_EQ(second.GetStrength(0.02, 1), 0.2);
  const double computed = first.GetStrength(0.01, 1);
  TestChannelImplementationsChannelCacheProbe afterWrite;
  EXPECT_NE(first.SnapshotIdentity(), afterWrite.SnapshotIdentity());
  EXPECT_DOUBLE_EQ(afterWrite.GetStrength(0.01, 1), computed);
  EXPECT_DOUBLE_EQ(afterWrite.GetStrength(0.02, 1), 0.2);
  first.ClearCacheIndexes();
  EXPECT_EQ(first.SnapshotIdentity(), nullptr);
}

////////////////////////////////////////////////////////////
/// @brief A new strength is appended to the strength log as one whole record, and a record that cannot be appended
///        throws an error naming the log.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, StrengthLogAppendsWholeRecordsAndReportsWriteFailures) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_strength_failure");
  TestChannelImplementationsChannelCacheProbe probe;
  const auto path = GetChannelDir() / probe.GetChannelIdentifier(true) / "channel_strength_cache.bin";
  probe.GetStrength(0.01, 1);
  constexpr std::uintmax_t recordBytes = sizeof(std::uint64_t) + 2 * sizeof(double);
  EXPECT_EQ(std::filesystem::file_size(path), recordBytes);
  std::filesystem::remove(path);
  // A folder at the log path makes the append fail to open.
  std::filesystem::create_directories(path);
  try {
    probe.GetStrength(0.02, 1);
    ADD_FAILURE() << "Appending to an unwritable strength log must throw.";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(path.string()), std::string::npos) << error.what();
  }
  std::filesystem::remove(path);
}

////////////////////////////////////////////////////////////
/// @brief A persisted index with a missing payload regenerates the distribution and restores local availability.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, RegeneratesMissingIndexedPayload) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_payload_recovery");
  TestChannelImplementationsChannelCacheProbe seed;
  const auto directory = GetChannelDir() / seed.GetChannelIdentifier(true);
  TestChannelImplementationsAppendChannelIndexRecord(directory / "quasi_dist_cache.bin", 1, 0.01);
  TestChannelImplementationsChannelCacheProbe first;
  TestChannelImplementationsChannelCacheProbe second;
  const auto snapshot = first.SnapshotIdentity();
  const auto index = TestChannelImplementationsChannelCacheProbe::CacheIndex::QUASI_DISTRIBUTION;
  ASSERT_EQ(snapshot, second.SnapshotIdentity());
  ASSERT_TRUE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
  const auto distribution = first.GetQuasiDistribution(0.01, 1);
  ASSERT_FALSE(distribution.empty());
  double total = 0.0;
  for (const auto& [label, probability] : distribution) {
    (void)label;
    EXPECT_GE(probability, 0.0);
    total += probability;
  }
  EXPECT_NEAR(total, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
  EXPECT_TRUE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
  EXPECT_EQ(first.SnapshotIdentity(), snapshot);
  EXPECT_EQ(second.GetQuasiDistribution(0.01, 1), distribution);
  EXPECT_TRUE(
      std::filesystem::exists(
          directory / "QuasiDistributions" / ("1q_" + std::to_string(QuantizeDouble(0.01)) + ".bin")));
}

////////////////////////////////////////////////////////////
/// @brief Switching roots prevents reuse across directories, even when both index files have identical bytes.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, SeparatesResourceRoots) {
  TestChannelImplementationsScopedResourcesPath outer(GetTestResourcesPath() / "shared_channel_root_a");
  TestChannelImplementationsChannelCacheProbe seed;
  TestChannelImplementationsAppendChannelIndexRecord(
      GetChannelDir() / seed.GetChannelIdentifier(true) / "ptm_cache.bin", 1, 0.01);
  TestChannelImplementationsChannelCacheProbe first;
  {
    TestChannelImplementationsScopedResourcesPath inner(GetTestResourcesPath() / "shared_channel_root_b");
    TestChannelImplementationsChannelCacheProbe otherSeed;
    TestChannelImplementationsAppendChannelIndexRecord(
        GetChannelDir() / otherSeed.GetChannelIdentifier(true) / "ptm_cache.bin", 1, 0.01);
    TestChannelImplementationsChannelCacheProbe second;
    EXPECT_NE(first.SnapshotIdentity(), second.SnapshotIdentity());
    EXPECT_TRUE(
        second.HasCachedIndex(TestChannelImplementationsChannelCacheProbe::CacheIndex::PTM, 1, QuantizeDouble(0.01)));
  }
  EXPECT_TRUE(
      first.HasCachedIndex(TestChannelImplementationsChannelCacheProbe::CacheIndex::PTM, 1, QuantizeDouble(0.01)));
}

////////////////////////////////////////////////////////////
/// @brief A membership index and a strength log that end in a partial record are deleted and read as empty without
/// an exception, the damaged entries are not published, and the empty snapshot is shared.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, DeletesIndexesWithIncompleteRecords) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_truncation");
  TestChannelImplementationsChannelCacheProbe seed;
  const auto directory = GetChannelDir() / seed.GetChannelIdentifier(true);
  TestChannelImplementationsAppendChannelIndexRecord(directory / "kraus_cache.bin", 1, 0.01);
  {
    std::ofstream file(directory / "kraus_cache.bin", std::ios::binary | std::ios::app);
    file.put('x');
  }
  TestChannelImplementationsChannelCacheProbe membership;
  EXPECT_FALSE(membership.HasCachedIndex(
      TestChannelImplementationsChannelCacheProbe::CacheIndex::KRAUS, 1, QuantizeDouble(0.01)));
  EXPECT_FALSE(std::filesystem::exists(directory / "kraus_cache.bin"));
  TestChannelImplementationsAppendChannelIndexRecord(directory / "channel_strength_cache.bin", 1, 0.01);
  std::unique_ptr<TestChannelImplementationsChannelCacheProbe> recovered;
  ASSERT_NO_THROW(recovered = std::make_unique<TestChannelImplementationsChannelCacheProbe>());
  EXPECT_FALSE(std::filesystem::exists(directory / "channel_strength_cache.bin"));
  EXPECT_EQ(membership.SnapshotIdentity(), recovered->SnapshotIdentity());
}

////////////////////////////////////////////////////////////
/// @brief Recovers a ratio channel's conditional nonidentity ratios from its direct quasi-distribution.
///
/// Divides each nonzero nonidentity coefficient by the nonidentity weight @f$1-p_I@f$ at a fixed infidelity.
///
/// @param channel Channel whose quasi-distribution is read.
/// @param numQubits Channel arity.
/// @return Labels mapped to conditional ratios, ordered by label.
////////////////////////////////////////////////////////////
static std::map<std::string, double> TestChannelImplementationsConditionalRatios(
    const ChannelBase& channel,
    std::size_t numQubits) {
  constexpr double probeInfidelity = 1e-3;
  const auto distribution = channel.GetQuasiDistribution(probeInfidelity, numQubits);
  const double nonidentityWeight = 1.0 - distribution.at("I");
  std::map<std::string, double> ratios;
  for (const auto& [label, coefficient] : distribution) {
    if (label != "I" && coefficient != 0.0) {
      ratios.emplace(label, coefficient / nonidentityWeight);
    }
  }
  return ratios;
}

////////////////////////////////////////////////////////////
/// @brief Overwrites a host-binary distribution fixture using a size_t count, sized labels, and double weights.
///
/// @param filePath Fixture file path.
/// @param distribution Operation labels mapped to signed weights.
////////////////////////////////////////////////////////////
static void TestChannelImplementationsWriteDistributionFile(
    const std::filesystem::path& filePath,
    const std::unordered_map<std::string, double>& distribution) {
  std::ofstream file(filePath, std::ios::binary | std::ios::trunc);
  const std::size_t mapSize = distribution.size();
  file.write(reinterpret_cast<const char*>(&mapSize), sizeof(mapSize));
  for (const auto& [label, weight] : distribution) {
    const std::size_t labelSize = label.size();
    file.write(reinterpret_cast<const char*>(&labelSize), sizeof(labelSize));
    file.write(label.data(), static_cast<std::streamsize>(labelSize));
    file.write(reinterpret_cast<const char*>(&weight), sizeof(weight));
  }
}

////////////////////////////////////////////////////////////
/// @struct TestChannelImplementationsRatioSummary
/// @brief Sign counts and signed/negative mass of a coefficient map.
////////////////////////////////////////////////////////////
struct TestChannelImplementationsRatioSummary {
    ////////////////////////////////////////////////////////////
    /// @brief Number of strictly negative coefficients.
    ////////////////////////////////////////////////////////////
    int negativeCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Number of strictly positive coefficients.
    ////////////////////////////////////////////////////////////
    int positiveCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Signed sum of the coefficients.
    ////////////////////////////////////////////////////////////
    double sum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sum of absolute values of negative coefficients.
    ////////////////////////////////////////////////////////////
    double negativeMass = 0.0;
};

////////////////////////////////////////////////////////////
/// @brief Accumulates signed mass and counts of positive and negative coefficients.
///
/// @param ratios Operation labels mapped to signed coefficients.
/// @return Coefficient sum, positive/negative counts, and absolute negative mass.
////////////////////////////////////////////////////////////
static TestChannelImplementationsRatioSummary TestChannelImplementationsSummarizeRatios(
    const std::map<std::string, double>& ratios) {
  TestChannelImplementationsRatioSummary summary;
  for (const auto& [_, value] : ratios) {
    summary.sum += value;
    if (value < 0.0) {
      summary.negativeCount++;
      summary.negativeMass += std::abs(value);
    } else if (value > 0.0) {
      summary.positiveCount++;
    }
  }
  return summary;
}

////////////////////////////////////////////////////////////
/// @brief Generates a fixed-ratio channel in an isolated resource directory and recovers its ratios.
///
/// @param channelArgs Parameterized channel arguments.
/// @param resourcesPath Isolated resource directory used by the fixture.
/// @return Generated nonidentity coefficient map.
////////////////////////////////////////////////////////////
static std::map<std::string, double> TestChannelImplementationsGenerateFreshFixedRatios(
    const std::string& channelArgs,
    const std::filesystem::path& resourcesPath) {
  TestChannelImplementationsScopedResourcesPath scopedResources(resourcesPath);
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 3};
  const NonunitaryWithFixedRatios channel(channelArgs, noiseRange);
  return TestChannelImplementationsConditionalRatios(channel, 1);
}

////////////////////////////////////////////////////////////
/// @class TestChannelImplementationsStableDistributionConstructionProbe
/// @brief Counted I/X channel exposing direct stable-region construction for cache tests.
////////////////////////////////////////////////////////////
class TestChannelImplementationsStableDistributionConstructionProbe : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a counted one-qubit channel for stable-region cache tests.
    ////////////////////////////////////////////////////////////
    TestChannelImplementationsStableDistributionConstructionProbe()
        : ChannelBase("StableDistributionConstructionProbe", {1e-8, 1e-1, 33}) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies this probe through its base-class ownership interface.
    ///
    /// @return Independent heap-allocated copy of the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override {
      return std::make_unique<TestChannelImplementationsStableDistributionConstructionProbe>(*this);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Counts a generation call and constructs a one-qubit I/X mixture.
    ///
    /// @param channelStrength Channel's internal strength parameter.
    /// @param numQubits Number of qubits in the test register.
    /// @return Identity and X Kraus matrices.
    /// @throws std::invalid_argument If @p numQubits is not one.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override {
      if (numQubits != 1) {
        throw std::invalid_argument("StableDistributionConstructionProbe supports one qubit.");
      }
      ++generationCount;
      return {std::sqrt(1.0 - channelStrength) * I, std::sqrt(channelStrength) * X};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Uses the target infidelity directly as this probe's one-qubit channel strength.
    ///
    /// @param targetInfidelity Target channel infidelity.
    /// @param numQubits Number of qubits in the test register.
    /// @return Unchanged target; rejects other arities.
    /// @throws std::invalid_argument If @p numQubits is not one.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const override {
      if (numQubits != 1) {
        throw std::invalid_argument("StableDistributionConstructionProbe supports one qubit.");
      }
      return targetInfidelity;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Calls the base stable-region constructor for this one-qubit probe.
    ///
    /// @return Constructed stable distribution regions.
    ////////////////////////////////////////////////////////////
    std::vector<StableChannelDistributionRegion> ConstructStableRegions() const {
      return ConstructStableChannelDistributionRegions(1);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Resets the probe's Kraus-generation call counter.
    ////////////////////////////////////////////////////////////
    void ResetGenerationCount() const {
      generationCount = 0;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads the probe's Kraus-generation call counter.
    ///
    /// @return Number of generation calls since the last reset.
    ////////////////////////////////////////////////////////////
    std::size_t GenerationCount() const {
      return generationCount;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Number of Kraus-generation calls made by the probe.
    ////////////////////////////////////////////////////////////
    mutable std::size_t generationCount = 0;
};

////////////////////////////////////////////////////////////
/// @struct TestChannelImplementationsStableRegionRecord
/// @brief One region of a stable-region cache file, in the layout SaveStableChannelDistributionRegionsToFile() writes.
////////////////////////////////////////////////////////////
struct TestChannelImplementationsStableRegionRecord {
    ////////////////////////////////////////////////////////////
    /// @brief Lowest infidelity lane the region covers.
    ////////////////////////////////////////////////////////////
    std::int64_t minimumLane = 0;

    ////////////////////////////////////////////////////////////
    /// @brief First infidelity lane above the region.
    ////////////////////////////////////////////////////////////
    std::int64_t maximumLaneExclusive = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Infidelity lane of the region's reference distribution.
    ////////////////////////////////////////////////////////////
    std::int64_t referenceLane = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Reference-distribution labels and coefficients in file order.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::string, double>> entries;
};

////////////////////////////////////////////////////////////
/// @brief Reads a stable-region cache file without validating its contents.
///
/// @param path Stable-region cache file.
/// @return The file's regions in file order.
/// @throws std::runtime_error If the file cannot be read or does not follow the layout.
////////////////////////////////////////////////////////////
static std::vector<TestChannelImplementationsStableRegionRecord> TestChannelImplementationsReadStableRegionFile(
    const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const auto Read = [&file](auto& value) {
    if (!file.read(reinterpret_cast<char*>(&value), sizeof(value))) {
      throw std::runtime_error("TestChannelImplementationsReadStableRegionFile: truncated file.");
    }
  };
  std::uint64_t regionCount = 0;
  Read(regionCount);
  std::vector<TestChannelImplementationsStableRegionRecord> records(regionCount);
  for (auto& record : records) {
    std::uint64_t entryCount = 0;
    Read(record.minimumLane);
    Read(record.maximumLaneExclusive);
    Read(record.referenceLane);
    Read(entryCount);
    for (std::uint64_t entry = 0; entry < entryCount; ++entry) {
      std::uint64_t labelLength = 0;
      Read(labelLength);
      std::string label(labelLength, ' ');
      if (!file.read(label.data(), static_cast<std::streamsize>(labelLength))) {
        throw std::runtime_error("TestChannelImplementationsReadStableRegionFile: truncated label.");
      }
      double coefficient = 0.0;
      Read(coefficient);
      record.entries.emplace_back(std::move(label), coefficient);
    }
  }
  if (file.peek() != std::ifstream::traits_type::eof()) {
    throw std::runtime_error("TestChannelImplementationsReadStableRegionFile: trailing data.");
  }
  return records;
}

////////////////////////////////////////////////////////////
/// @brief Overwrites a stable-region cache file with @p records in the layout the channel cache writes.
///
/// @param path Stable-region cache file.
/// @param records Regions to write in order.
/// @throws std::runtime_error If the file cannot be written.
////////////////////////////////////////////////////////////
static void TestChannelImplementationsWriteStableRegionFile(
    const std::filesystem::path& path,
    const std::vector<TestChannelImplementationsStableRegionRecord>& records) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  const auto Write = [&file](const auto& value) { file.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
  Write(static_cast<std::uint64_t>(records.size()));
  for (const auto& record : records) {
    Write(record.minimumLane);
    Write(record.maximumLaneExclusive);
    Write(record.referenceLane);
    Write(static_cast<std::uint64_t>(record.entries.size()));
    for (const auto& [label, coefficient] : record.entries) {
      Write(static_cast<std::uint64_t>(label.size()));
      file.write(label.data(), static_cast<std::streamsize>(label.size()));
      Write(coefficient);
    }
  }
  if (!file) {
    throw std::runtime_error("TestChannelImplementationsWriteStableRegionFile: unable to write " + path.string());
  }
}

////////////////////////////////////////////////////////////
/// @brief Reads a whole file as bytes.
///
/// @param path File to read.
/// @return The file's bytes, or an empty string when it cannot be opened.
////////////////////////////////////////////////////////////
static std::string TestChannelImplementationsReadFileBytes(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

////////////////////////////////////////////////////////////
/// @class TestChannelImplementationsStableRegionLoadProbe
/// @brief Exposes a channel type's stable-region file loader, so tests can check which validation a damaged file
///        reaches.
///
/// @tparam ChannelType Channel implementation constructed from an argument string and a noise range.
////////////////////////////////////////////////////////////
template <typename ChannelType>
class TestChannelImplementationsStableRegionLoadProbe : public ChannelType {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs the channel under the active test resource root.
    ///
    /// @param channelArgs Arguments inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    TestChannelImplementationsStableRegionLoadProbe(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange)
        : ChannelType(channelArgs, noiseRange) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the stable-region file loader.
    ///
    /// @copydetails ChannelBase::LoadStableChannelDistributionRegionsFromFile
    ////////////////////////////////////////////////////////////
    using ChannelBase::LoadStableChannelDistributionRegionsFromFile;
};

////////////////////////////////////////////////////////////
/// @class ChannelImplementationsTest
/// @brief Test fixture for channel implementation tests
///
/// This fixture provides a controlled testing environment with:
/// - Standardized test parameters and ranges
/// - Helper functions for channel validation
/// Channel caches persist under the configured resource root. A random channel's
/// identifier, including its index, determines the generated channel. Standalone
/// tests use TestChannelImplementationsScopedResourcesPath when they need freshly generated caches.
////////////////////////////////////////////////////////////
class ChannelImplementationsTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testNoiseRange = {0.001, 0.1, 10};

      CreateTestChannels();
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates standardized test channels for validation
    ///
    /// This method generates various test channels including:
    /// - Depolarizing channels with different parameter configurations
    /// - Amplitude damping channels
    /// - Unitary channels with different rotation axes
    /// - Nonunitary channels with different parameters
    ////////////////////////////////////////////////////////////
    void CreateTestChannels() {
      balancedDepolarizing = std::make_unique<Depolarizing>("X:1|Y:1|Z:1", testNoiseRange);
      unbalancedDepolarizing = std::make_unique<Depolarizing>("X:2|Y:1|Z:1", testNoiseRange);
      xOnlyDepolarizing = std::make_unique<Depolarizing>("X:1", testNoiseRange);
      yOnlyDepolarizing = std::make_unique<Depolarizing>("Y:1", testNoiseRange);
      zOnlyDepolarizing = std::make_unique<Depolarizing>("Z:1", testNoiseRange);
      defaultDepolarizing = std::make_unique<Depolarizing>("", testNoiseRange);

      amplitudeDamping = std::make_unique<AmplitudeDamping>("", testNoiseRange);

      xRotation = std::make_unique<Unitary>("X", testNoiseRange);
      yRotation = std::make_unique<Unitary>("Y", testNoiseRange);
      zRotation = std::make_unique<Unitary>("Z", testNoiseRange);

      nonunitary2 = std::make_unique<Nonunitary>("2|0", testNoiseRange);
      nonunitary5 = std::make_unique<Nonunitary>("5|1", testNoiseRange);

      fixedRatios10 = std::make_unique<NonunitaryWithFixedRatios>("10|0", testNoiseRange);
      fixedRatios3 = std::make_unique<NonunitaryWithFixedRatios>("3|1", testNoiseRange);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Equal X/Y/Z depolarizing-channel fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Depolarizing> balancedDepolarizing;

    ////////////////////////////////////////////////////////////
    /// @brief Unequal X/Y/Z depolarizing-channel fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Depolarizing> unbalancedDepolarizing;

    ////////////////////////////////////////////////////////////
    /// @brief X-only depolarizing fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Depolarizing> xOnlyDepolarizing;

    ////////////////////////////////////////////////////////////
    /// @brief Y-only depolarizing fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Depolarizing> yOnlyDepolarizing;

    ////////////////////////////////////////////////////////////
    /// @brief Z-only depolarizing fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Depolarizing> zOnlyDepolarizing;

    ////////////////////////////////////////////////////////////
    /// @brief Depolarizing fixture using default arguments.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Depolarizing> defaultDepolarizing;

    ////////////////////////////////////////////////////////////
    /// @brief Amplitude-damping fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<AmplitudeDamping> amplitudeDamping;

    ////////////////////////////////////////////////////////////
    /// @brief Unitary X-rotation fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Unitary> xRotation;

    ////////////////////////////////////////////////////////////
    /// @brief Unitary Y-rotation fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Unitary> yRotation;

    ////////////////////////////////////////////////////////////
    /// @brief Unitary Z-rotation fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Unitary> zRotation;

    ////////////////////////////////////////////////////////////
    /// @brief Random nonunitary fixture configured with two terms.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Nonunitary> nonunitary2;

    ////////////////////////////////////////////////////////////
    /// @brief Random nonunitary fixture configured with five terms.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<Nonunitary> nonunitary5;

    ////////////////////////////////////////////////////////////
    /// @brief Fixed-ratio nonunitary fixture configured with three terms.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<NonunitaryWithFixedRatios> fixedRatios3;

    ////////////////////////////////////////////////////////////
    /// @brief Fixed-ratio nonunitary fixture configured with ten terms.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<NonunitaryWithFixedRatios> fixedRatios10;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum physical metric, maximum physical metric, and grid resolution.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, std::size_t> testNoiseRange;

    ////////////////////////////////////////////////////////////
    /// @brief Compares matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(
        const Eigen::MatrixXcd& A,
        const Eigen::MatrixXcd& B,
        double tolerance = CHANNEL_TEST_MATRIX_TOLERANCE) {
      return A.isApprox(B, tolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compares matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(
        const Eigen::MatrixXd& A,
        const Eigen::MatrixXd& B,
        double tolerance = CHANNEL_TEST_MATRIX_TOLERANCE) {
      return A.isApprox(B, tolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compares equally sized ordered Kraus lists using Eigen's isApprox tolerance.
    ///
    /// @param A First ordered Kraus list.
    /// @param B Second ordered Kraus list.
    /// @param tolerance Comparison tolerance.
    /// @return True when list sizes and every corresponding matrix match.
    ////////////////////////////////////////////////////////////
    bool KrausOperatorsApproximatelyEqual(
        const std::vector<Eigen::MatrixXcd>& A,
        const std::vector<Eigen::MatrixXcd>& B,
        double tolerance = CHANNEL_TEST_MATRIX_TOLERANCE) {
      if (A.size() != B.size()) {
        return false;
      }
      for (std::size_t i = 0; i < A.size(); ++i) {
        if (!A[i].isApprox(B[i], tolerance)) {
          return false;
        }
      }
      return true;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Computes @f$\sum_i K_i^\dagger K_i@f$ for a Kraus list (identity for trace-preserving maps).
    ///
    /// @param krausOperators Kraus operators whose conjugate products are summed.
    /// @return Matrix sum @f$\sum_i K_i^\dagger K_i@f$; empty matrix for an empty input list.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXcd SumKrausConjugateProducts(const std::vector<Eigen::MatrixXcd>& krausOperators) const {
      if (krausOperators.empty()) {
        return Eigen::MatrixXcd();
      }
      const int dim = krausOperators[0].rows();
      Eigen::MatrixXcd sum = Eigen::MatrixXcd::Zero(dim, dim);
      for (const auto& K : krausOperators) {
        sum += K.adjoint() * K;
      }
      return sum;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Verifies completely positive and trace-preserving (CPTP) trace-preservation completeness
    ///        @f$\sum_i K_i^\dagger K_i = I@f$.
    ///
    /// @param krausOperators Kraus operators checked for trace preservation.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Eigen isApprox comparison tolerance.
    ////////////////////////////////////////////////////////////
    void ExpectKrausCompletenessIdentity(
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        const std::string& contextLabel,
        double tolerance) const {
      ASSERT_FALSE(krausOperators.empty()) << contextLabel << ": Kraus list is empty";
      const int dim = krausOperators[0].rows();
      const Eigen::MatrixXcd id = Eigen::MatrixXcd::Identity(dim, dim);
      const Eigen::MatrixXcd sum = SumKrausConjugateProducts(krausOperators);
      EXPECT_TRUE(sum.isApprox(id, tolerance))
          << contextLabel
          << ": expected sum_i K_i^dag K_i = I_dim, ||sum - I||_max = " << (sum - id).cwiseAbs().maxCoeff();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Verifies the codebase PTM convention for trace-preserving maps: row 0 is \(e_0^T\) (identity Pauli
    /// coefficient preserved).
    ///
    /// @param channelPtm Pauli transfer matrix checked for the trace-preserving first-row convention.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Eigen isApprox row-comparison tolerance.
    ////////////////////////////////////////////////////////////
    void ExpectTracePreservingPtmFirstRow(
        const Eigen::MatrixXd& channelPtm,
        const std::string& contextLabel,
        double tolerance) const {
      Eigen::RowVectorXd expected = Eigen::RowVectorXd::Zero(channelPtm.cols());
      expected(0) = 1.0;
      EXPECT_TRUE(channelPtm.row(0).isApprox(expected, tolerance))
          << contextLabel
          << ": a trace-preserving map's PTM first row should be [1,0,...,0]; row0 = " << channelPtm.row(0);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Verifies `GetPauliTransferMatrix` matches `ComputePauliTransferMatrix` on the same Kraus list.
    ///
    /// @param channelPtm PTM returned by the channel implementation.
    /// @param krausOperators Kraus operators used to recompute the reference PTM.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Eigen isApprox comparison tolerance.
    ////////////////////////////////////////////////////////////
    void ExpectPtmConsistentWithKraus(
        const Eigen::MatrixXd& channelPtm,
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        const std::string& contextLabel,
        double tolerance) const {
      const Eigen::MatrixXd fromKraus = ComputePauliTransferMatrix(krausOperators);
      EXPECT_TRUE(channelPtm.isApprox(fromKraus, tolerance))
          << contextLabel << ": PTM must match ComputePauliTransferMatrix(Kraus); max |diff| = "
          << (channelPtm - fromKraus).cwiseAbs().maxCoeff();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Runs completeness, trace-preserving (TP) first row, and PTM–Kraus consistency for one channel /
    ///        qubit count.
    ///
    /// @param channel Channel implementation queried for Kraus operators and PTMs.
    /// @param caseLabel Label included in assertion output.
    /// @param channelInfidelity Channel infidelity passed to the channel.
    /// @param numQubits Channel arity passed to the channel.
    /// @param krausTol Tolerance for Kraus trace-preservation checks.
    /// @param ptmTol Tolerance for PTM first-row checks.
    /// @param matchTol Tolerance for PTM-vs-Kraus consistency checks.
    ////////////////////////////////////////////////////////////
    void ExpectValidKrausAndPtmRepresentations(
        ChannelBase& channel,
        const std::string& caseLabel,
        double channelInfidelity,
        int numQubits,
        double krausTol,
        double ptmTol,
        double matchTol) const {
      const std::string prefix = caseLabel + " nQ=" + std::to_string(numQubits);
      const auto kraus = channel.GetKrausOperators(channelInfidelity, numQubits);
      const auto ptm = channel.GetPauliTransferMatrix(channelInfidelity, numQubits);

      ASSERT_EQ(ptm.rows(), ptm.cols());
      ASSERT_EQ(ptm.rows(), (1LL << (2 * numQubits)));
      for (const auto& K : kraus) {
        ASSERT_EQ(K.rows(), 1 << numQubits);
        ASSERT_EQ(K.cols(), 1 << numQubits);
      }

      ExpectKrausCompletenessIdentity(kraus, prefix, krausTol);
      ExpectTracePreservingPtmFirstRow(ptm, prefix, ptmTol);
      ExpectPtmConsistentWithKraus(ptm, kraus, prefix, matchTol);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reference single-qubit amplitude-damping Kraus operators at strength @p gamma.
    ///
    /// @param gamma Damping probability in `[0, 1]`.
    /// @return Reference Kraus operators for one-qubit amplitude damping.
    /// @throws std::invalid_argument If @p gamma lies outside [0, 1].
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceSingleQubitAmplitudeDampingKraus(double gamma) const {
      if (gamma < 0.0 || gamma > 1.0) {
        throw std::invalid_argument("BuildReferenceSingleQubitAmplitudeDampingKraus: gamma must be in [0, 1].");
      }
      const double noJumpExcitedAmplitude = std::sqrt(1.0 - gamma);
      const double jumpAmplitude = std::sqrt(gamma);
      const Eigen::MatrixXcd K0 = PROJ_00 + noJumpExcitedAmplitude * (I - PROJ_00);
      const Eigen::MatrixXcd K1 = jumpAmplitude * LOWER_01;
      return {K0, K1};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reference @f$E_\gamma \otimes E_{a\gamma}@f$ Kraus operators (qubit 1 then qubit 2).
    ///
    /// @param gamma Base damping probability for the first qubit.
    /// @param modifier Multiplier applied to @p gamma for the second qubit.
    /// @return Tensor-product two-qubit amplitude-damping Kraus operators.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceTensorTwoQubitAmplitudeDampingKraus(double gamma, double modifier)
        const {
      const auto firstQubitKraus = BuildReferenceSingleQubitAmplitudeDampingKraus(gamma);
      const auto secondQubitKraus = BuildReferenceSingleQubitAmplitudeDampingKraus(modifier * gamma);
      std::vector<Eigen::MatrixXcd> krausOperators;
      krausOperators.reserve(firstQubitKraus.size() * secondQubitKraus.size());
      for (const auto& firstKraus : firstQubitKraus) {
        for (const auto& secondKraus : secondQubitKraus) {
          krausOperators.emplace_back(Eigen::kroneckerProduct(firstKraus, secondKraus).eval());
        }
      }
      return krausOperators;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Returns true when two Kraus sets induce the same channel (PTM match).
    ///
    /// @param krausA First Kraus set.
    /// @param krausB Second Kraus set.
    /// @param tolerance Eigen isApprox PTM-comparison tolerance.
    /// @return True if both non-empty Kraus sets produce approximately equal PTMs.
    ////////////////////////////////////////////////////////////
    bool KrausSetsInduceSameChannel(
        const std::vector<Eigen::MatrixXcd>& krausA,
        const std::vector<Eigen::MatrixXcd>& krausB,
        double tolerance) const {
      if (krausA.empty() || krausB.empty()) {
        return false;
      }
      const Eigen::MatrixXd ptmA = ComputePauliTransferMatrix(krausA);
      const Eigen::MatrixXd ptmB = ComputePauliTransferMatrix(krausB);
      return ptmA.isApprox(ptmB, tolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reference general two-qubit amplitude-damping Kraus construction for nonnegative rates.
    ///
    /// @param gamma Base damping probability applied to each listed transition rate.
    /// @param rate01to00 Relative rate for @f$|01\rangle \to |00\rangle@f$.
    /// @param rate10to00 Relative rate for @f$|10\rangle \to |00\rangle@f$.
    /// @param rate11to10 Relative rate for @f$|11\rangle \to |10\rangle@f$.
    /// @param rate11to01 Relative rate for @f$|11\rangle \to |01\rangle@f$.
    /// @param rate11to00 Relative rate for @f$|11\rangle \to |00\rangle@f$.
    /// @return Reference Kraus operators for the configured two-qubit damping process.
    /// @throws std::invalid_argument If a transition probability from |01>, from |10> or the total from |11> exceeds
    ///         one.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(
        double gamma,
        double rate01to00,
        double rate10to00,
        double rate11to10,
        double rate11to01,
        double rate11to00) const {
      const double probability01to00 = gamma * rate01to00;
      const double probability10to00 = gamma * rate10to00;
      const double probability11to10 = gamma * rate11to10;
      const double probability11to01 = gamma * rate11to01;
      const double probability11to00 = gamma * rate11to00;
      const double probability11Total = probability11to10 + probability11to01 + probability11to00;

      if (probability01to00 > 1.0 || probability10to00 > 1.0 || probability11Total > 1.0) {
        throw std::invalid_argument(
            "BuildReferenceGeneralTwoQubitAmplitudeDampingKraus: "
            "channel strength violates CPTP bounds for the specified rates.");
      }

      std::vector<Eigen::MatrixXcd> krausOperators;
      krausOperators.reserve(6);

      krausOperators.push_back(
          PROJ_00_2Q + std::sqrt(1.0 - probability01to00) * PROJ_01_2Q +
          std::sqrt(1.0 - probability10to00) * PROJ_10_2Q + std::sqrt(1.0 - probability11Total) * PROJ_11_2Q);

      if (rate01to00 > 0.0) {
        krausOperators.push_back(std::sqrt(probability01to00) * JUMP_01_TO_00);
      }
      if (rate10to00 > 0.0) {
        krausOperators.push_back(std::sqrt(probability10to00) * JUMP_10_TO_00);
      }
      if (rate11to10 > 0.0) {
        krausOperators.push_back(std::sqrt(probability11to10) * JUMP_11_TO_10);
      }
      if (rate11to01 > 0.0) {
        krausOperators.push_back(std::sqrt(probability11to01) * JUMP_11_TO_01);
      }
      if (rate11to00 > 0.0) {
        krausOperators.push_back(std::sqrt(probability11to00) * JUMP_11_TO_00);
      }

      return krausOperators;
    }
};

////////////////////////////////////////////////////////////
/// @class ChannelImplementationsStandaloneTest
/// @brief Channel fixture variant that skips eager construction of the shared channel corpus.
////////////////////////////////////////////////////////////
class ChannelImplementationsStandaloneTest : public ChannelImplementationsTest {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared setup.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
    }
};

////////////////////////////////////////////////////////////
/// @class MixedUnitaryChannelTest
/// @brief Supplies independent pure-state and average-infidelity calculations for mixed-channel tests.
////////////////////////////////////////////////////////////
class MixedUnitaryChannelTest : public ChannelImplementationsStandaloneTest {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Calculates identity-target infidelity for one normalized pure state.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @param state Normalized pure-state amplitude vector.
    /// @return One minus the survival probability, clamped to [0, 1].
    ////////////////////////////////////////////////////////////
    double PureStateInfidelity(const std::vector<Eigen::MatrixXcd>& krausOperators, const Eigen::VectorXcd& state)
        const {
      double survivalProbability = 0.0;
      for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
        survivalProbability += std::norm((state.adjoint() * krausOperator * state)(0, 0));
      }
      return std::clamp(1.0 - survivalProbability, 0.0, 1.0);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Refines a candidate state by deterministic complex coordinate ascent.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @param state Nonzero initial amplitude vector, normalized locally before refinement.
    /// @return Largest infidelity found by the local search; global optimality is unverified.
    ////////////////////////////////////////////////////////////
    double RefinePureStateInfidelity(const std::vector<Eigen::MatrixXcd>& krausOperators, Eigen::VectorXcd state)
        const {
      state.normalize();
      double bestInfidelity = PureStateInfidelity(krausOperators, state);
      double step = 0.25;
      for (std::size_t refinement = 0; refinement < 24; ++refinement) {
        bool improved = false;
        for (Eigen::Index component = 0; component < state.size(); ++component) {
          for (const std::complex<double> direction :
               {std::complex<double>(1.0, 0.0), std::complex<double>(0.0, 1.0)}) {
            for (const double sign : {-1.0, 1.0}) {
              Eigen::VectorXcd candidate = state;
              candidate(component) += sign * step * direction;
              if (candidate.norm() <= 1e-14) {
                continue;
              }
              candidate.normalize();
              const double candidateInfidelity = PureStateInfidelity(krausOperators, candidate);
              if (candidateInfidelity > bestInfidelity) {
                state = std::move(candidate);
                bestInfidelity = candidateInfidelity;
                improved = true;
              }
            }
          }
        }
        if (!improved) {
          step *= 0.5;
        }
      }
      return bestInfidelity;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Independently searches the Bloch sphere for one-qubit worst-case (WRST) infidelity.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @return Largest infidelity found by the grid search and local refinement.
    ////////////////////////////////////////////////////////////
    double IndependentOneQubitWrst(const std::vector<Eigen::MatrixXcd>& krausOperators) const {
      double bestInfidelity = 0.0;
      Eigen::VectorXcd bestState(2);
      bestState << 1.0, 0.0;
      constexpr std::size_t polarResolution = 80;
      constexpr std::size_t azimuthalResolution = 160;
      for (std::size_t polarIndex = 0; polarIndex <= polarResolution; ++polarIndex) {
        const double polarAngle = M_PI * static_cast<double>(polarIndex) / static_cast<double>(polarResolution);
        for (std::size_t azimuthalIndex = 0; azimuthalIndex < azimuthalResolution; ++azimuthalIndex) {
          const double azimuthalAngle =
              2.0 * M_PI * static_cast<double>(azimuthalIndex) / static_cast<double>(azimuthalResolution);
          Eigen::VectorXcd state(2);
          state << std::cos(polarAngle / 2.0),
              std::exp(std::complex<double>(0.0, azimuthalAngle)) * std::sin(polarAngle / 2.0);
          const double infidelity = PureStateInfidelity(krausOperators, state);
          if (infidelity > bestInfidelity) {
            bestInfidelity = infidelity;
            bestState = state;
          }
        }
      }
      return std::max(bestInfidelity, RefinePureStateInfidelity(krausOperators, bestState));
    }

    ////////////////////////////////////////////////////////////
    /// @brief Independently performs deterministic multistart optimization for two-qubit WRST infidelity.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @return Largest infidelity found over the seeded starts and local refinements.
    ////////////////////////////////////////////////////////////
    double IndependentTwoQubitWrst(const std::vector<Eigen::MatrixXcd>& krausOperators) const {
      std::vector<Eigen::VectorXcd> starts;
      for (Eigen::Index basisIndex = 0; basisIndex < 4; ++basisIndex) {
        Eigen::VectorXcd state = Eigen::VectorXcd::Zero(4);
        state(basisIndex) = 1.0;
        starts.push_back(state);
      }

      const double inverseSqrtTwo = 1.0 / std::sqrt(2.0);
      for (const std::pair<Eigen::Index, Eigen::Index>& pair : {std::pair<Eigen::Index, Eigen::Index>{0, 3}, {1, 2}}) {
        for (const std::complex<double> phase :
             {std::complex<double>(1.0, 0.0),
              std::complex<double>(-1.0, 0.0),
              std::complex<double>(0.0, 1.0),
              std::complex<double>(0.0, -1.0)}) {
          Eigen::VectorXcd state = Eigen::VectorXcd::Zero(4);
          state(pair.first) = inverseSqrtTwo;
          state(pair.second) = phase * inverseSqrtTwo;
          starts.push_back(state);
        }
      }

      std::mt19937_64 generator(DeriveSeed("MixedUnitaryChannelTest::IndependentTwoQubitWrst"));
      for (std::size_t sample = 0; sample < 96; ++sample) {
        Eigen::VectorXcd state(4);
        for (Eigen::Index component = 0; component < state.size(); ++component) {
          const double realPart = DrawStandardNormal(generator);
          const double imaginaryPart = DrawStandardNormal(generator);
          state(component) = std::complex<double>(realPart, imaginaryPart);
        }
        state.normalize();
        starts.push_back(state);
      }

      double bestInfidelity = 0.0;
      for (const Eigen::VectorXcd& start : starts) {
        bestInfidelity = std::max(bestInfidelity, RefinePureStateInfidelity(krausOperators, start));
      }
      return bestInfidelity;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Independently evaluates exact average channel infidelity from Kraus traces.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @return Kraus-trace average infidelity, clamped to [0, 1].
    ////////////////////////////////////////////////////////////
    double IndependentAverageInfidelity(const std::vector<Eigen::MatrixXcd>& krausOperators) const {
      const double dimension = static_cast<double>(krausOperators.front().rows());
      double traceNormSum = 0.0;
      for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
        traceNormSum += std::norm(krausOperator.trace());
      }
      return std::clamp(1.0 - (dimension + traceNormSum) / (dimension * (dimension + 1.0)), 0.0, 1.0);
    }
};

////////////////////////////////////////////////////////////
/// @brief ParsePauliRatios reads balanced, unbalanced and X-only ratios and gives equal ratios for an empty string.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingParameterParsing) {
  auto balancedRatios = Depolarizing::ParsePauliRatios("X:1|Y:1|Z:1");
  EXPECT_EQ(balancedRatios["X"], 1) << "X ratio should be 1 for balanced channel";
  EXPECT_EQ(balancedRatios["Y"], 1) << "Y ratio should be 1 for balanced channel";
  EXPECT_EQ(balancedRatios["Z"], 1) << "Z ratio should be 1 for balanced channel";

  auto unbalancedRatios = Depolarizing::ParsePauliRatios("X:2|Y:1|Z:1");
  EXPECT_EQ(unbalancedRatios["X"], 2) << "X ratio should be 2 for unbalanced channel";
  EXPECT_EQ(unbalancedRatios["Y"], 1) << "Y ratio should be 1 for unbalanced channel";
  EXPECT_EQ(unbalancedRatios["Z"], 1) << "Z ratio should be 1 for unbalanced channel";

  auto xOnlyRatios = Depolarizing::ParsePauliRatios("X:1");
  EXPECT_EQ(xOnlyRatios["X"], 1) << "X ratio should be 1 for X-only channel";
  EXPECT_EQ(xOnlyRatios["Y"], 0) << "Y ratio should be 0 for X-only channel";
  EXPECT_EQ(xOnlyRatios["Z"], 0) << "Z ratio should be 0 for X-only channel";

  // Test empty parameter string (should default to balanced)
  auto defaultRatios = Depolarizing::ParsePauliRatios("");
  EXPECT_EQ(defaultRatios["X"], 1) << "X ratio should default to 1";
  EXPECT_EQ(defaultRatios["Y"], 1) << "Y ratio should default to 1";
  EXPECT_EQ(defaultRatios["Z"], 1) << "Z ratio should default to 1";
}

////////////////////////////////////////////////////////////
/// @brief NormalizeArgumentFormat sorts Pauli labels, strips whitespace and fills an empty string with equal ratios.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingArgumentNormalization) {
  auto normalized1 = Depolarizing::NormalizeArgumentFormat("X:1|Y:1|Z:1");
  EXPECT_EQ(normalized1, "X:1|Y:1|Z:1") << "Already normalized arguments should remain unchanged";

  auto normalized2 = Depolarizing::NormalizeArgumentFormat("Z:1|X:1|Y:1");
  EXPECT_EQ(normalized2, "X:1|Y:1|Z:1") << "Arguments should be normalized to standard order";

  auto normalized3 = Depolarizing::NormalizeArgumentFormat(" X:1 | Y:1 | Z:1 ");
  EXPECT_EQ(normalized3, "X:1|Y:1|Z:1") << "Whitespace should be removed";

  auto normalized4 = Depolarizing::NormalizeArgumentFormat("");
  EXPECT_EQ(normalized4, "X:1|Y:1|Z:1") << "Empty arguments should default to equal ratios";

  auto normalized5 = Depolarizing::NormalizeArgumentFormat("X:1");
  EXPECT_EQ(normalized5, "X:1") << "Single parameter should be normalized correctly";
}

////////////////////////////////////////////////////////////
/// @brief Balanced, unbalanced and X-only depolarizing Kraus operators carry the expected Pauli weights.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingKrausOperatorGeneration) {
  double testInfidelity = 0.1;
  int numQubits = 1;

  auto balancedKraus = balancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
  auto testStrength = balancedDepolarizing->GetStrength(testInfidelity, numQubits);
  EXPECT_EQ(balancedKraus.size(), 4) << "Balanced depolarizing should have 4 Kraus operators";

  EXPECT_TRUE(
      MatricesApproximatelyEqual(balancedKraus[0], std::sqrt(1 - testStrength) * I, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "First Kraus operator should be identity component";

  EXPECT_TRUE(
      MatricesApproximatelyEqual(balancedKraus[1], std::sqrt(testStrength / 3) * X, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "Second Kraus operator should be X component";
  EXPECT_TRUE(
      MatricesApproximatelyEqual(balancedKraus[2], std::sqrt(testStrength / 3) * Y, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "Third Kraus operator should be Y component";
  EXPECT_TRUE(
      MatricesApproximatelyEqual(balancedKraus[3], std::sqrt(testStrength / 3) * Z, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "Fourth Kraus operator should be Z component";

  auto unbalancedKraus = unbalancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
  testStrength = unbalancedDepolarizing->GetStrength(testInfidelity, numQubits);
  EXPECT_EQ(unbalancedKraus.size(), 4) << "Unbalanced depolarizing should have 4 Kraus operators";

  double totalWeight = 2 + 1 + 1;  // X:2, Y:1, Z:1
  EXPECT_TRUE(MatricesApproximatelyEqual(
      unbalancedKraus[1], std::sqrt(2 * testStrength / totalWeight) * X, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "X component should have correct weight for unbalanced channel";

  auto xOnlyKraus = xOnlyDepolarizing->GetKrausOperators(testInfidelity, numQubits);
  testStrength = xOnlyDepolarizing->GetStrength(testInfidelity, numQubits);
  EXPECT_EQ(xOnlyKraus.size(), 2) << "X-only depolarizing should have 2 Kraus operators";

  EXPECT_TRUE(
      MatricesApproximatelyEqual(xOnlyKraus[0], std::sqrt(1 - testStrength) * I, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "First Kraus operator should be identity component";
  EXPECT_TRUE(
      MatricesApproximatelyEqual(xOnlyKraus[1], std::sqrt(testStrength) * X, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "Second Kraus operator should be X component";
}

////////////////////////////////////////////////////////////
/// @brief Single-qubit damping gives the two standard Kraus operators and preserves trace.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingChannel) {
  double testInfidelity = 0.1;
  int numQubits = 1;

  auto krausOps = amplitudeDamping->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_EQ(krausOps.size(), 2) << "Amplitude damping should have 2 Kraus operators";

  // Check the no-jump attenuation operator, which is not proportional to identity.
  auto testStrength = amplitudeDamping->GetStrength(testInfidelity, numQubits);
  Eigen::MatrixXcd expectedE0 = (Eigen::MatrixXcd(2, 2) << 1, 0, 0, std::sqrt(1 - testStrength)).finished();
  EXPECT_TRUE(MatricesApproximatelyEqual(krausOps[0], expectedE0, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "First Kraus operator should be the no-jump component";

  Eigen::MatrixXcd expectedE1 = (Eigen::MatrixXcd(2, 2) << 0, std::sqrt(testStrength), 0, 0).finished();
  EXPECT_TRUE(MatricesApproximatelyEqual(krausOps[1], expectedE1, CHANNEL_TEST_PAULI_KRAUS_TOLERANCE))
      << "Second Kraus operator should be damping component";

  Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
  auto result = ApplyChannel(krausOps, testState);
  EXPECT_NEAR(result.trace().real(), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE) << "Amplitude damping should preserve trace";
}

////////////////////////////////////////////////////////////
/// @brief Amplitude-damping arguments normalize to their canonical text, rates are divided by their largest value,
/// and the channel identifier carries the normalized arguments.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingArgumentNormalization) {
  EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat(""), "");
  EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2"), "2");
  EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2.0"), "2");
  EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2|4|2|4|2"), "0.5|1|0.5|1|0.5");

  EXPECT_EQ(Channel::ConstructChannelIdentifier("AmplitudeDamping(2|4|2|4|2)"), "AmplitudeDamping(0.5|1|0.5|1|0.5)");
  EXPECT_EQ(Channel::ConstructChannelIdentifier("AmplitudeDamping(2)"), "AmplitudeDamping(2)");
}

////////////////////////////////////////////////////////////
/// @brief The default, tensor-modifier and general-rate amplitude-damping modes have distinct identifiers.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingDistinctChannelIdentifiers) {
  AmplitudeDamping defaultChannel("", testNoiseRange);
  AmplitudeDamping tensorChannel("2", testNoiseRange);
  AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);

  const std::string defaultId = defaultChannel.GetChannelIdentifier();
  const std::string tensorId = tensorChannel.GetChannelIdentifier();
  const std::string generalId = generalChannel.GetChannelIdentifier();

  EXPECT_EQ(defaultId, "AmplitudeDamping");
  EXPECT_EQ(tensorId, "AmplitudeDamping(2)");
  EXPECT_EQ(generalId, "AmplitudeDamping(1|1|1|1|1)");

  EXPECT_NE(defaultId, tensorId);
  EXPECT_NE(defaultId, generalId);
  EXPECT_NE(tensorId, generalId);
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit tensor modifier @f$E_\gamma \otimes E_{2\gamma}@f$ matches reference Kraus/PTM.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingTensorModifierTwoQubit) {
  const double testInfidelity = 0.05;
  const std::size_t numQubits = 2;
  const double modifier = 2.0;

  AmplitudeDamping tensorChannel("2", testNoiseRange);
  AmplitudeDamping symmetricChannel("", testNoiseRange);

  const double gamma = tensorChannel.GetStrength(testInfidelity, numQubits);
  ASSERT_GE(gamma, 0.0);
  ASSERT_LE(gamma, 1.0);
  ASSERT_LE(modifier * gamma, 1.0) << "Test requires modifier*gamma in [0,1] for reference builders";

  const auto kraus = tensorChannel.GetKrausOperators(testInfidelity, numQubits);
  const auto referenceKraus = BuildReferenceTensorTwoQubitAmplitudeDampingKraus(gamma, modifier);

  ASSERT_EQ(kraus.size(), referenceKraus.size()) << "Tensor modifier channel should have 4 Kraus operators";
  ExpectKrausCompletenessIdentity(kraus, "AmplitudeDamping tensor modifier", CHANNEL_TEST_MATRIX_TOLERANCE);
  EXPECT_TRUE(KrausSetsInduceSameChannel(kraus, referenceKraus, CHANNEL_TEST_MATRIX_TOLERANCE))
      << "Tensor-modifier Kraus should match E_gamma (x) E_{2*gamma}";

  const auto symmetricKraus = symmetricChannel.GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(KrausSetsInduceSameChannel(kraus, symmetricKraus, CHANNEL_TEST_SOLVER_TOLERANCE))
      << "Tensor modifier channel should differ from symmetric E_gamma (x) E_gamma";

  ExpectValidKrausAndPtmRepresentations(
      tensorChannel,
      "AmplitudeDamping tensor modifier",
      testInfidelity,
      numQubits,
      CHANNEL_TEST_MATRIX_TOLERANCE,
      CHANNEL_TEST_MATRIX_TOLERANCE,
      CHANNEL_TEST_MATRIX_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief For tensor-modifier amplitude damping at an average-infidelity target, the two-qubit quasi-distribution
/// sums to one and reconstructs the Pauli transfer matrix (PTM), and one stable region is saved.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, TwoQubitAmplitudeDampingTensorAverageDistributionReconstructsPtm) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimAmplitudeDampingTensorAverageDistribution");
  AmplitudeDamping channel("2", {1e-5, 1e-3, 3});
  constexpr double targetAverageInfidelity = 7.499e-4;
  const double resolvedWrstInfidelity =
      channel.ResolveChannelInfidelity(targetAverageInfidelity, 2, "ChannelInfidelity(AVG)");
  const Eigen::MatrixXd channelPTM = channel.GetPauliTransferMatrix(resolvedWrstInfidelity, 2);
  const auto distribution = channel.GetQuasiDistribution(resolvedWrstInfidelity, 2);
  const auto& stabilizerPTMs = GetStabilizerChannelPTMs(2);

  Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(16, 16);
  double weightSum = 0.0;
  for (const auto& [label, weight] : distribution) {
    ASSERT_TRUE(stabilizerPTMs.contains(label));
    reconstructedPTM += weight * stabilizerPTMs.at(label);
    weightSum += weight;
  }

  EXPECT_NEAR(weightSum, 1.0, CHANNEL_TEST_SOLVER_TOLERANCE);
  EXPECT_TRUE(channelPTM.isApprox(reconstructedPTM, CHANNEL_TEST_SOLVER_TOLERANCE));

  const std::filesystem::path stableCachePath =
      GetChannelDir() / channel.GetChannelIdentifier(true) / "StableDistributionRegions" / "2q.bin";
  ASSERT_TRUE(std::filesystem::exists(stableCachePath));

  const auto& stableRegions = channel.GetStableChannelDistributionRegions(2);
  ASSERT_EQ(stableRegions.size(), 1u);
  for (const double infidelity : {1e-5, 1e-3}) {
    const std::int64_t lane = QuantizeDouble(infidelity);
    const auto regionIt =
        std::find_if(stableRegions.begin(), stableRegions.end(), [lane](const StableChannelDistributionRegion& region) {
          return lane >= region.minimumChannelInfidelityLane && lane < region.maximumChannelInfidelityLaneExclusive;
        });
    ASSERT_NE(regionIt, stableRegions.end());
    const auto distribution = channel.GetQuasiDistribution(infidelity, 2);
    ASSERT_EQ(distribution.size(), regionIt->referenceDistribution.size());
    Eigen::MatrixXd targetReconstructedPTM = Eigen::MatrixXd::Zero(16, 16);
    double targetWeightSum = 0.0;
    for (const auto& [label, weight] : distribution) {
      EXPECT_TRUE(regionIt->referenceDistribution.contains(label));
      EXPECT_TRUE(std::isfinite(weight));
      targetReconstructedPTM += weight * stabilizerPTMs.at(label);
      targetWeightSum += weight;
    }
    EXPECT_NEAR(targetWeightSum, 1.0, CHANNEL_TEST_SOLVER_TOLERANCE);
    EXPECT_TRUE(
        channel.GetPauliTransferMatrix(infidelity, 2).isApprox(targetReconstructedPTM, CHANNEL_TEST_SOLVER_TOLERANCE));
  }

  AmplitudeDamping freshChannel("2", {1e-5, 1e-3, 3});
  EXPECT_EQ(freshChannel.GetQuasiDistribution(1e-3, 2), channel.GetQuasiDistribution(1e-3, 2));
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit unequal-ratio depolarizing weights each Pauli by the product of its single-qubit probabilities.
///
/// Uses isolated resources so every distribution is built fresh. At weak, moderate, and strong noise, checks that
/// all 16 two-qubit Paulis are present, that each weight is the product of the single-qubit probabilities, that the
/// weights reconstruct the channel PTM, and that the sampling distribution equals the quasi-distribution.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, TwoQubitBiasedDepolarizingUsesProductDistribution) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimBiasedDepolarizingProductDistribution");
  Depolarizing channel("X:1|Y:1|Z:20", {1e-5, 1e-1, 3});
  const auto pauliBasis = GetOrderedPauliBasis(2);

  for (const double targetAverageInfidelity : {1e-5, 1e-3, 1e-1}) {
    const double infidelity = channel.ResolveChannelInfidelity(targetAverageInfidelity, 2, "ChannelInfidelity(AVG)");
    const double strength = channel.GetStrength(infidelity, 2);
    const std::unordered_map<char, double> singleQubitProbabilities = {
        {'I', 1.0 - strength}, {'X', strength / 22.0}, {'Y', strength / 22.0}, {'Z', 20.0 * strength / 22.0}};
    const auto distribution = channel.GetQuasiDistribution(infidelity, 2);
    const auto samplingDistribution = channel.GetSamplingDistribution(infidelity, 2, 0.0);
    ASSERT_EQ(distribution.size(), pauliBasis.size());

    Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(16, 16);
    for (const auto& [label, pauliOperator] : pauliBasis) {
      ASSERT_TRUE(distribution.contains(label)) << label;
      const char firstPauli = ((label == "I") ? 'I' : label.front());
      const char secondPauli = ((label == "I") ? 'I' : label.back());
      const double expected = singleQubitProbabilities.at(firstPauli) * singleQubitProbabilities.at(secondPauli);
      EXPECT_NEAR(distribution.at(label), expected, CHANNEL_TEST_EXACT_TOLERANCE * expected) << label;
      ASSERT_TRUE(samplingDistribution.contains(label)) << label;
      EXPECT_NEAR(samplingDistribution.at(label), distribution.at(label), CHANNEL_TEST_EXACT_TOLERANCE * expected)
          << label;
      reconstructedPTM += distribution.at(label) * ComputePauliTransferMatrix({pauliOperator});
    }
    EXPECT_TRUE(channel.GetPauliTransferMatrix(infidelity, 2).isApprox(reconstructedPTM, CHANNEL_TEST_MATRIX_TOLERANCE))
        << "target " << targetAverageInfidelity;
  }
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit damping/rotation mixtures retain validated references through support expansion and reload.
///
/// Uses isolated resources to exercise construction even on a warm test run.
/// Checks reference support, normalization, and reconstruction; verifies
/// region reload equality and target reconstruction across nearby weak-noise strengths.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, TwoQubitMixtureStableReferencesReconstructAndReload) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimTwoQubitMixtureStableReferences");
  const std::tuple<double, double, std::size_t> noiseRange{1e-5, 1e-1, 8};
  Mixture channel("1|AmplitudeDamping|1|Unitary(Z)", noiseRange);
  const auto regions = channel.GetStableChannelDistributionRegions(2);
  const auto& basis = GetStabilizerChannelPTMs(2);
  ASSERT_FALSE(regions.empty());
  for (const auto& region : regions) {
    const auto& distribution = region.referenceDistribution;
    ASSERT_TRUE(distribution.contains("I"));
    const double gamma = 1.0 - distribution.at("I");
    ASSERT_GT(gamma, 0.0);
    Eigen::MatrixXd reconstructedResidual = Eigen::MatrixXd::Zero(16, 16);
    double weightSum = 0.0;
    for (const auto& [label, weight] : distribution) {
      ASSERT_TRUE(basis.contains(label));
      ASSERT_TRUE(std::isfinite(weight));
      weightSum += weight;
      if (label != "I") {
        EXPECT_GE(std::abs(weight / gamma), CHANNEL_TEST_MINIMUM_NORMALIZED_MAGNITUDE);
        reconstructedResidual += (weight / gamma) * basis.at(label);
      }
    }
    const auto target = channel.GetPauliTransferMatrix(RepresentativeDouble(region.referenceChannelInfidelityLane), 2);
    const Eigen::MatrixXd targetResidual = (target - distribution.at("I") * basis.at("I")) / gamma;
    EXPECT_NEAR(weightSum, 1.0, CHANNEL_TEST_MATRIX_TOLERANCE);
    EXPECT_LE(
        (reconstructedResidual - targetResidual).norm() / std::max(1.0, targetResidual.norm()),
        CHANNEL_TEST_NORMALIZED_RECONSTRUCTION_TOLERANCE);
  }

  Mixture reloaded("1|AmplitudeDamping|1|Unitary(Z)", noiseRange);
  const auto& reloadedRegions = reloaded.GetStableChannelDistributionRegions(2);
  ASSERT_EQ(reloadedRegions.size(), regions.size());
  for (std::size_t index = 0; index < regions.size(); ++index) {
    EXPECT_EQ(reloadedRegions[index].minimumChannelInfidelityLane, regions[index].minimumChannelInfidelityLane);
    EXPECT_EQ(
        reloadedRegions[index].maximumChannelInfidelityLaneExclusive,
        regions[index].maximumChannelInfidelityLaneExclusive);
    EXPECT_EQ(reloadedRegions[index].referenceChannelInfidelityLane, regions[index].referenceChannelInfidelityLane);
    EXPECT_EQ(reloadedRegions[index].referenceDistribution, regions[index].referenceDistribution);
  }
  for (const double infidelity : {1e-5, 1.9e-5, 1.910952975e-5, 2e-5, 2.0644609255e-5, 2.1e-5, 1e-3}) {
    const auto distribution = reloaded.GetQuasiDistribution(infidelity, 2);
    Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(16, 16);
    for (const auto& [label, weight] : distribution) {
      ASSERT_TRUE(basis.contains(label));
      reconstructed += weight * basis.at(label);
    }
    EXPECT_LE((reloaded.GetPauliTransferMatrix(infidelity, 2) - reconstructed).norm(), CHANNEL_TEST_SOLVER_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief A saved stable-region file is reused unchanged, and a truncated file, a file with a non-finite
/// coefficient, and a file whose coefficients no longer reconstruct the channel each fail at the loader check meant
/// for them and are rebuilt, so a new channel returns the original quasi-distribution.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, StableGenericDistributionCacheRegeneratesInvalidFiles) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimStableGenericDistributionCache");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 33};
  constexpr double probeInfidelity = 1e-3;
  AmplitudeDamping channel("", noiseRange);

  const auto stableDistribution = channel.GetQuasiDistribution(probeInfidelity, 1);
  const std::filesystem::path stableCachePath =
      GetChannelDir() / channel.GetChannelIdentifier(true) / "StableDistributionRegions" / "1q.bin";
  ASSERT_TRUE(std::filesystem::exists(stableCachePath));
  const auto initialWriteTime = std::filesystem::last_write_time(stableCachePath);
  EXPECT_EQ(channel.GetQuasiDistribution(probeInfidelity, 1), stableDistribution);
  EXPECT_EQ(std::filesystem::last_write_time(stableCachePath), initialWriteTime);

  AmplitudeDamping loadedChannel("", noiseRange);
  EXPECT_EQ(loadedChannel.GetQuasiDistribution(probeInfidelity, 1), stableDistribution);
  const auto validRecords = TestChannelImplementationsReadStableRegionFile(stableCachePath);
  ASSERT_FALSE(validRecords.empty());
  ASSERT_FALSE(validRecords.front().entries.empty());

  const auto ExpectLoaderRejects = [&](const std::string& expectedMessage) {
    const TestChannelImplementationsStableRegionLoadProbe<AmplitudeDamping> probe("", noiseRange);
    try {
      (void)probe.LoadStableChannelDistributionRegionsFromFile(1);
      ADD_FAILURE() << "The damaged stable-region file loaded.";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find(expectedMessage), std::string::npos) << error.what();
    }
  };

  {
    std::ofstream truncatedFile(stableCachePath, std::ios::binary | std::ios::trunc);
    truncatedFile.write("bad", 3);
  }
  ExpectLoaderRejects("invalid region count");
  AmplitudeDamping truncatedChannel("", noiseRange);
  EXPECT_EQ(truncatedChannel.GetQuasiDistribution(probeInfidelity, 1), stableDistribution);

  auto nonfiniteRecords = validRecords;
  nonfiniteRecords.front().entries.front().second = std::numeric_limits<double>::quiet_NaN();
  TestChannelImplementationsWriteStableRegionFile(stableCachePath, nonfiniteRecords);
  ExpectLoaderRejects("invalid distribution entry");
  AmplitudeDamping nonfiniteChannel("", noiseRange);
  EXPECT_EQ(nonfiniteChannel.GetQuasiDistribution(probeInfidelity, 1), stableDistribution);

  // Swapping the two most different nonidentity coefficients of the highest region keeps the labels, the
  // normalization and every coefficient magnitude, so only the reconstruction check can reject the file.
  auto swappedRecords = validRecords;
  auto& swappedEntries = swappedRecords.back().entries;
  std::size_t smallestIndex = swappedEntries.size();
  std::size_t largestIndex = swappedEntries.size();
  for (std::size_t index = 0; index < swappedEntries.size(); ++index) {
    if (swappedEntries[index].first == "I") {
      continue;
    }
    if (smallestIndex == swappedEntries.size() || swappedEntries[index].second < swappedEntries[smallestIndex].second) {
      smallestIndex = index;
    }
    if (largestIndex == swappedEntries.size() || swappedEntries[index].second > swappedEntries[largestIndex].second) {
      largestIndex = index;
    }
  }
  ASSERT_LT(smallestIndex, swappedEntries.size());
  ASSERT_LT(largestIndex, swappedEntries.size());
  ASSERT_NE(swappedEntries[smallestIndex].second, swappedEntries[largestIndex].second);
  std::swap(swappedEntries[smallestIndex].second, swappedEntries[largestIndex].second);
  TestChannelImplementationsWriteStableRegionFile(stableCachePath, swappedRecords);
  ExpectLoaderRejects("does not reconstruct its channel");
  AmplitudeDamping invalidReconstructionChannel("", noiseRange);
  EXPECT_EQ(invalidReconstructionChannel.GetQuasiDistribution(probeInfidelity, 1), stableDistribution);
}

////////////////////////////////////////////////////////////
/// @brief A generated channel whose stable-region file throws a logic error while loading, not a runtime error,
/// rebuilds the file instead of rejecting the candidate: the channel equals the one generated with no file and the
/// rebuilt file equals the first saved one.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, GenerationRebuildsRegionFileWhoseLoadThrowsLogicError) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimGenerationRebuildsRegionFile");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const std::string channelArgs = "2|98201";
  constexpr double probeStrength = 0.01;
  const TestChannelImplementationsStableRegionLoadProbe<Nonunitary> original(channelArgs, noiseRange);
  const ChannelBase& originalBase = original;
  const auto originalKraus = originalBase.GenerateKrausOperators(probeStrength, 1);
  const std::filesystem::path regionPath =
      GetChannelDir() / original.GetChannelIdentifier(true) / "StableDistributionRegions" / "1q.bin";
  const std::string originalBytes = TestChannelImplementationsReadFileBytes(regionPath);
  ASSERT_FALSE(originalBytes.empty());

  // A reference lane above infidelity one passes the bounds checks but makes the reference-channel solve throw
  // std::invalid_argument.
  auto records = TestChannelImplementationsReadStableRegionFile(regionPath);
  ASSERT_FALSE(records.empty());
  records.front().referenceLane = QuantizeDouble(2.0);
  records.front().maximumLaneExclusive = QuantizeDouble(3.0);
  TestChannelImplementationsWriteStableRegionFile(regionPath, records);
  EXPECT_THROW((void)original.LoadStableChannelDistributionRegionsFromFile(1), std::invalid_argument);

  std::unique_ptr<Nonunitary> regenerated;
  ASSERT_NO_THROW(regenerated = std::make_unique<Nonunitary>(channelArgs, noiseRange));
  const ChannelBase& regeneratedBase = *regenerated;
  const auto regeneratedKraus = regeneratedBase.GenerateKrausOperators(probeStrength, 1);
  ASSERT_EQ(regeneratedKraus.size(), originalKraus.size());
  for (std::size_t index = 0; index < originalKraus.size(); ++index) {
    EXPECT_EQ((regeneratedKraus[index] - originalKraus[index]).norm(), 0.0) << index;
  }
  EXPECT_EQ(TestChannelImplementationsReadFileBytes(regionPath), originalBytes);
}

////////////////////////////////////////////////////////////
/// @brief Constructing stable regions directly generates Kraus operators again rather than reading the cached
/// representations, and saves no region file.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, DirectStableConstructionIgnoresChannelRepresentationCaches) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimDirectStableDistributionConstruction");
  TestChannelImplementationsStableDistributionConstructionProbe channel;

  std::vector<double> infidelities = GenerateRange(1e-8, 1e-1, 33, true);
  infidelities.push_back(1e-3);
  for (const double infidelity : infidelities) {
    channel.GetPauliTransferMatrix(infidelity, 1);
  }

  channel.ResetGenerationCount();
  const auto stableRegions = channel.ConstructStableRegions();

  EXPECT_GT(channel.GenerationCount(), 0u);
  ASSERT_FALSE(stableRegions.empty());
  EXPECT_TRUE(stableRegions.front().referenceDistribution.contains("I"));
  EXPECT_FALSE(
      std::filesystem::exists(
          GetChannelDir() / channel.GetChannelIdentifier(true) / "StableDistributionRegions" / "1q.bin"));
}

////////////////////////////////////////////////////////////
/// @brief Constructed stable regions satisfy runtime continuation and preserve reference labels.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, ConstructedStableRegionsSatisfyRuntimeContinuation) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimStableRegionRuntimeContinuation");
  TestChannelImplementationsStableDistributionConstructionProbe channel;
  const auto stableRegions = channel.ConstructStableRegions();
  const auto& stabilizerPTMs = GetStabilizerChannelPTMs(1);

  ASSERT_FALSE(stableRegions.empty());
  for (const double infidelity : GenerateRange(1e-8, 1e-1, 65, true)) {
    const std::int64_t infidelityLane = QuantizeDouble(infidelity);
    const auto regionIt = std::find_if(
        stableRegions.begin(), stableRegions.end(), [infidelityLane](const StableChannelDistributionRegion& region) {
          return infidelityLane >= region.minimumChannelInfidelityLane &&
              infidelityLane < region.maximumChannelInfidelityLaneExclusive;
        });
    ASSERT_NE(regionIt, stableRegions.end());

    const auto distribution = CalculateRestrictedChannelDistribution(
        channel.GetPauliTransferMatrix(infidelity, 1), infidelity, regionIt->referenceDistribution, stabilizerPTMs);
    ASSERT_EQ(distribution.size(), regionIt->referenceDistribution.size());
    for (const auto& [label, coefficient] : regionIt->referenceDistribution) {
      (void)coefficient;
      EXPECT_TRUE(distribution.contains(label));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief General five-rate two-qubit amplitude damping: CPTP, PTM, and |11> population decay.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingGeneralRatesTwoQubit) {
  const double testInfidelity = 0.04;
  const std::size_t numQubits = 2;

  AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);
  const double gamma = generalChannel.GetStrength(testInfidelity, numQubits);
  ASSERT_GE(gamma, 0.0);
  ASSERT_LE(gamma, 1.0);

  const auto kraus = generalChannel.GetKrausOperators(testInfidelity, numQubits);
  const auto referenceKraus = BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(gamma, 1.0, 1.0, 1.0, 1.0, 1.0);
  ASSERT_EQ(kraus.size(), 6u) << "General two-qubit channel has K0 plus five jump operators";
  ASSERT_EQ(referenceKraus.size(), kraus.size());
  ExpectKrausCompletenessIdentity(kraus, "AmplitudeDamping general rates", CHANNEL_TEST_MATRIX_TOLERANCE);
  EXPECT_TRUE(KrausSetsInduceSameChannel(kraus, referenceKraus, CHANNEL_TEST_MATRIX_TOLERANCE))
      << "General-rate Kraus should match reference construction at optimized gamma";

  Eigen::MatrixXcd rho11 = Eigen::MatrixXcd::Zero(4, 4);
  rho11(3, 3) = 1.0;
  const Eigen::MatrixXcd evolved = ApplyChannel(kraus, rho11);
  const double expectedSurvival = 1.0 - 3.0 * gamma;
  EXPECT_NEAR(evolved(3, 3).real(), expectedSurvival, CHANNEL_TEST_MATRIX_TOLERANCE)
      << "|11> survival should be 1 - gamma*(r_11->10 + r_11->01 + r_11->00)";
  EXPECT_NEAR(evolved(2, 2).real(), gamma, CHANNEL_TEST_MATRIX_TOLERANCE) << "|10> population from |11>->|10>";
  EXPECT_NEAR(evolved(1, 1).real(), gamma, CHANNEL_TEST_MATRIX_TOLERANCE) << "|01> population from |11>->|01>";
  EXPECT_NEAR(evolved(0, 0).real(), gamma, CHANNEL_TEST_MATRIX_TOLERANCE) << "|00> population from |11>->|00>";
  EXPECT_NEAR(evolved.trace().real(), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE);

  ExpectValidKrausAndPtmRepresentations(
      generalChannel,
      "AmplitudeDamping general rates",
      testInfidelity,
      numQubits,
      CHANNEL_TEST_MATRIX_TOLERANCE,
      CHANNEL_TEST_MATRIX_TOLERANCE,
      CHANNEL_TEST_MATRIX_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Single-qubit Kraus are unchanged for parameterized two-qubit argument modes.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingOneQubitIgnoresTwoQubitArgumentModes) {
  const double testInfidelity = 0.08;
  const std::size_t numQubits = 1;

  AmplitudeDamping defaultChannel("", testNoiseRange);
  AmplitudeDamping tensorChannel("2", testNoiseRange);
  AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);

  const auto defaultKraus = defaultChannel.GetKrausOperators(testInfidelity, numQubits);
  const auto tensorKraus = tensorChannel.GetKrausOperators(testInfidelity, numQubits);
  const auto generalKraus = generalChannel.GetKrausOperators(testInfidelity, numQubits);

  ASSERT_EQ(defaultKraus.size(), 2u);
  EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, tensorKraus, CHANNEL_TEST_EXACT_TOLERANCE));
  EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, generalKraus, CHANNEL_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Invalid amplitude-damping argument strings and CPTP bounds are rejected.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingInvalidArguments) {
  EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("1|2|3"), std::invalid_argument);
  EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("-1"), std::invalid_argument);
  EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("0|0|0|0|0"), std::invalid_argument);
  EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("not_a_number"), std::invalid_argument);

  EXPECT_THROW(BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(0.4, 1.0, 1.0, 1.0, 1.0, 1.0), std::invalid_argument)
      << "Three |11> jumps at gamma=0.4 with unit rates violate CPTP (sum > 1)";

  EXPECT_NO_THROW(BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(0.3, 1.0, 1.0, 1.0, 1.0, 1.0))
      << "Three |11> jumps at gamma=0.3 with unit rates remain CPTP";

  EXPECT_THROW(BuildReferenceSingleQubitAmplitudeDampingKraus(1.01), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit amplitude-damping parameterizations produce distinct channels.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingTwoQubitModesAreDistinct) {
  const double testInfidelity = 0.05;
  const int twoQubits = 2;

  AmplitudeDamping defaultChannel("", testNoiseRange);
  AmplitudeDamping tensorChannel("2", testNoiseRange);
  AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);

  const auto tensorTwoQubitKraus = tensorChannel.GetKrausOperators(testInfidelity, twoQubits);
  const auto generalTwoQubitKraus = generalChannel.GetKrausOperators(testInfidelity, twoQubits);
  ASSERT_EQ(tensorTwoQubitKraus.size(), 4u);
  ASSERT_EQ(generalTwoQubitKraus.size(), 6u);

  const auto defaultTwoQubitKraus = defaultChannel.GetKrausOperators(testInfidelity, twoQubits);
  EXPECT_FALSE(KrausSetsInduceSameChannel(defaultTwoQubitKraus, tensorTwoQubitKraus, CHANNEL_TEST_SOLVER_TOLERANCE))
      << "Default symmetric two-qubit amplitude damping should differ from the tensor-modifier form";
  EXPECT_FALSE(KrausSetsInduceSameChannel(defaultTwoQubitKraus, generalTwoQubitKraus, CHANNEL_TEST_SOLVER_TOLERANCE))
      << "Default symmetric two-qubit amplitude damping should differ from the general-rate form";
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit weights of Unitary, Nonunitary and NonunitaryWithFixedRatios reduce by their greatest common
/// divisor, equal weights are dropped, and malformed weights are rejected.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, TwoQubitChannelArgumentNormalization) {
  EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|0|0|1"), "Z");
  EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|0|0|2"), "Z");
  EXPECT_EQ(Unitary::NormalizeArgumentFormat("0|0|0|1"), "0");
  EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|1|2|3"), "Z|1|2|3");
  EXPECT_EQ(Unitary::NormalizeArgumentFormat("Z|2|4|6"), "Z|1|2|3");
  EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|1|2"), std::invalid_argument);
  EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|1.0|2|3"), std::invalid_argument);
  EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|-1|0|1"), std::invalid_argument);
  EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|0|0|0"), std::invalid_argument);
  EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|nan|0|1"), std::invalid_argument);
  EXPECT_THROW(Unitary::NormalizeArgumentFormat("Z|inf|0|1"), std::invalid_argument);

  EXPECT_EQ(Nonunitary::NormalizeArgumentFormat("2|0|1|1|1"), "2|0");
  EXPECT_EQ(Nonunitary::NormalizeArgumentFormat("2|0|2|2|2"), "2|0");
  EXPECT_EQ(Nonunitary::NormalizeArgumentFormat("2|0|2|1|4"), "2|0|2|1|4");
  EXPECT_EQ(Nonunitary::NormalizeArgumentFormat("2|0|4|2|8"), "2|0|2|1|4");
  EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|2.0|1|4"), std::invalid_argument);
  EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|-1|1|1"), std::invalid_argument);
  EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|0|0|0"), std::invalid_argument);
  EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|nan|1|1"), std::invalid_argument);
  EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("2|0|inf|1|1"), std::invalid_argument);

  EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|1|1|1"), "3|0");
  EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|2|2|2"), "3|0");
  EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|1|2|3"), "3|0|1|2|3");
  EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|2|4|6"), "3|0|1|2|3");
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|1.0|2|3"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|-1|1|1"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|0|0|0"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|nan|1|1"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("3|0|inf|1|1"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The channel factory builds tensor-modifier amplitude damping with the identifier and two-qubit channel of
/// the direct construction.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingChannelFactoryWiring) {
  const double testInfidelity = 0.03;
  const std::size_t numQubits = 2;

  Channel tensorWrapped("AmplitudeDamping(2)", testNoiseRange);
  AmplitudeDamping tensorDirect("2", testNoiseRange);

  const auto wrappedKraus = tensorWrapped().GetKrausOperators(testInfidelity, numQubits);
  const auto directKraus = tensorDirect.GetKrausOperators(testInfidelity, numQubits);

  EXPECT_EQ(tensorWrapped().GetChannelIdentifier(), tensorDirect.GetChannelIdentifier());
  EXPECT_TRUE(KrausSetsInduceSameChannel(wrappedKraus, directKraus, CHANNEL_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief PauliTwirling canonicalizes the wrapped channel through the inner channel normalizer.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingArgumentNormalization) {
  EXPECT_EQ(
      PauliTwirling::NormalizeArgumentFormat(" AmplitudeDamping(2|4|2|4|2) "), "AmplitudeDamping(0.5|1|0.5|1|0.5)");
  EXPECT_EQ(
      Channel::ConstructChannelIdentifier("PauliTwirling(AmplitudeDamping(2))"), "PauliTwirling(AmplitudeDamping(2))");
  EXPECT_THROW(PauliTwirling::NormalizeArgumentFormat("   "), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief PauliTwirling quasi-distribution matches the closed-form twirl of single-qubit amplitude damping.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingAmplitudeDampingQuasiDistribution) {
  const double testInfidelity = 0.04;
  const std::size_t numQubits = 1;

  AmplitudeDamping innerChannel("", testNoiseRange);
  Channel twirledChannel("PauliTwirling(AmplitudeDamping)", testNoiseRange);

  const double gamma = innerChannel.GetStrength(testInfidelity, numQubits);
  const double noJumpExcitedAmplitude = std::sqrt(1.0 - gamma);
  const std::unordered_map<std::string, double> expected = {
      {"I", std::pow(1.0 + noJumpExcitedAmplitude, 2) / 4.0},
      {"X", gamma / 4.0},
      {"Y", gamma / 4.0},
      {"Z", std::pow(1.0 - noJumpExcitedAmplitude, 2) / 4.0},
  };

  const auto distribution = twirledChannel().GetQuasiDistribution(testInfidelity, numQubits);
  ASSERT_EQ(distribution.size(), expected.size());
  double probabilitySum = 0.0;
  for (const auto& [label, expectedProbability] : expected) {
    ASSERT_TRUE(distribution.contains(label));
    EXPECT_NEAR(distribution.at(label), expectedProbability, CHANNEL_TEST_MATRIX_TOLERANCE);
    probabilitySum += distribution.at(label);
  }
  EXPECT_NEAR(probabilitySum, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief PauliTwirling Kraus operators are Pauli operators scaled by square-root probabilities.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingKrausAndInheritedPtmArePauliDiagonal) {
  const double testInfidelity = 0.04;
  const std::size_t numQubits = 1;

  Channel twirledChannel("PauliTwirling(AmplitudeDamping)", testNoiseRange);
  const auto distribution = twirledChannel().GetQuasiDistribution(testInfidelity, numQubits);
  const auto krausOperators = twirledChannel().GetKrausOperators(testInfidelity, numQubits);

  ASSERT_EQ(krausOperators.size(), distribution.size());
  ExpectKrausCompletenessIdentity(krausOperators, "PauliTwirling(AmplitudeDamping)", CHANNEL_TEST_MATRIX_TOLERANCE);

  const auto paulis = GetPauliOperators(numQubits);
  for (const auto& kraus : krausOperators) {
    bool matchedPauli = false;
    for (const auto& [label, probability] : distribution) {
      if (probability <= PAULI_TWIRLING_ZERO_TOLERANCE) {
        continue;
      }
      const Eigen::MatrixXcd expectedKraus = std::sqrt(probability) * paulis.at(label);
      matchedPauli = (matchedPauli || kraus.isApprox(expectedKraus, CHANNEL_TEST_MATRIX_TOLERANCE));
    }
    EXPECT_TRUE(matchedPauli) << "Each twirled Kraus operator should equal sqrt(p_P) P";
  }

  const auto ptm = twirledChannel().GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_TRUE(ptm.isApprox(ComputePauliTransferMatrix(krausOperators), CHANNEL_TEST_EXACT_TOLERANCE));
  for (Eigen::Index row = 0; row < ptm.rows(); ++row) {
    for (Eigen::Index col = 0; col < ptm.cols(); ++col) {
      if (row != col) {
        EXPECT_NEAR(ptm(row, col), 0.0, CHANNEL_TEST_EXACT_TOLERANCE);
      }
    }
  }

  const auto& samplingDistribution = twirledChannel().GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_EQ(samplingDistribution, distribution);
}

////////////////////////////////////////////////////////////
/// @brief PauliTwirling preserves average infidelity for a raw strength.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingReferenceStrengthPreservesAverageInfidelity) {
  const double referenceStrength = 0.1;
  const std::size_t numQubits = 1;
  const double averageTolerance = 1e-12;

  Channel trueChannel("Unitary(Z)", testNoiseRange);
  Channel twirledChannel("PauliTwirling(Unitary(Z))", testNoiseRange);

  const auto trueKraus = trueChannel().GenerateKrausOperators(referenceStrength, numQubits);
  const auto twirledKraus = twirledChannel().GenerateKrausOperators(referenceStrength, numQubits);

  const double trueAverageInfidelity = CalculateAverageChannelInfidelity(trueKraus);
  const double twirledAverageInfidelity = CalculateAverageChannelInfidelity(twirledKraus);
  EXPECT_NEAR(twirledAverageInfidelity, trueAverageInfidelity, averageTolerance)
      << "Pauli twirling should preserve average channel infidelity at fixed strength";
}

////////////////////////////////////////////////////////////
/// @brief X, Y and Z rotations each give one unitary Kraus operator, and the three differ.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, UnitaryChannelRotations) {
  double testStrength = 0.1;
  int numQubits = 1;

  auto xKraus = xRotation->GetKrausOperators(testStrength, numQubits);
  EXPECT_EQ(xKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";

  auto xOperator = xKraus[0];
  auto xProduct = xOperator * xOperator.adjoint();
  EXPECT_TRUE(MatricesApproximatelyEqual(xProduct, I)) << "X rotation operator should be unitary";

  auto yKraus = yRotation->GetKrausOperators(testStrength, numQubits);
  EXPECT_EQ(yKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";

  auto yOperator = yKraus[0];
  auto yProduct = yOperator * yOperator.adjoint();
  EXPECT_TRUE(MatricesApproximatelyEqual(yProduct, I)) << "Y rotation operator should be unitary";

  auto zKraus = zRotation->GetKrausOperators(testStrength, numQubits);
  EXPECT_EQ(zKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";

  auto zOperator = zKraus[0];
  auto zProduct = zOperator * zOperator.adjoint();
  EXPECT_TRUE(MatricesApproximatelyEqual(zProduct, I)) << "Z rotation operator should be unitary";

  EXPECT_FALSE(MatricesApproximatelyEqual(xOperator, yOperator)) << "X and Y rotation operators should be different";
  EXPECT_FALSE(MatricesApproximatelyEqual(xOperator, zOperator)) << "X and Z rotation operators should be different";
  EXPECT_FALSE(MatricesApproximatelyEqual(yOperator, zOperator)) << "Y and Z rotation operators should be different";
}

////////////////////////////////////////////////////////////
/// @brief Unitary two-qubit defaults use the direct A tensor A generator.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitDefaultUsesPauliPairGenerator) {
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
  const double testInfidelity = 0.02;
  const std::size_t numQubits = 2;
  Unitary zRotation("Z", noiseRange);

  const double strength = zRotation.GetStrength(testInfidelity, numQubits);
  const auto kraus = zRotation.GetKrausOperators(testInfidelity, numQubits);
  ASSERT_EQ(kraus.size(), 1u);

  const Eigen::MatrixXcd expected =
      (-std::complex<double>(0, strength) * Eigen::kroneckerProduct(Z, Z).eval() / 2.0).exp();
  EXPECT_TRUE(MatricesApproximatelyEqual(kraus.front(), expected, CHANNEL_TEST_SOLVER_TOLERANCE))
      << "Unitary(Z) should default to exp[-i theta/2 Z tensor Z]";
}

////////////////////////////////////////////////////////////
/// @brief A freshly generated indexed unitary gives two-qubit Kraus operators, and a second construction reuses its
/// valid one- and two-qubit stable-region caches.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, RandomUnitaryTwoQubitCacheIndexPassesDecompositionValidation) {
  const std::string testIndex = "92006";
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / ("FaultSimRandomUnitaryTwoQubitValidation_" + testIndex));
  const std::tuple<double, double, std::size_t> noiseRange = {1e-9, 1e-1, 9};
  Unitary randomUnitary(testIndex, noiseRange);

  EXPECT_NO_THROW(randomUnitary.GetKrausOperators(1e-3, 2));

  const std::filesystem::path stableDistributionDirectory =
      GetChannelDir() / randomUnitary.GetChannelIdentifier(true) / "StableDistributionRegions";
  const std::filesystem::path oneQubitStableDistributionFile = stableDistributionDirectory / "1q.bin";
  const std::filesystem::path twoQubitStableDistributionFile = stableDistributionDirectory / "2q.bin";
  ASSERT_TRUE(std::filesystem::exists(oneQubitStableDistributionFile));
  ASSERT_TRUE(std::filesystem::exists(twoQubitStableDistributionFile));

  const auto oneQubitDistribution = randomUnitary.GetQuasiDistribution(1e-3, 1);
  const auto twoQubitDistribution = randomUnitary.GetQuasiDistribution(1e-3, 2);
  const auto oneQubitWriteTime = std::filesystem::last_write_time(oneQubitStableDistributionFile);
  const auto twoQubitWriteTime = std::filesystem::last_write_time(twoQubitStableDistributionFile);

  const std::filesystem::path channelDirectory = GetChannelDir() / randomUnitary.GetChannelIdentifier(true);
  std::filesystem::remove_all(channelDirectory / "QuasiDistributions");
  std::filesystem::remove(channelDirectory / "quasi_dist_cache.bin");

  Unitary loadedRandomUnitary(testIndex, noiseRange);
  EXPECT_EQ(loadedRandomUnitary.GetQuasiDistribution(1e-3, 1), oneQubitDistribution);
  EXPECT_EQ(loadedRandomUnitary.GetQuasiDistribution(1e-3, 2), twoQubitDistribution);
  EXPECT_EQ(std::filesystem::last_write_time(oneQubitStableDistributionFile), oneQubitWriteTime);
  EXPECT_EQ(std::filesystem::last_write_time(twoQubitStableDistributionFile), twoQubitWriteTime);
}

////////////////////////////////////////////////////////////
/// @brief Weighted unitary two-qubit arguments normalize into the requested generator.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitWeightedGenerator) {
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
  const double testInfidelity = 0.02;
  const std::size_t numQubits = 2;
  Unitary zRotation("Z|1|2|3", noiseRange);

  const double strength = zRotation.GetStrength(testInfidelity, numQubits);
  const auto kraus = zRotation.GetKrausOperators(testInfidelity, numQubits);
  ASSERT_EQ(kraus.size(), 1u);

  const Eigen::MatrixXcd generator = (1.0 / 6.0) * Eigen::kroneckerProduct(Z, I).eval() +
      (2.0 / 6.0) * Eigen::kroneckerProduct(I, Z).eval() + (3.0 / 6.0) * Eigen::kroneckerProduct(Z, Z).eval();
  const Eigen::MatrixXcd expected = (-std::complex<double>(0, strength) * generator / 2.0).exp();
  EXPECT_TRUE(MatricesApproximatelyEqual(kraus.front(), expected, CHANNEL_TEST_SOLVER_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Unitary two-qubit parameters leave the single-qubit channel unchanged.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryOneQubitIgnoresTwoQubitWeights) {
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
  const double testInfidelity = 0.02;
  Unitary defaultZ("Z", noiseRange);
  Unitary weightedZ("Z|1|2|3", noiseRange);

  const auto defaultKraus = defaultZ.GetKrausOperators(testInfidelity, 1);
  const auto weightedKraus = weightedZ.GetKrausOperators(testInfidelity, 1);
  ASSERT_EQ(defaultKraus.size(), 1u);
  ASSERT_EQ(weightedKraus.size(), 1u);
  EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, weightedKraus, CHANNEL_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit unitary generators remain Hermitian with spectral norm one.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitGeneratorIsHermitianAndSpectralNormOne) {
  const std::filesystem::path resourcesPath = GetTestScratchPath() / "faultsim_unitary_two_qubit_generator_norm_test";
  TestChannelImplementationsScopedResourcesPath scopedResources(resourcesPath);

  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};

  ////////////////////////////////////////////////////////////
  /// @struct Case
  /// @brief Input parameters and expected results for one table-driven case.
  ////////////////////////////////////////////////////////////
  struct Case {
      ////////////////////////////////////////////////////////////
      /// @brief Unitary channel arguments specifying the generator and its weights.
      ////////////////////////////////////////////////////////////
      std::string args;

      ////////////////////////////////////////////////////////////
      /// @brief Non-owning pointer to the single-qubit Pauli matrix defining the generator axis.
      ////////////////////////////////////////////////////////////
      const Eigen::MatrixXcd* sigma;

      ////////////////////////////////////////////////////////////
      /// @brief Normalized coefficient of sigma tensor identity.
      ////////////////////////////////////////////////////////////
      double aiWeight;

      ////////////////////////////////////////////////////////////
      /// @brief Normalized coefficient of identity tensor sigma.
      ////////////////////////////////////////////////////////////
      double iaWeight;

      ////////////////////////////////////////////////////////////
      /// @brief Normalized coefficient of sigma tensor sigma.
      ////////////////////////////////////////////////////////////
      double aaWeight;
  };
  const std::vector<Case> cases = {
      {"X", &X, 0.0, 0.0, 1.0},
      {"Y|1|0|1", &Y, 0.5, 0.0, 0.5},
      {"Z|1|2|3", &Z, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0},
      {"X|2|1|0", &X, 2.0 / 3.0, 1.0 / 3.0, 0.0},
  };

  for (const auto& testCase : cases) {
    const Eigen::MatrixXcd& sigma = *testCase.sigma;
    ASSERT_TRUE(sigma.isApprox(sigma.adjoint(), CHANNEL_TEST_ROUNDING_TOLERANCE))
        << testCase.args << ": single-qubit axis must be Hermitian";
    const double sigmaFrobeniusPerDim = std::sqrt((sigma.adjoint() * sigma).trace().real() / 2.0);
    EXPECT_NEAR(sigmaFrobeniusPerDim, 1.0, CHANNEL_TEST_ROUNDING_TOLERANCE)
        << testCase.args << ": single-qubit axis should have normalized Frobenius norm one";

    const Eigen::MatrixXcd generator = testCase.aiWeight * Eigen::kroneckerProduct(sigma, I).eval() +
        testCase.iaWeight * Eigen::kroneckerProduct(I, sigma).eval() +
        testCase.aaWeight * Eigen::kroneckerProduct(sigma, sigma).eval();

    EXPECT_TRUE(generator.isApprox(generator.adjoint(), CHANNEL_TEST_ROUNDING_TOLERANCE))
        << testCase.args << ": two-qubit generator must be Hermitian";

    const double generatorFrobeniusPerDim = std::sqrt((generator.adjoint() * generator).trace().real() / 4.0);
    const double expectedFrobeniusPerDim = std::sqrt(
        testCase.aiWeight * testCase.aiWeight + testCase.iaWeight * testCase.iaWeight +
        testCase.aaWeight * testCase.aaWeight);
    EXPECT_NEAR(generatorFrobeniusPerDim, expectedFrobeniusPerDim, CHANNEL_TEST_ROUNDING_TOLERANCE)
        << testCase.args << ": Pauli-product terms should remain Hilbert-Schmidt orthogonal";

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigensolver(generator);
    ASSERT_EQ(eigensolver.info(), Eigen::Success) << testCase.args << ": generator eigendecomposition failed";
    const double spectralNorm = eigensolver.eigenvalues().cwiseAbs().maxCoeff();
    EXPECT_NEAR(spectralNorm, 1.0, CHANNEL_TEST_ROUNDING_TOLERANCE)
        << testCase.args << ": positive normalized weights should give ||G||_2 = 1";

    Unitary unitaryChannel(testCase.args, noiseRange);
    const ChannelBase& channelBase = unitaryChannel;
    const auto kraus = channelBase.GenerateKrausOperators(M_PI, 2);
    ASSERT_EQ(kraus.size(), 1u);

    const Eigen::MatrixXcd expectedUnitary = (-std::complex<double>(0, M_PI) * generator / 2.0).exp();
    EXPECT_TRUE(kraus.front().isApprox(expectedUnitary, CHANNEL_TEST_MATRIX_TOLERANCE))
        << testCase.args << ": production Kraus operator should equal exp[-i pi G / 2]";

    const Eigen::MatrixXcd id4 = Eigen::MatrixXcd::Identity(4, 4);
    EXPECT_TRUE((kraus.front().adjoint() * kraus.front()).isApprox(id4, CHANNEL_TEST_EXACT_TOLERANCE))
        << testCase.args << ": generated Kraus operator must be unitary";
  }
}

////////////////////////////////////////////////////////////
/// @brief Exact unitary metric formulas and inverses agree for supported one-qubit (1Q) axes.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryOneQubitMetricsUseExactInverses) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "faultsim_exact_unitary_one_qubit_metrics");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-9, 1.0, 9};

  for (const std::string axis : {"X", "Y", "Z"}) {
    Unitary channel(axis, noiseRange);
    const ChannelBase& channelBase = channel;
    for (const double strength : {0.0, 1e-4, 0.2, 1.0, M_PI}) {
      const double wrstInfidelity = std::pow(std::sin(strength / 2.0), 2);
      const double averageInfidelity = (2.0 / 3.0) * wrstInfidelity;

      EXPECT_NEAR(channel.GetStrength(wrstInfidelity, 1), strength, CHANNEL_TEST_MATRIX_TOLERANCE) << axis;
      const double resolvedWrstInfidelity =
          channelBase.ResolveChannelInfidelity(averageInfidelity, 1, "ChannelInfidelity(AVG)");
      EXPECT_NEAR(resolvedWrstInfidelity, wrstInfidelity, CHANNEL_TEST_MATRIX_TOLERANCE) << axis;

      const auto krausOperators = channelBase.GenerateKrausOperators(strength, 1);
      EXPECT_NEAR(CalculateAverageChannelInfidelity(krausOperators), averageInfidelity, CHANNEL_TEST_EXACT_TOLERANCE)
          << axis;
      EXPECT_TRUE((krausOperators.front().adjoint() * krausOperators.front())
                      .isApprox(Eigen::MatrixXcd::Identity(2, 2), CHANNEL_TEST_EXACT_TOLERANCE));
    }
    EXPECT_THROW(channelBase.ResolveChannelInfidelity(0.8, 1, "ChannelInfidelity(AVG)"), std::runtime_error);
  }
}

////////////////////////////////////////////////////////////
/// @brief Exact weighted two-qubit (2Q) unitary metrics invert the analytical spectrum.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitMetricsUseExactSpectrum) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "faultsim_exact_unitary_two_qubit_metrics");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-9, 1.0, 9};

  ////////////////////////////////////////////////////////////
  /// @struct Case
  /// @brief Input parameters and expected results for one table-driven case.
  ////////////////////////////////////////////////////////////
  struct Case {
      ////////////////////////////////////////////////////////////
      /// @brief Unitary channel arguments specifying the Z-generator weights.
      ////////////////////////////////////////////////////////////
      std::string args;

      ////////////////////////////////////////////////////////////
      /// @brief Normalized coefficient of Z tensor identity.
      ////////////////////////////////////////////////////////////
      double aiWeight;

      ////////////////////////////////////////////////////////////
      /// @brief Normalized coefficient of identity tensor Z.
      ////////////////////////////////////////////////////////////
      double iaWeight;

      ////////////////////////////////////////////////////////////
      /// @brief Normalized coefficient of Z tensor Z.
      ////////////////////////////////////////////////////////////
      double aaWeight;
  };
  const std::vector<Case> cases = {
      {"Z", 0.0, 0.0, 1.0},
      {"Z|1|0|0", 1.0, 0.0, 0.0},
      {"Z|0|1|0", 0.0, 1.0, 0.0},
      {"Z|1|1|1", 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
      {"Z|1|2|3", 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0},
  };

  for (const auto& testCase : cases) {
    Unitary channel(testCase.args, noiseRange);
    const ChannelBase& channelBase = channel;
    std::vector<double> eigenvalues;
    for (const double firstEigenvalue : {-1.0, 1.0}) {
      for (const double secondEigenvalue : {-1.0, 1.0}) {
        eigenvalues.push_back(
            testCase.aiWeight * firstEigenvalue + testCase.iaWeight * secondEigenvalue +
            testCase.aaWeight * firstEigenvalue * secondEigenvalue);
      }
    }
    const auto [minimumIt, maximumIt] = std::minmax_element(eigenvalues.begin(), eigenvalues.end());
    const double spectralDiameter = *maximumIt - *minimumIt;

    double priorWrstInfidelity = -1.0;
    double priorAverageInfidelity = -1.0;
    for (const double strength : {0.0, 1e-4, 0.2, 1.0, M_PI}) {
      const double wrstInfidelity = std::pow(std::sin(strength * spectralDiameter / 4.0), 2);
      std::complex<double> trace = 0.0;
      for (const double eigenvalue : eigenvalues) {
        trace += std::exp(std::complex<double>(0.0, -0.5 * strength * eigenvalue));
      }
      const double averageInfidelity = (16.0 - std::norm(trace)) / 20.0;

      EXPECT_GE(wrstInfidelity + CHANNEL_TEST_ROUNDING_TOLERANCE, priorWrstInfidelity);
      EXPECT_GE(averageInfidelity + CHANNEL_TEST_ROUNDING_TOLERANCE, priorAverageInfidelity);
      priorWrstInfidelity = wrstInfidelity;
      priorAverageInfidelity = averageInfidelity;

      EXPECT_NEAR(channel.GetStrength(wrstInfidelity, 2), strength, CHANNEL_TEST_REPRODUCED_SOLVE_TOLERANCE)
          << testCase.args;
      const double resolvedWrstInfidelity =
          channelBase.ResolveChannelInfidelity(averageInfidelity, 2, "ChannelInfidelity(AVG)");
      const double resolvedStrength = channel.GetStrength(resolvedWrstInfidelity, 2);
      const auto resolvedKrausOperators = channelBase.GenerateKrausOperators(resolvedStrength, 2);
      EXPECT_NEAR(
          CalculateAverageChannelInfidelity(resolvedKrausOperators),
          averageInfidelity,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, averageInfidelity * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE))
          << testCase.args;

      const auto krausOperators = channelBase.GenerateKrausOperators(strength, 2);
      EXPECT_NEAR(CalculateAverageChannelInfidelity(krausOperators), averageInfidelity, CHANNEL_TEST_EXACT_TOLERANCE)
          << testCase.args;
      EXPECT_TRUE((krausOperators.front().adjoint() * krausOperators.front())
                      .isApprox(Eigen::MatrixXcd::Identity(4, 4), CHANNEL_TEST_EXACT_TOLERANCE));
    }

    const double maximumWrstInfidelity = std::pow(std::sin(M_PI * spectralDiameter / 4.0), 2);
    if (maximumWrstInfidelity + 0.02 <= 1.0) {
      EXPECT_THROW(channel.GetStrength(maximumWrstInfidelity + 0.02, 2), std::runtime_error);
    }
    std::complex<double> maximumTrace = 0.0;
    for (const double eigenvalue : eigenvalues) {
      maximumTrace += std::exp(std::complex<double>(0.0, -0.5 * M_PI * eigenvalue));
    }
    const double maximumAverageInfidelity = (16.0 - std::norm(maximumTrace)) / 20.0;
    if (maximumAverageInfidelity + 0.02 <= 1.0) {
      EXPECT_THROW(
          channelBase.ResolveChannelInfidelity(maximumAverageInfidelity + 0.02, 2, "ChannelInfidelity(AVG)"),
          std::runtime_error);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Nonunitary(2|0) and Nonunitary(5|1) give 2 and 5 single-qubit Kraus operators that preserve trace.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryChannel) {
  double testStrength = 0.1;
  int numQubits = 1;

  auto nonunitary2Kraus = nonunitary2->GetKrausOperators(testStrength, numQubits);
  EXPECT_EQ(nonunitary2Kraus.size(), 2) << "Nonunitary(2) should have 2 Kraus operators";

  auto nonunitary5Kraus = nonunitary5->GetKrausOperators(testStrength, numQubits);
  EXPECT_EQ(nonunitary5Kraus.size(), 5) << "Nonunitary(5) should have 5 Kraus operators";

  for (const auto& op : nonunitary2Kraus) {
    EXPECT_EQ(op.rows(), 2) << "Single qubit Kraus operators should be 2x2";
    EXPECT_EQ(op.cols(), 2) << "Single qubit Kraus operators should be 2x2";
  }

  for (const auto& op : nonunitary5Kraus) {
    EXPECT_EQ(op.rows(), 2) << "Single qubit Kraus operators should be 2x2";
    EXPECT_EQ(op.cols(), 2) << "Single qubit Kraus operators should be 2x2";
  }

  Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
  auto result2 = ApplyChannel(nonunitary2Kraus, testState);
  auto result5 = ApplyChannel(nonunitary5Kraus, testState);

  EXPECT_NEAR(result2.trace().real(), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE) << "Nonunitary(2) should preserve trace";
  EXPECT_NEAR(result5.trace().real(), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE) << "Nonunitary(5) should preserve trace";
}

////////////////////////////////////////////////////////////
/// @brief Nonunitary alpha variants share the same cached single-qubit Kraus data.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NonunitaryOneQubitIgnoresTwoQubitAlphas) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimNonunitaryAlphaOneQubit");
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
  Nonunitary baseChannel("2|92001", noiseRange);
  Nonunitary alphaChannel("2|92001|2|1|4", noiseRange);

  const double testInfidelity = 0.02;
  const auto baseKraus = baseChannel.GetKrausOperators(testInfidelity, 1);
  const auto alphaKraus = alphaChannel.GetKrausOperators(testInfidelity, 1);
  EXPECT_TRUE(KrausSetsInduceSameChannel(baseKraus, alphaKraus, CHANNEL_TEST_EXACT_TOLERANCE))
      << "Two-qubit alpha parameters must not alter the single-qubit channel";
}

////////////////////////////////////////////////////////////
/// @brief Nonunitary two-qubit construction includes local, correlated, and completion families.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NonunitaryTwoQubitUsesLocalCorrelatedCompletionFamilies) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimNonunitaryTwoQubitFamilies");
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
  const double testInfidelity = 0.02;

  Nonunitary baseChannel("2|92003", noiseRange);
  const auto baseKraus = baseChannel.GetKrausOperators(testInfidelity, 2);
  ASSERT_EQ(baseKraus.size(), 4u) << "Nonunitary(2|id) should produce K tensor I, I tensor K, C, and completion";
  ExpectKrausCompletenessIdentity(baseKraus, "Nonunitary default two-qubit", CHANNEL_TEST_SOLVER_TOLERANCE);
  const auto singleQubitKraus = baseChannel.GetKrausOperators(testInfidelity, 1);
  const std::filesystem::path stableDistributionDirectory =
      GetChannelDir() / baseChannel.GetChannelIdentifier(true) / "StableDistributionRegions";
  ASSERT_TRUE(std::filesystem::exists(stableDistributionDirectory / "1q.bin"));
  ASSERT_TRUE(std::filesystem::exists(stableDistributionDirectory / "2q.bin"));
  constexpr double adjacentInfidelity = 1.2e-5;
  constexpr double adjacentInfidelityScale = 1.0 + 1e-6;
  const auto adjacentReferenceDistribution = baseChannel.GetQuasiDistribution(adjacentInfidelity, 2);
  const auto adjacentTargetDistribution =
      baseChannel.GetQuasiDistribution(adjacentInfidelity * adjacentInfidelityScale, 2);
  ASSERT_EQ(adjacentReferenceDistribution.size(), adjacentTargetDistribution.size());
  const double adjacentReferenceGamma = 1.0 - adjacentReferenceDistribution.at("I");
  const double adjacentTargetGamma = 1.0 - adjacentTargetDistribution.at("I");
  for (const auto& [label, referenceWeight] : adjacentReferenceDistribution) {
    ASSERT_TRUE(adjacentTargetDistribution.contains(label));
    if (label == "I") {
      continue;
    }
    const double referenceProxyWeight = referenceWeight / adjacentReferenceGamma;
    const double targetProxyWeight = adjacentTargetDistribution.at(label) / adjacentTargetGamma;
    EXPECT_GT(referenceProxyWeight * targetProxyWeight, 0.0) << label;
    EXPECT_LT(
        std::max(
            std::abs(targetProxyWeight / referenceProxyWeight), std::abs(referenceProxyWeight / targetProxyWeight)),
        CHANNEL_TEST_PROXY_WEIGHT_RATIO_LIMIT)
        << label;
  }

  Nonunitary scaledDefaultChannel("2|92003|2|2|2", noiseRange);
  const auto scaledDefaultKraus = scaledDefaultChannel.GetKrausOperators(testInfidelity, 2);
  EXPECT_TRUE(KrausSetsInduceSameChannel(baseKraus, scaledDefaultKraus, CHANNEL_TEST_MATRIX_TOLERANCE))
      << "Equal alpha triples should canonicalize to the same default two-qubit channel";

  Nonunitary weightedChannel("2|92003|2|1|4", noiseRange);
  const auto weightedKraus = weightedChannel.GetKrausOperators(testInfidelity, 2);
  ExpectKrausCompletenessIdentity(weightedKraus, "Nonunitary weighted two-qubit", CHANNEL_TEST_SOLVER_TOLERANCE);
  EXPECT_TRUE(KrausSetsInduceSameChannel(
      weightedChannel.GetKrausOperators(testInfidelity, 1), singleQubitKraus, CHANNEL_TEST_EXACT_TOLERANCE))
      << "Alpha variants should share the base single-qubit Kraus matrices";

  Nonunitary proportionalWeightedChannel("2|92003|4|2|8", noiseRange);
  EXPECT_EQ(proportionalWeightedChannel.GetChannelIdentifier(), weightedChannel.GetChannelIdentifier());
  const auto proportionalWeightedKraus = proportionalWeightedChannel.GetKrausOperators(testInfidelity, 2);
  EXPECT_TRUE(KrausSetsInduceSameChannel(weightedKraus, proportionalWeightedKraus, CHANNEL_TEST_MATRIX_TOLERANCE))
      << "Proportional alpha triples should give the same reduced two-qubit channel";

  Nonunitary rightOnlyChannel("2|92003|0|1|0", noiseRange);
  const auto rightOnlyKraus = rightOnlyChannel.GetKrausOperators(testInfidelity, 2);
  ASSERT_EQ(rightOnlyKraus.size(), 2u)
      << "Zero alphas should omit the corresponding Kraus families and keep completion";
  ExpectKrausCompletenessIdentity(rightOnlyKraus, "Nonunitary right-only two-qubit", CHANNEL_TEST_SOLVER_TOLERANCE);
  EXPECT_TRUE(KrausSetsInduceSameChannel(
      rightOnlyChannel.GetKrausOperators(testInfidelity, 1), singleQubitKraus, CHANNEL_TEST_EXACT_TOLERANCE))
      << "Zero-alpha variants should share the base single-qubit Kraus matrices";
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit nonunitary strength resolution reaches each requested WRST infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NonunitaryTwoQubitStrengthResolutionReachesTargets) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimNonunitaryTwoQubitStrengthResolution");
  const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
  const std::tuple<double, double, std::size_t> noiseRange = {
      targetInfidelities.front(), targetInfidelities.back(), targetInfidelities.size()};
  Nonunitary channel("5|1", noiseRange);

  for (const double targetInfidelity : targetInfidelities) {
    SCOPED_TRACE("target infidelity=" + ToScientificString(targetInfidelity));
    const Eigen::MatrixXd channelPTM = channel.GetPauliTransferMatrix(targetInfidelity, 2);
    const double achievedInfidelity = CalculateChannelInfidelity(channelPTM);
    EXPECT_NEAR(
        achievedInfidelity,
        targetInfidelity,
        std::max(CHANNEL_TEST_MATRIX_TOLERANCE, targetInfidelity * CHANNEL_TEST_TWO_QUBIT_STRENGTH_RELATIVE_TOLERANCE));
  }
}

////////////////////////////////////////////////////////////
/// @brief Fixed-ratio channels with 3 and 10 terms decompose into that many nonidentity terms plus identity and
/// preserve trace.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryWithFixedRatiosChannel) {
  double testInfidelity = 0.1;
  int numQubits = 1;

  auto samplingDistribution3NIT = fixedRatios3->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_EQ(samplingDistribution3NIT.size(), 3 + 1)
      << "NonunitaryWithFixedRatios(3) should have 3 non-identity channels and 1 identity channel in the single qubit "
         "decomposition";

  auto samplingDistribution10NIT = fixedRatios10->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_EQ(samplingDistribution10NIT.size(), 10 + 1)
      << "NonunitaryWithFixedRatios(10) should have 10 non-identity channels and 1 identity channel in the single "
         "qubit decomposition";

  Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
  auto krausOps3 = fixedRatios3->GetKrausOperators(testInfidelity, numQubits);
  auto krausOps10 = fixedRatios10->GetKrausOperators(testInfidelity, numQubits);
  auto result3 = ApplyChannel(krausOps3, testState);
  auto result10 = ApplyChannel(krausOps10, testState);

  EXPECT_NEAR(result3.trace().real(), 1.0, CHANNEL_TEST_FIXED_RATIO_TRACE_TOLERANCE)
      << "NonunitaryWithFixedRatios(3) should preserve trace";
  EXPECT_NEAR(result10.trace().real(), 1.0, CHANNEL_TEST_FIXED_RATIO_TRACE_TOLERANCE)
      << "NonunitaryWithFixedRatios(10) should preserve trace";
}

////////////////////////////////////////////////////////////
/// @brief Channels expose only mathematically parameter-independent conditional distributions.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ConditionalDistributionInvarianceClassification) {
  EXPECT_TRUE(balancedDepolarizing->HasParameterIndependentConditionalDistribution(1));
  EXPECT_TRUE(unbalancedDepolarizing->HasParameterIndependentConditionalDistribution(1));
  EXPECT_TRUE(balancedDepolarizing->HasParameterIndependentConditionalDistribution(2));
  EXPECT_FALSE(unbalancedDepolarizing->HasParameterIndependentConditionalDistribution(2));
  EXPECT_TRUE(fixedRatios3->HasParameterIndependentConditionalDistribution(1));
  EXPECT_TRUE(fixedRatios3->HasParameterIndependentConditionalDistribution(2));
  EXPECT_FALSE(amplitudeDamping->HasParameterIndependentConditionalDistribution(1));
  EXPECT_FALSE(zRotation->HasParameterIndependentConditionalDistribution(1));
  EXPECT_FALSE(nonunitary2->HasParameterIndependentConditionalDistribution(1));
}

////////////////////////////////////////////////////////////
/// @brief Specialized zero-tolerance distributions delegate positive tolerances to certification.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, SpecializedQuasiDistributionsHonorApproximationTolerance) {
  const double targetInfidelity = 1e-3;
  const double approximationTolerance = 0.05;
  PauliTwirling pauliTwirling("AmplitudeDamping", testNoiseRange);
  StochasticStabilizer stochasticStabilizer("3|97501", testNoiseRange);
  const std::vector<ChannelBase*> channels = {
      balancedDepolarizing.get(), fixedRatios3.get(), &pauliTwirling, &stochasticStabilizer};

  const auto ProxyNegativity = [](const std::unordered_map<std::string, double>& distribution) {
    const double identityWeight = (distribution.contains("I") ? distribution.at("I") : 0.0);
    const double gamma = 1.0 - identityWeight;
    if (std::abs(gamma) <= 1e-15) {
      return 0.0;
    }
    double conditionalL1 = 0.0;
    for (const auto& [label, coefficient] : distribution) {
      if (label != "I") {
        conditionalL1 += std::abs(coefficient / gamma);
      }
    }
    return std::max(0.0, 0.5 * (conditionalL1 - 1.0));
  };

  for (ChannelBase* channel : channels) {
    SCOPED_TRACE(channel->GetChannelIdentifier());
    const auto exact = channel->GetQuasiDistribution(targetInfidelity, 1, 0.0);
    const auto approximate = channel->GetQuasiDistribution(targetInfidelity, 1, approximationTolerance);
    EXPECT_LE(ProxyNegativity(approximate), ProxyNegativity(exact) + CHANNEL_TEST_EXACT_TOLERANCE);

    const auto& basis = GetStabilizerChannelPTMs(1);
    const Eigen::MatrixXd targetPTM = channel->GetPauliTransferMatrix(targetInfidelity, 1);
    Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(targetPTM.rows(), targetPTM.cols());
    double coefficientSum = 0.0;
    for (const auto& [label, coefficient] : approximate) {
      ASSERT_TRUE(basis.contains(label));
      coefficientSum += coefficient;
      reconstructedPTM += coefficient * basis.at(label);
    }
    EXPECT_NEAR(coefficientSum, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
    EXPECT_LE(
        (reconstructedPTM - targetPTM).norm() / std::max(1.0, targetPTM.norm()),
        approximationTolerance + CHANNEL_TEST_EXACT_TOLERANCE);
    const auto approximateKraus = ConstructKrausFromChoi(ConstructChoiFromPTM(reconstructedPTM));
    EXPECT_NEAR(
        CalculateChannelInfidelity(approximateKraus),
        targetInfidelity,
        targetInfidelity * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE);
  }

  EXPECT_THROW(balancedDepolarizing->GetQuasiDistribution(targetInfidelity, 1, -0.01), std::invalid_argument);
  EXPECT_THROW(stochasticStabilizer.GetSamplingDistribution(targetInfidelity, 1, 1.01), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Nested wrapper invalidation clears tolerance-specific decomposition caches.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NestedApproximateDistributionCachesInvalidateRecursively) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimNestedApproximateDistributionInvalidation");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const double targetInfidelity = 1e-3;
  const double approximationTolerance = 0.05;
  const std::vector<std::string> wrappedChannels = {
      "PauliTwirling(AmplitudeDamping)",
      "Mixture(2|Depolarizing|1|Unitary(Z))",
      "JointComposition(2|AmplitudeDamping|1|Unitary(Z))"};

  for (const std::string& channelIdentifier : wrappedChannels) {
    Channel channel(channelIdentifier, noiseRange);
    channel().GetQuasiDistribution(targetInfidelity, 1, approximationTolerance);
    const auto approximateCacheDirectory =
        GetChannelDir() / channel().GetChannelIdentifier(true) / "ApproximateQuasiDistributions";
    ASSERT_TRUE(std::filesystem::exists(approximateCacheDirectory));

    const auto priorClearDataTargets = CLEAR_DATA_TARGETS;
    CLEAR_DATA_TARGETS = {
        channelIdentifier.starts_with("PauliTwirling") ? "AmplitudeDamping"
            : channelIdentifier.starts_with("Mixture") ? "Unitary(Z)"
                                                       : "AmplitudeDamping"};
    Channel invalidatingChannel(channelIdentifier, noiseRange);
    CLEAR_DATA_TARGETS = priorClearDataTargets;
    EXPECT_FALSE(std::filesystem::exists(approximateCacheDirectory));
  }
}

////////////////////////////////////////////////////////////
/// @brief Approximate decomposition caches reject physically stale distribution data.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, ApproximateDistributionCachesRegenerateInvalidFiles) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimApproximateDistributionCacheValidation");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  constexpr double targetInfidelity = 1e-3;
  constexpr double approximationTolerance = 0.05;
  AmplitudeDamping channel("", noiseRange);
  const auto expectedQuasi = channel.GetQuasiDistribution(targetInfidelity, 1, approximationTolerance);
  const auto expectedSampling = channel.GetSamplingDistribution(targetInfidelity, 1, approximationTolerance);
  const std::filesystem::path toleranceDirectory =
      "Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance));
  const std::string distributionFile = "1q_" + std::to_string(QuantizeDouble(targetInfidelity)) + ".bin";
  const std::filesystem::path channelDirectory = GetChannelDir() / channel.GetChannelIdentifier(true);
  const std::filesystem::path quasiPath =
      channelDirectory / "ApproximateQuasiDistributions" / toleranceDirectory / distributionFile;
  const std::filesystem::path samplingPath =
      channelDirectory / "ApproximateSamplingDistributions" / toleranceDirectory / distributionFile;

  TestChannelImplementationsWriteDistributionFile(quasiPath, {{"I", 1.0}});
  AmplitudeDamping reloadedQuasiChannel("", noiseRange);
  EXPECT_EQ(reloadedQuasiChannel.GetQuasiDistribution(targetInfidelity, 1, approximationTolerance), expectedQuasi);

  TestChannelImplementationsWriteDistributionFile(samplingPath, {{"I", 1.0}});
  AmplitudeDamping reloadedSamplingChannel("", noiseRange);
  EXPECT_EQ(
      reloadedSamplingChannel.GetSamplingDistribution(targetInfidelity, 1, approximationTolerance), expectedSampling);
}

////////////////////////////////////////////////////////////
/// @brief Balanced depolarizing strength and the average-to-worst-case (AVG-to-WRST) conversion use the exact
/// dimension formula.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, BalancedDepolarizingUsesAnalyticPhysicalMetricMapping) {
  constexpr double targetInfidelity = 0.1;
  EXPECT_NEAR(balancedDepolarizing->GetStrength(targetInfidelity, 1), 0.15, CHANNEL_TEST_EXACT_TOLERANCE);
  EXPECT_NEAR(balancedDepolarizing->GetStrength(targetInfidelity, 2), 0.125, CHANNEL_TEST_EXACT_TOLERANCE);
  EXPECT_DOUBLE_EQ(
      balancedDepolarizing->ResolveChannelInfidelity(targetInfidelity, 1, "ChannelInfidelity(AVG)"), targetInfidelity);
  EXPECT_DOUBLE_EQ(
      balancedDepolarizing->ResolveChannelInfidelity(targetInfidelity, 2, "ChannelInfidelity(AVG)"), targetInfidelity);
}

////////////////////////////////////////////////////////////
/// @brief Fresh two-term fixed-ratio generation gives one negative and one positive ratio summing to one, with
/// negative mass in [0.01, 0.99].
////////////////////////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoTermRatiosHaveBoundedNonzeroNegativity) {
  const auto ratios = TestChannelImplementationsGenerateFreshFixedRatios(
      "2|90001", GetTestScratchPath() / "FaultSimFixedRatiosTwoTermGeneration");
  const TestChannelImplementationsRatioSummary summary = TestChannelImplementationsSummarizeRatios(ratios);

  ASSERT_EQ(ratios.size(), 2u);
  EXPECT_EQ(summary.negativeCount, 1);
  EXPECT_EQ(summary.positiveCount, 1);
  EXPECT_NEAR(summary.sum, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
  EXPECT_GE(summary.negativeMass, CHANNEL_TEST_MINIMUM_TOTAL_NEGATIVITY * (1.0 - CHANNEL_TEST_EXACT_TOLERANCE));
  EXPECT_LE(summary.negativeMass, CHANNEL_TEST_MAXIMUM_TOTAL_NEGATIVITY * (1.0 + CHANNEL_TEST_EXACT_TOLERANCE));

  bool hasMinusOneRatio = false;
  bool hasTwoRatio = false;
  for (const auto& [_, value] : ratios) {
    hasMinusOneRatio = (hasMinusOneRatio || std::abs(value + 1.0) < 1e-12);
    hasTwoRatio = (hasTwoRatio || std::abs(value - 2.0) < 1e-12);
  }
  EXPECT_FALSE(hasMinusOneRatio && hasTwoRatio) << "Two-term generation should not give exactly the ratios -1 and 2.";
}

////////////////////////////////////////////////////////////
/// @brief Five-term fixed-ratio generation gives ratios of both signs that sum to one, with total negativity between
/// the generation bounds.
////////////////////////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, HigherTermRatiosHaveMixedSignsAndBoundedNegativity) {
  const auto ratios = TestChannelImplementationsGenerateFreshFixedRatios(
      "5|90002", GetTestScratchPath() / "FaultSimFixedRatiosHigherTermGeneration");
  const TestChannelImplementationsRatioSummary summary = TestChannelImplementationsSummarizeRatios(ratios);

  ASSERT_EQ(ratios.size(), 5u);
  EXPECT_GE(summary.negativeCount, 1);
  EXPECT_GE(summary.positiveCount, 1);
  EXPECT_NEAR(summary.sum, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
  EXPECT_GE(summary.negativeMass, CHANNEL_TEST_MINIMUM_TOTAL_NEGATIVITY * (1.0 - CHANNEL_TEST_EXACT_TOLERANCE));
  EXPECT_LE(summary.negativeMass, CHANNEL_TEST_MAXIMUM_TOTAL_NEGATIVITY * (1.0 + CHANNEL_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Fixed-ratio correlated labels use only selected single-qubit stabilizer labels.
////////////////////////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoQubitCorrelatedLabelsRespectSelectedSingleQubitSet) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimFixedRatiosCorrelatedLabels");
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
  const double testInfidelity = 0.02;
  NonunitaryWithFixedRatios channel("3|92002", noiseRange);
  const auto ratios = TestChannelImplementationsConditionalRatios(channel, 1);
  ASSERT_EQ(ratios.size(), 3u);

  NonunitaryWithFixedRatios weightedChannel("3|92002|2|1|5", noiseRange);
  const auto weightedKraus = weightedChannel.GetKrausOperators(testInfidelity, 2);
  ASSERT_FALSE(weightedKraus.empty());
  const int weightedKrausDim = weightedKraus[0].rows();
  Eigen::MatrixXcd weightedKrausSum = Eigen::MatrixXcd::Zero(weightedKrausDim, weightedKrausDim);
  for (const auto& K : weightedKraus) {
    weightedKrausSum += K.adjoint() * K;
  }
  EXPECT_TRUE(weightedKrausSum.isApprox(
      Eigen::MatrixXcd::Identity(weightedKrausDim, weightedKrausDim), CHANNEL_TEST_SOLVER_TOLERANCE));
  EXPECT_EQ(TestChannelImplementationsConditionalRatios(weightedChannel, 1), ratios)
      << "Optional fixed-ratio weights should not change the selected S_i set";

  NonunitaryWithFixedRatios proportionalWeightedChannel("3|92002|4|2|10", noiseRange);
  EXPECT_EQ(proportionalWeightedChannel.GetChannelIdentifier(), weightedChannel.GetChannelIdentifier());
  EXPECT_EQ(
      proportionalWeightedChannel.GetQuasiDistribution(testInfidelity, 2),
      weightedChannel.GetQuasiDistribution(testInfidelity, 2))
      << "Proportional fixed-ratio triples should give the same reduced D_i map";

  std::unordered_set<std::string> selectedLabels;
  for (const auto& [label, _] : ratios) {
    selectedLabels.insert(label);
  }

  // A correlated-only variant's two-qubit terms are exactly its correlated labels D_i.
  NonunitaryWithFixedRatios correlatedOnlyChannel("3|92002|0|0|1", noiseRange);
  const auto correlatedRatios = TestChannelImplementationsConditionalRatios(correlatedOnlyChannel, 2);
  ASSERT_FALSE(correlatedRatios.empty());
  const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
  std::unordered_set<std::string> coveredLabels;
  for (const auto& [twoQubitLabel, ratio] : correlatedRatios) {
    (void)ratio;
    ASSERT_TRUE(layouts.contains(twoQubitLabel)) << twoQubitLabel;
    for (const auto& cycle : layouts.at(twoQubitLabel)) {
      for (const auto& [operation, qubits] : cycle) {
        (void)(qubits);
        if (operation == "I" || operation == "CNOT" || operation == "SWAP") {
          continue;
        }
        EXPECT_TRUE(selectedLabels.contains(operation))
            << "Two-qubit label " << twoQubitLabel << " contains operation outside selected S_set: " << operation;
        coveredLabels.insert(operation);
      }
    }
  }
  for (const std::string& label : selectedLabels) {
    EXPECT_TRUE(coveredLabels.contains(label)) << "No correlated D_i contains selected S_i " << label;
  }
}

////////////////////////////////////////////////////////////
/// @brief A weighted fixed-ratio channel generated twice gives the same two-qubit Pauli transfer matrices; its
/// quasi-distributions reconstruct them, its strengths scale linearly, and average-infidelity targets resolve back to
/// the worst-case targets.
////////////////////////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoQubitQuasiDistributionReconstructsGeneratedPtm) {
  const auto& stabilizerChannelPTMs = GetStabilizerChannelPTMs(2);
  const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
  const std::tuple<double, double, std::size_t> noiseRange = {
      targetInfidelities.front(), targetInfidelities.back(), targetInfidelities.size()};

  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimFixedRatiosQuasiDistributionReproducible");

  // The second pass regenerates the same ensemble from its identifier and reloads its derived caches.
  std::vector<Eigen::MatrixXd> firstPassPTMs;
  for (std::size_t attempt = 0; attempt < 2; ++attempt) {
    NonunitaryWithFixedRatios channel("3|92004|2|1|5", noiseRange);
    double wrstStrengthPerInfidelity = 0.0;
    std::vector<double> targetAverageInfidelities;

    for (const double targetInfidelity : targetInfidelities) {
      SCOPED_TRACE(
          "attempt=" + std::to_string(attempt) + ", target infidelity=" + ToScientificString(targetInfidelity));
      const double channelStrength = channel.ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, 2);
      if (wrstStrengthPerInfidelity == 0.0) {
        wrstStrengthPerInfidelity = channelStrength / targetInfidelity;
      } else {
        EXPECT_NEAR(
            channelStrength / targetInfidelity,
            wrstStrengthPerInfidelity,
            wrstStrengthPerInfidelity * CHANNEL_TEST_EXACT_TOLERANCE);
      }

      const auto distribution = channel.GetQuasiDistribution(targetInfidelity, 2);
      Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(16, 16);
      double probabilitySum = 0.0;
      for (const auto& [label, probability] : distribution) {
        ASSERT_TRUE(stabilizerChannelPTMs.contains(label)) << "Missing stabilizer PTM for " << label;
        reconstructedPTM += probability * stabilizerChannelPTMs.at(label);
        probabilitySum += probability;
      }

      const Eigen::MatrixXd channelPTM = channel.GetPauliTransferMatrix(targetInfidelity, 2);
      if (attempt == 0) {
        firstPassPTMs.push_back(channelPTM);
      } else {
        EXPECT_TRUE(
            channelPTM.isApprox(firstPassPTMs.at(targetAverageInfidelities.size()), CHANNEL_TEST_ROUNDING_TOLERANCE));
      }
      const auto kraus = channel.GetKrausOperators(targetInfidelity, 2);
      Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(4, 4);
      for (const auto& operation : kraus) {
        completeness += operation.adjoint() * operation;
      }
      EXPECT_TRUE(completeness.isApprox(Eigen::MatrixXcd::Identity(4, 4), CHANNEL_TEST_SOLVER_TOLERANCE));
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigen(ConstructChoiFromPTM(channelPTM));
      ASSERT_EQ(eigen.info(), Eigen::Success);
      EXPECT_GE(eigen.eigenvalues().minCoeff(), -CHANNEL_TEST_EXACT_TOLERANCE);
      // For d=4, r_AVG=(d^2-Tr(PTM))/(d(d+1)); derive AVG targets from validated WRST channels.
      targetAverageInfidelities.push_back((16.0 - channelPTM.trace()) / 20.0);
      EXPECT_NEAR(probabilitySum, 1.0, CHANNEL_TEST_SOLVER_TOLERANCE);
      EXPECT_TRUE(channelPTM.isApprox(reconstructedPTM, CHANNEL_TEST_SOLVER_TOLERANCE))
          << "Two-qubit fixed-ratio quasi-distribution should reconstruct the generated PTM";

      if (targetInfidelity >= 1e-2) {
        double achievedInfidelity = 0.0;
        for (std::size_t evaluation = 0; evaluation < 20; ++evaluation) {
          achievedInfidelity =
              std::max(achievedInfidelity, CalculateChannelInfidelity(channel.GetKrausOperators(targetInfidelity, 2)));
        }
        EXPECT_NEAR(
            achievedInfidelity, targetInfidelity, targetInfidelity * CHANNEL_TEST_REPEATED_WRST_RELATIVE_TOLERANCE);
      }
    }

    for (std::size_t index = 0; index < targetAverageInfidelities.size(); ++index) {
      const double targetAverageInfidelity = targetAverageInfidelities[index];
      SCOPED_TRACE(
          "attempt=" + std::to_string(attempt) +
          ", target average infidelity=" + ToScientificString(targetAverageInfidelity));
      double resolvedWrstInfidelity = 0.0;
      ASSERT_NO_THROW(
          resolvedWrstInfidelity =
              channel.ResolveChannelInfidelity(targetAverageInfidelity, 2, "ChannelInfidelity(AVG)"));
      EXPECT_NEAR(
          resolvedWrstInfidelity,
          targetInfidelities[index],
          std::max(
              CHANNEL_TEST_EXACT_TOLERANCE, targetInfidelities[index] * CHANNEL_TEST_RESOLUTION_RELATIVE_TOLERANCE));
      const double achievedAverageInfidelity =
          CalculateAverageChannelInfidelity(channel.GetKrausOperators(resolvedWrstInfidelity, 2));
      EXPECT_NEAR(
          achievedAverageInfidelity,
          targetAverageInfidelity,
          std::max(CHANNEL_TEST_EXACT_TOLERANCE, targetAverageInfidelity * CHANNEL_TEST_RESOLUTION_RELATIVE_TOLERANCE));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A term count above the 29 nonidentity single-qubit stabilizer channels is rejected with
/// std::invalid_argument during argument normalization, before any generation starts, and 29 terms are accepted.
////////////////////////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, RejectsTermCountAboveStabilizerChannelCount) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimFixedRatiosTermCount");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-1, 3};
  EXPECT_EQ(NonunitaryWithFixedRatios::NormalizeArgumentFormat("29|0"), "29|0");
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("30|0"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("30|0|2|1|5"), std::invalid_argument);
  EXPECT_THROW((void)NonunitaryWithFixedRatios("30|0", noiseRange), std::invalid_argument);
  EXPECT_THROW((void)Channel("NonunitaryWithFixedRatios(30|0)", noiseRange), std::invalid_argument);
  EXPECT_FALSE(std::filesystem::exists(GetChannelDir()));
}

////////////////////////////////////////////////////////////
/// @brief A generated weighted channel rejects an unreachable average-infidelity target and maps zero targets to zero
/// strength.
////////////////////////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, GeneratedChannelRejectsUnreachableAverageTarget) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimFixedRatiosUnreachableAverage");
  NonunitaryWithFixedRatios channel("3|92004|2|1|5", {1e-5, 0.1, 5});
  // A trace-preserving d=4 channel has average infidelity at most d/(d+1)=0.8.
  EXPECT_THROW(channel.ComputeChannelStrengthAtTargetAverageInfidelity(0.9, 2), std::runtime_error);
  EXPECT_DOUBLE_EQ(channel.ComputeChannelStrengthAtTargetAverageInfidelity(0.0, 2), 0.0);
  EXPECT_DOUBLE_EQ(channel.ComputeChannelStrengthAtTargetInfidelity(0.0, 2), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Fixed-ratio strength mappings remain linear for multiple 1Q and 2Q channels.
////////////////////////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, OneAndTwoQubitMetricMappingsAreLinear) {
  const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
  const std::tuple<double, double, std::size_t> noiseRange = {
      targetInfidelities.front(), targetInfidelities.back(), targetInfidelities.size()};
  const std::vector<std::string> channelArguments = {"3|92005", "4|92006|1|3|2", "5|92007|4|1|3"};

  for (std::size_t channelIndex = 0; channelIndex < channelArguments.size(); ++channelIndex) {
    TestChannelImplementationsScopedResourcesPath scopedResources(
        GetTestScratchPath() / ("FaultSimFixedRatioLinearMapping_" + std::to_string(channelIndex)));
    NonunitaryWithFixedRatios channel(channelArguments[channelIndex], noiseRange);

    for (const std::size_t numQubits : std::vector<std::size_t>{1, 2}) {
      double wrstStrengthPerInfidelity = 0.0;
      double averageStrengthPerInfidelity = 0.0;
      const double dimension = static_cast<double>(std::size_t{1} << numQubits);
      const auto upperPTM = channel.GetPauliTransferMatrix(targetInfidelities.back(), numQubits);
      const double averagePerWrst =
          (dimension * dimension - upperPTM.trace()) / (dimension * (dimension + 1.0) * targetInfidelities.back());
      ASSERT_GT(averagePerWrst, 0.0);

      for (const double targetInfidelity : targetInfidelities) {
        SCOPED_TRACE(
            "channel=" + channelArguments[channelIndex] + ", arity=" + std::to_string(numQubits) +
            ", target=" + ToScientificString(targetInfidelity));
        const double wrstStrength = channel.ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, numQubits);
        if (wrstStrengthPerInfidelity == 0.0) {
          wrstStrengthPerInfidelity = wrstStrength / targetInfidelity;
        } else {
          EXPECT_NEAR(
              wrstStrength / targetInfidelity,
              wrstStrengthPerInfidelity,
              wrstStrengthPerInfidelity * CHANNEL_TEST_EXACT_TOLERANCE);
        }

        const double targetAverageInfidelity = averagePerWrst * targetInfidelity;
        const double averageStrength =
            channel.ComputeChannelStrengthAtTargetAverageInfidelity(targetAverageInfidelity, numQubits);
        if (averageStrengthPerInfidelity == 0.0) {
          averageStrengthPerInfidelity = averageStrength / targetAverageInfidelity;
        } else {
          EXPECT_NEAR(
              averageStrength / targetAverageInfidelity,
              averageStrengthPerInfidelity,
              averageStrengthPerInfidelity * CHANNEL_TEST_EXACT_TOLERANCE);
        }

        const double resolvedWrstInfidelity =
            channel.ResolveChannelInfidelity(targetAverageInfidelity, numQubits, "ChannelInfidelity(AVG)");
        EXPECT_NEAR(
            resolvedWrstInfidelity,
            targetInfidelity,
            std::max(CHANNEL_TEST_EXACT_TOLERANCE, targetInfidelity * CHANNEL_TEST_RESOLUTION_RELATIVE_TOLERANCE));
        EXPECT_NEAR(
            CalculateAverageChannelInfidelity(channel.GetKrausOperators(resolvedWrstInfidelity, numQubits)),
            targetAverageInfidelity,
            std::max(
                CHANNEL_TEST_EXACT_TOLERANCE, targetAverageInfidelity * CHANNEL_TEST_RESOLUTION_RELATIVE_TOLERANCE));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Several channel types give nonempty Kraus operators and Pauli transfer matrices (PTMs) of the expected
/// dimensions.
///
/// Quasi-distribution behavior is checked separately.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, KrausAndPtmDimensionsAcrossChannelFamilies) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  auto balancedKraus = balancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(balancedKraus.empty()) << "Should be able to get Kraus operators";

  auto amplitudeKraus = amplitudeDamping->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(amplitudeKraus.empty()) << "Should be able to get Kraus operators";

  auto unitaryKraus = xRotation->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(unitaryKraus.empty()) << "Should be able to get Kraus operators";

  auto nonunitaryKraus = nonunitary2->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(nonunitaryKraus.empty()) << "Should be able to get Kraus operators";

  auto balancedPTM = balancedDepolarizing->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_GT(balancedPTM.rows(), 0) << "Should be able to get PTM";
  EXPECT_GT(balancedPTM.cols(), 0) << "Should be able to get PTM";

  auto amplitudePTM = amplitudeDamping->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_GT(amplitudePTM.rows(), 0) << "Should be able to get PTM";
  EXPECT_GT(amplitudePTM.cols(), 0) << "Should be able to get PTM";

  auto unitaryPTM = xRotation->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_GT(unitaryPTM.rows(), 0) << "Should be able to get PTM";
  EXPECT_GT(unitaryPTM.cols(), 0) << "Should be able to get PTM";

  auto nonunitaryPTM = nonunitary2->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_GT(nonunitaryPTM.rows(), 0) << "Should be able to get PTM";
  EXPECT_GT(nonunitaryPTM.cols(), 0) << "Should be able to get PTM";
}

////////////////////////////////////////////////////////////
/// @brief Depolarizing, damping, unitary and nonunitary sampling distributions are nonempty and sum to one.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelSamplingDistributions) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  const auto& depolarizingSampling = balancedDepolarizing->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(depolarizingSampling.empty()) << "Depolarizing sampling distribution should not be empty";

  double sum = 0.0;
  for (const auto& [operation, weight] : depolarizingSampling) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, CHANNEL_TEST_MATRIX_TOLERANCE) << "Depolarizing sampling distribution should sum to 1";

  const auto& amplitudeSampling = amplitudeDamping->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(amplitudeSampling.empty()) << "Amplitude damping sampling distribution should not be empty";

  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeSampling) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, CHANNEL_TEST_MATRIX_TOLERANCE) << "Amplitude damping sampling distribution should sum to 1";

  const auto& unitarySampling = xRotation->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(unitarySampling.empty()) << "Unitary sampling distribution should not be empty";

  sum = 0.0;
  for (const auto& [operation, weight] : unitarySampling) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, CHANNEL_TEST_MATRIX_TOLERANCE) << "Unitary sampling distribution should sum to 1";

  const auto& nonunitarySampling = nonunitary2->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(nonunitarySampling.empty()) << "Nonunitary sampling distribution should not be empty";

  sum = 0.0;
  for (const auto& [operation, weight] : nonunitarySampling) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, CHANNEL_TEST_MATRIX_TOLERANCE) << "Nonunitary sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief The one-qubit stable regions of damping, rotation and nonunitary channels cover the domain without gaps,
/// and the distribution at each target keeps its region's reference labels.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, GenericSingleQubitStableDistributionsRetainSupport) {
  const std::vector<std::pair<std::string, ChannelBase*>> channels = {
      {"AmplitudeDamping", amplitudeDamping.get()},
      {"Unitary(X)", xRotation.get()},
      {"Nonunitary(5|1)", nonunitary5.get()}};
  const std::vector<double> targetInfidelities = {1e-9, 1e-8, 1e-5, 1e-3, 1e-1, 2e-1};
  const auto& stabilizerPTMs = GetStabilizerChannelPTMs(1);

  for (const auto& [channelIdentifier, channel] : channels) {
    SCOPED_TRACE(channelIdentifier);
    const std::vector<StableChannelDistributionRegion>* regionsPtr = nullptr;
    ASSERT_NO_THROW(regionsPtr = &channel->GetStableChannelDistributionRegions(1));
    const auto& regions = *regionsPtr;
    ASSERT_FALSE(regions.empty()) << channelIdentifier;
    EXPECT_EQ(regions.front().minimumChannelInfidelityLane, QuantizeDouble(1e-9));
    EXPECT_GT(regions.back().maximumChannelInfidelityLaneExclusive, QuantizeDouble(1e-1));
    for (std::size_t regionIndex = 1; regionIndex < regions.size(); ++regionIndex) {
      EXPECT_EQ(
          regions[regionIndex - 1].maximumChannelInfidelityLaneExclusive,
          regions[regionIndex].minimumChannelInfidelityLane);
    }

    for (const double targetInfidelity : targetInfidelities) {
      SCOPED_TRACE(channelIdentifier + ", infidelity=" + ToScientificString(targetInfidelity));
      const auto distribution = channel->GetQuasiDistribution(targetInfidelity, 1);
      const std::int64_t targetLane = QuantizeDouble(targetInfidelity);
      const auto regionIt =
          std::find_if(regions.begin(), regions.end(), [targetLane](const StableChannelDistributionRegion& region) {
            return targetLane >= region.minimumChannelInfidelityLane &&
                targetLane < region.maximumChannelInfidelityLaneExclusive;
          });
      ASSERT_NE(regionIt, regions.end());
      const auto& stableDistribution = regionIt->referenceDistribution;
      ASSERT_EQ(distribution.size(), stableDistribution.size());

      Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(4, 4);
      double weightSum = 0.0;
      for (const auto& [label, weight] : distribution) {
        ASSERT_TRUE(stableDistribution.contains(label));
        reconstructedPTM += weight * stabilizerPTMs.at(label);
        weightSum += weight;
      }
      EXPECT_NEAR(weightSum, 1.0, CHANNEL_TEST_SOLVER_TOLERANCE);
      EXPECT_TRUE(channel->GetPauliTransferMatrix(targetInfidelity, 1)
                      .isApprox(reconstructedPTM, CHANNEL_TEST_SOLVER_TOLERANCE));

      const auto& samplingDistribution = channel->GetSamplingDistribution(targetInfidelity, 1);
      double samplingWeightSum = 0.0;
      for (const auto& [label, weight] : samplingDistribution) {
        EXPECT_TRUE(distribution.contains(label));
        EXPECT_TRUE(std::isfinite(weight));
        EXPECT_GE(weight, 0.0);
        samplingWeightSum += weight;
      }
      EXPECT_NEAR(samplingWeightSum, 1.0, CHANNEL_TEST_SOLVER_TOLERANCE);
    }
    EXPECT_GT(regions.back().maximumChannelInfidelityLaneExclusive, QuantizeDouble(targetInfidelities.back()));
  }
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit Kraus operators of the depolarizing, damping, unitary and nonunitary fixtures are nonempty and 4x4.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, MultiQubitChannelOperations) {
  double testStrength = 0.1;
  int numQubits = 2;

  auto depolarizingKraus = balancedDepolarizing->GetKrausOperators(testStrength, numQubits);
  EXPECT_FALSE(depolarizingKraus.empty()) << "2-qubit depolarizing Kraus operators should not be empty";

  for (const auto& op : depolarizingKraus) {
    EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
    EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
  }

  auto amplitudeKraus = amplitudeDamping->GetKrausOperators(testStrength, numQubits);
  EXPECT_FALSE(amplitudeKraus.empty()) << "2-qubit amplitude damping Kraus operators should not be empty";

  for (const auto& op : amplitudeKraus) {
    EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
    EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
  }

  auto unitaryKraus = xRotation->GetKrausOperators(testStrength, numQubits);
  EXPECT_FALSE(unitaryKraus.empty()) << "2-qubit unitary Kraus operators should not be empty";

  for (const auto& op : unitaryKraus) {
    EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
    EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
  }

  auto nonunitaryKraus = nonunitary2->GetKrausOperators(testStrength, numQubits);
  EXPECT_FALSE(nonunitaryKraus.empty()) << "2-qubit nonunitary Kraus operators should not be empty";

  for (const auto& op : nonunitaryKraus) {
    EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
    EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
  }
}

////////////////////////////////////////////////////////////
/// @brief Resolved strengths lie in (0, 1) for one target infidelity across the channel fixtures.
///
/// Metric round trips are covered by separate tests.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ResolvedStrengthIsWithinUnitInterval) {
  double targetInfidelity = 0.05;
  int numQubits = 1;

  auto depolarizingStrength = balancedDepolarizing->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(depolarizingStrength, 0.0) << "Depolarizing channel strength should be positive";
  EXPECT_LT(depolarizingStrength, 1.0) << "Depolarizing channel strength should be less than 1";

  auto amplitudeStrength = amplitudeDamping->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(amplitudeStrength, 0.0) << "Amplitude damping channel strength should be positive";
  EXPECT_LT(amplitudeStrength, 1.0) << "Amplitude damping channel strength should be less than 1";

  auto unitaryStrength = xRotation->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(unitaryStrength, 0.0) << "Unitary channel strength should be positive";
  EXPECT_LT(unitaryStrength, 1.0) << "Unitary channel strength should be less than 1";

  auto nonunitaryStrength = nonunitary2->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(nonunitaryStrength, 0.0) << "Nonunitary channel strength should be positive";
  EXPECT_LT(nonunitaryStrength, 1.0) << "Nonunitary channel strength should be less than 1";

  auto fixedRatiosStrength = fixedRatios3->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(fixedRatiosStrength, 0.0) << "NonunitaryWithFixedRatios channel strength should be positive";
  EXPECT_LT(fixedRatiosStrength, 1.0) << "NonunitaryWithFixedRatios channel strength should be less than 1";
}

////////////////////////////////////////////////////////////
/// @brief Mixed-unitary channel identifiers normalize and reject malformed inputs.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, ArgumentNormalizationAndFactoryRegistration) {
  EXPECT_EQ(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat(" 2 | 03 "), "2|3");
  EXPECT_EQ(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|3|0.5"), "2|3");
  EXPECT_EQ(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|3|0.99"), "2|3|0.99");
  EXPECT_EQ(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("3|4|0.3333333333333333"), "3|4");
  EXPECT_THROW(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("1|0"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|0|-0.1"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|0|1.1"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2,0,0.5"), std::invalid_argument);

  const std::string canonicalMixture = Mixture::NormalizeArgumentFormat("2|Depolarizing|1|Unitary(z)");
  EXPECT_EQ(canonicalMixture, "0.6666666666666666|Depolarizing(X:1|Y:1|Z:1)|0.3333333333333333|Unitary(Z)");
  EXPECT_EQ(Mixture::NormalizeArgumentFormat("1|Unitary(Z)|2|Depolarizing"), canonicalMixture);
  EXPECT_EQ(
      Channel::ConstructChannelIdentifier("Mixture(2|Depolarizing|1|Unitary(z))"), "Mixture(" + canonicalMixture + ")");

  EXPECT_THROW(Mixture::NormalizeArgumentFormat("1|Depolarizing"), std::invalid_argument);
  EXPECT_THROW(Mixture::NormalizeArgumentFormat("0|Depolarizing|1|Unitary(Z)"), std::invalid_argument);
  EXPECT_THROW(Mixture::NormalizeArgumentFormat("-1|Depolarizing|1|Unitary(Z)"), std::invalid_argument);
  EXPECT_THROW(Mixture::NormalizeArgumentFormat("nan|Depolarizing|1|Unitary(Z)"), std::invalid_argument);
  EXPECT_THROW(Mixture::NormalizeArgumentFormat("1|Depolarizing|1|Depolarizing"), std::invalid_argument);
  EXPECT_THROW(Mixture::NormalizeArgumentFormat("1|UnknownChannel|1|Unitary(Z)"), std::invalid_argument);
  EXPECT_THROW(Mixture::NormalizeArgumentFormat("1|Depolarizing|1|Unitary(Z"), std::invalid_argument);

  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimMixedUnitaryFactory");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-2, 5};
  Channel randomUnitaryMixture("NonunitaryWithUnitaryKraus(2|73001|0.9)", noiseRange);
  Channel channelMixture("Mixture(2|Depolarizing|1|Unitary(Z))", noiseRange);
  EXPECT_EQ(randomUnitaryMixture().GetChannelIdentifier(), "NonunitaryWithUnitaryKraus(2|73001|0.9)");
  EXPECT_EQ(channelMixture().GetChannelIdentifier(), "Mixture(" + canonicalMixture + ")");
  EXPECT_EQ(randomUnitaryMixture().Clone()->GetChannelIdentifier(), randomUnitaryMixture().GetChannelIdentifier());
  EXPECT_EQ(channelMixture().Clone()->GetChannelIdentifier(), channelMixture().GetChannelIdentifier());

  const std::string persistentMixtureIdentifier = "Mixture(0.9999|Depolarizing|0.0001|Unitary(Z))";
  Channel persistentMixture(persistentMixtureIdentifier, noiseRange);
  EXPECT_NO_THROW((void)persistentMixture().GetKrausOperators(1e-3, 1));
  EXPECT_NO_THROW((void)Channel(persistentMixtureIdentifier, noiseRange));

  const auto priorClearDataTargets = CLEAR_DATA_TARGETS;
  CLEAR_DATA_TARGETS = {"Unitary"};
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", persistentMixture().GetChannelIdentifier()));
  CLEAR_DATA_TARGETS = priorClearDataTargets;
}

////////////////////////////////////////////////////////////
/// @brief Probability variants share the axis ensemble their count and index determine and produce exact branch masses.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, RandomAxesAreSharedAcrossProbabilityVariants) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimMixedUnitarySharedAxes");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-2, 5};
  const std::size_t componentCount = 5;
  const std::size_t axisIndex = 73002;
  NonunitaryWithUnitaryKraus uniformChannel(
      std::to_string(componentCount) + "|" + std::to_string(axisIndex), noiseRange);
  NonunitaryWithUnitaryKraus weightedChannel("5|73002|0.9", noiseRange);

  ChannelBase& uniformBase = uniformChannel;
  ChannelBase& weightedBase = weightedChannel;
  const auto uniformKraus = uniformBase.GenerateKrausOperators(0.2, 1);
  const auto weightedKraus = weightedBase.GenerateKrausOperators(0.2, 1);
  ASSERT_EQ(uniformKraus.size(), componentCount);
  ASSERT_EQ(weightedKraus.size(), componentCount);

  for (std::size_t index = 0; index < componentCount; ++index) {
    const double expectedUniformProbability = 0.2;
    const double expectedWeightedProbability = ((index == 0) ? 0.9 : 0.025);
    const double uniformProbability = (uniformKraus[index].adjoint() * uniformKraus[index]).trace().real() / 2.0;
    const double weightedProbability = (weightedKraus[index].adjoint() * weightedKraus[index]).trace().real() / 2.0;
    EXPECT_NEAR(uniformProbability, expectedUniformProbability, CHANNEL_TEST_EXACT_TOLERANCE);
    EXPECT_NEAR(weightedProbability, expectedWeightedProbability, CHANNEL_TEST_EXACT_TOLERANCE);

    const Eigen::MatrixXcd uniformUnitary = uniformKraus[index] / std::sqrt(expectedUniformProbability);
    const Eigen::MatrixXcd weightedUnitary = weightedKraus[index] / std::sqrt(expectedWeightedProbability);
    EXPECT_TRUE(uniformUnitary.isApprox(weightedUnitary, CHANNEL_TEST_EXACT_TOLERANCE));
  }

  NonunitaryWithUnitaryKraus reloadedChannel("5|73002|0.99", noiseRange);
  ChannelBase& reloadedBase = reloadedChannel;
  const auto reloadedKraus = reloadedBase.GenerateKrausOperators(0.2, 1);
  ASSERT_EQ(reloadedKraus.size(), componentCount);
  EXPECT_TRUE((reloadedKraus.front() / std::sqrt(0.99))
                  .isApprox(uniformKraus.front() / std::sqrt(0.2), CHANNEL_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Random-unitary endpoint and CPTP properties hold for one- and two-qubit maps.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, RandomUnitaryKrausMapsAreCptpAtAllProbabilityEndpoints) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimMixedUnitaryCptp");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-2, 5};

  for (const std::string& args :
       {std::string("2|73003|0"),
        std::string("2|73003"),
        std::string("2|73003|0.9"),
        std::string("2|73003|0.99"),
        std::string("2|73003|1")}) {
    NonunitaryWithUnitaryKraus channel(args, noiseRange);
    ChannelBase& channelBase = channel;
    for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
      const auto krausOperators = channelBase.GenerateKrausOperators(0.35, numQubits);
      ExpectKrausCompletenessIdentity(
          krausOperators, args + " " + std::to_string(numQubits) + "Q", CHANNEL_TEST_MATRIX_TOLERANCE);
      for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
        EXPECT_TRUE(krausOperator.allFinite());
        EXPECT_EQ(krausOperator.rows(), Eigen::Index{1} << numQubits);
        EXPECT_EQ(krausOperator.cols(), Eigen::Index{1} << numQubits);
      }
      if (args.ends_with("|0") || args.ends_with("|1")) {
        EXPECT_EQ(krausOperators.size(), 1u);
        EXPECT_TRUE((krausOperators.front().adjoint() * krausOperators.front())
                        .isApprox(
                            Eigen::MatrixXcd::Identity(Eigen::Index{1} << numQubits, Eigen::Index{1} << numQubits),
                            CHANNEL_TEST_EXACT_TOLERANCE));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct and independent one-qubit WRST/AVG calculations agree and round-trip through the channel API.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, OneQubitDirectMetricVerification) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimMixedUnitaryOneQMetrics");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 9};

  for (const std::string& args :
       {std::string("2|73004|0"),
        std::string("2|73004"),
        std::string("3|73005|0.9"),
        std::string("5|73006|0.99"),
        std::string("2|73004|1")}) {
    NonunitaryWithUnitaryKraus channel(args, noiseRange);
    ChannelBase& channelBase = channel;
    for (const double angle : {1e-4, 0.01, 0.1, 0.5, 1.0}) {
      const auto rawKraus = channelBase.GenerateKrausOperators(angle, 1);
      const double directWrst = CalculateChannelInfidelity(rawKraus);
      const double independentWrst = IndependentOneQubitWrst(rawKraus);
      const double directAverage = CalculateAverageChannelInfidelity(rawKraus);
      const double independentAverage = IndependentAverageInfidelity(rawKraus);
      EXPECT_NEAR(
          directWrst,
          independentWrst,
          std::max(
              CHANNEL_TEST_ONE_QUBIT_WRST_ABSOLUTE_TOLERANCE,
              directWrst * CHANNEL_TEST_ONE_QUBIT_WRST_RELATIVE_TOLERANCE));
      EXPECT_NEAR(directAverage, independentAverage, CHANNEL_TEST_EXACT_TOLERANCE);

      const double recoveredAngle = channel.GetStrength(directWrst, 1);
      const auto recoveredKraus = channelBase.GenerateKrausOperators(recoveredAngle, 1);
      EXPECT_NEAR(
          CalculateChannelInfidelity(recoveredKraus),
          directWrst,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));

      const double resolvedWrst = channel.ResolveChannelInfidelity(directAverage, 1, "ChannelInfidelity(AVG)");
      EXPECT_NEAR(
          CalculateAverageChannelInfidelity(channel.GetKrausOperators(resolvedWrst, 1)),
          directAverage,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directAverage * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct and independent two-qubit WRST/AVG calculations agree for correlated-axis maps.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, TwoQubitDirectMetricVerification) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimMixedUnitaryTwoQMetrics");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 7};
  for (const std::string& args :
       {std::string("2|73007|0"),
        std::string("3|73008"),
        std::string("3|73009|0.9"),
        std::string("5|73010|0.99"),
        std::string("2|73011|1")}) {
    NonunitaryWithUnitaryKraus channel(args, noiseRange);
    ChannelBase& channelBase = channel;
    for (const double angle : {1e-4, 0.1, 1.0}) {
      const auto rawKraus = channelBase.GenerateKrausOperators(angle, 2);
      const double directWrst = CalculateChannelInfidelity(rawKraus);
      const double independentWrst = IndependentTwoQubitWrst(rawKraus);
      const double directAverage = CalculateAverageChannelInfidelity(rawKraus);
      EXPECT_NEAR(
          directWrst,
          independentWrst,
          std::max(
              CHANNEL_TEST_TWO_QUBIT_WRST_ABSOLUTE_TOLERANCE,
              directWrst * CHANNEL_TEST_TWO_QUBIT_WRST_RELATIVE_TOLERANCE));
      EXPECT_NEAR(directAverage, IndependentAverageInfidelity(rawKraus), CHANNEL_TEST_EXACT_TOLERANCE);

      const double recoveredAngle = channel.GetStrength(directWrst, 2);
      const auto recoveredKraus = channelBase.GenerateKrausOperators(recoveredAngle, 2);
      EXPECT_NEAR(
          CalculateChannelInfidelity(recoveredKraus),
          directWrst,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Mixture Kraus/PTM construction matches a direct weighted sum at common verified child WRST.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, MixtureMatchesDirectWeightedChildChannels) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimChannelMixtureDirectConstruction");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 9};
  Mixture mixture("2|Depolarizing|1|Unitary(Z)", noiseRange);
  Depolarizing depolarizing("", noiseRange);
  Unitary unitary("Z", noiseRange);
  ChannelBase& mixtureBase = mixture;

  for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
    const double commonChildWrst = 1e-3;
    const auto depolarizingKraus = depolarizing.GetKrausOperators(commonChildWrst, numQubits);
    const auto unitaryKraus = unitary.GetKrausOperators(commonChildWrst, numQubits);
    EXPECT_NEAR(
        CalculateChannelInfidelity(depolarizingKraus), commonChildWrst, CHANNEL_TEST_COMMON_CHILD_WRST_TOLERANCE);
    EXPECT_NEAR(CalculateChannelInfidelity(unitaryKraus), commonChildWrst, CHANNEL_TEST_COMMON_CHILD_WRST_TOLERANCE);

    const auto mixtureKraus = mixtureBase.GenerateKrausOperators(commonChildWrst, numQubits);
    ExpectKrausCompletenessIdentity(mixtureKraus, "Mixture direct construction", CHANNEL_TEST_MATRIX_TOLERANCE);
    const Eigen::MatrixXd expectedPtm = (2.0 / 3.0) * ComputePauliTransferMatrix(depolarizingKraus) +
        (1.0 / 3.0) * ComputePauliTransferMatrix(unitaryKraus);
    const Eigen::MatrixXd actualPtm = ComputePauliTransferMatrix(mixtureKraus);
    EXPECT_TRUE(actualPtm.isApprox(expectedPtm, CHANNEL_TEST_MATRIX_TOLERANCE));

    const double directAverage = CalculateAverageChannelInfidelity(mixtureKraus);
    EXPECT_NEAR(directAverage, IndependentAverageInfidelity(mixtureKraus), CHANNEL_TEST_EXACT_TOLERANCE);
    const double directWrst = CalculateChannelInfidelity(mixtureKraus);
    const double independentWrst =
        ((numQubits == 1) ? IndependentOneQubitWrst(mixtureKraus) : IndependentTwoQubitWrst(mixtureKraus));
    EXPECT_NEAR(
        directWrst,
        independentWrst,
        (numQubits == 1) ? std::max(
                               CHANNEL_TEST_ONE_QUBIT_WRST_ABSOLUTE_TOLERANCE,
                               directWrst * CHANNEL_TEST_ONE_QUBIT_WRST_RELATIVE_TOLERANCE)
                         : std::max(
                               CHANNEL_TEST_TWO_QUBIT_WRST_ABSOLUTE_TOLERANCE,
                               directWrst * CHANNEL_TEST_TWO_QUBIT_WRST_RELATIVE_TOLERANCE));

    const double recoveredCommonWrst = mixture.GetStrength(directWrst, numQubits);
    const auto recoveredMixtureKraus = mixtureBase.GenerateKrausOperators(recoveredCommonWrst, numQubits);
    EXPECT_NEAR(
        CalculateChannelInfidelity(recoveredMixtureKraus),
        directWrst,
        std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));

    const double resolvedWrst = mixture.ResolveChannelInfidelity(directAverage, numQubits, "ChannelInfidelity(AVG)");
    EXPECT_NEAR(
        CalculateAverageChannelInfidelity(mixture.GetKrausOperators(resolvedWrst, numQubits)),
        directAverage,
        std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directAverage * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
  }
}

////////////////////////////////////////////////////////////
/// @brief Nested mixtures and Quantum Exact Simulation Toolkit (QuEST) Kraus conversion remain CPTP and
/// nonunitary-classified.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, NestedMixtureAndBackendIntegration) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimNestedChannelMixture");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-2, 5};
  const std::string noiseIdentifier =
      "Mixture(1|AmplitudeDamping|1|Mixture(1|Depolarizing|1|NonunitaryWithUnitaryKraus(2|73008|0.9)))[GateLevel]";
  Noise noise(noiseIdentifier, noiseRange, "ChannelInfidelity(WRST)");
  ASSERT_TRUE(noise.ContainsNonunitaryEffects());
  ASSERT_EQ(noise.GetChannelCount(), 1u);

  const ChannelBase& channel = noise.GetChannel(0)();
  for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
    const auto krausOperators = channel.GetKrausOperators(1e-3, numQubits);
    ExpectKrausCompletenessIdentity(krausOperators, "Nested mixture", CHANNEL_TEST_MATRIX_TOLERANCE);
    EXPECT_NO_THROW((void)channel.GetQuestKrausMap(1e-3, numQubits));
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct WRST and AVG metrics match independent calculations and round-trip for damping, two-unitary and
/// nested mixtures.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, MixtureMetricVerificationAcrossComponentFamilies) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimChannelMixtureMetricFamilies");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 7};
  const std::vector<std::string> identifiers = {
      "Mixture(1|AmplitudeDamping|1|Unitary(Z))",
      "Mixture(1|Unitary(X)|1|Unitary(Z))",
      "Mixture(1|Unitary(Y)|1|Mixture(1|Depolarizing|1|NonunitaryWithUnitaryKraus(2|73012|0.9)))"};

  for (const std::string& identifier : identifiers) {
    Channel mixture(identifier, noiseRange);
    for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
      const double requestedWrst = 1e-3;
      const auto krausOperators = mixture().GetKrausOperators(requestedWrst, numQubits);
      ExpectKrausCompletenessIdentity(krausOperators, identifier, CHANNEL_TEST_MATRIX_TOLERANCE);
      const double directWrst = CalculateChannelInfidelity(krausOperators);
      const double directAverage = CalculateAverageChannelInfidelity(krausOperators);
      const double independentWrst =
          ((numQubits == 1) ? IndependentOneQubitWrst(krausOperators) : IndependentTwoQubitWrst(krausOperators));
      EXPECT_NEAR(
          directWrst,
          independentWrst,
          (numQubits == 1) ? std::max(
                                 CHANNEL_TEST_ONE_QUBIT_WRST_ABSOLUTE_TOLERANCE,
                                 directWrst * CHANNEL_TEST_ONE_QUBIT_WRST_RELATIVE_TOLERANCE)
                           : std::max(
                                 CHANNEL_TEST_TWO_QUBIT_WRST_ABSOLUTE_TOLERANCE,
                                 directWrst * CHANNEL_TEST_TWO_QUBIT_WRST_RELATIVE_TOLERANCE));
      EXPECT_NEAR(directAverage, IndependentAverageInfidelity(krausOperators), CHANNEL_TEST_EXACT_TOLERANCE);

      const double recoveredCommonWrst = mixture().GetStrength(directWrst, numQubits);
      const auto regeneratedKraus = mixture().GenerateKrausOperators(recoveredCommonWrst, numQubits);
      EXPECT_NEAR(
          CalculateChannelInfidelity(regeneratedKraus),
          directWrst,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));

      const double resolvedWrst =
          mixture().ResolveChannelInfidelity(directAverage, numQubits, "ChannelInfidelity(AVG)");
      EXPECT_NEAR(
          CalculateAverageChannelInfidelity(mixture().GetKrausOperators(resolvedWrst, numQubits)),
          directAverage,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directAverage * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief JointComposition identifiers preserve order, normalize ratios, and reject malformed inputs.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, JointCompositionNormalizationFactoryAndClone) {
  const std::string canonicalComposition = "2|AmplitudeDamping|1|Unitary(Z)";
  EXPECT_EQ(JointComposition::NormalizeArgumentFormat(" 4 | AmplitudeDamping | 2 | Unitary(z) "), canonicalComposition);
  EXPECT_EQ(JointComposition::NormalizeArgumentFormat("0.2|AmplitudeDamping|0.1|Unitary(Z)"), canonicalComposition);
  EXPECT_EQ(
      JointComposition::NormalizeArgumentFormat("1|Unitary(Z)|2|AmplitudeDamping"), "1|Unitary(Z)|2|AmplitudeDamping");
  EXPECT_EQ(JointComposition::NormalizeArgumentFormat("1|Unitary(Z)|1|Unitary(Z)"), "1|Unitary(Z)|1|Unitary(Z)");
  EXPECT_NE(
      JointComposition::NormalizeArgumentFormat("2|AmplitudeDamping|1|Unitary(Z)"),
      JointComposition::NormalizeArgumentFormat("1|Unitary(Z)|2|AmplitudeDamping"));

  EXPECT_NO_THROW((void)Channel::ConstructChannelIdentifier(
      "JointComposition(1|JointComposition(2|Unitary(X)|1|Unitary(Z))|1|Mixture(1|AmplitudeDamping|1|Depolarizing))"));

  for (const std::string& invalidArgs :
       {std::string(""),
        std::string("1|AmplitudeDamping"),
        std::string("1|AmplitudeDamping|1"),
        std::string("0|AmplitudeDamping|1|Unitary(Z)"),
        std::string("-1|AmplitudeDamping|1|Unitary(Z)"),
        std::string("nan|AmplitudeDamping|1|Unitary(Z)"),
        std::string("inf|AmplitudeDamping|1|Unitary(Z)"),
        std::string("1,AmplitudeDamping,1,Unitary(Z)"),
        std::string("1|UnknownChannel|1|Unitary(Z)"),
        std::string("1|AmplitudeDamping|1|Unitary(Z")}) {
    EXPECT_THROW(JointComposition::NormalizeArgumentFormat(invalidArgs), std::invalid_argument) << invalidArgs;
  }

  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimCompositionFactory");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-1, 7};
  Channel composition("JointComposition(4|AmplitudeDamping|2|Unitary(z))", noiseRange);
  EXPECT_EQ(composition().GetChannelIdentifier(), "JointComposition(" + canonicalComposition + ")");
  EXPECT_EQ(composition().Clone()->GetChannelIdentifier(), composition().GetChannelIdentifier());
  const std::string filesystemIdentifier =
      Channel::ConstructChannelIdentifier(composition().GetChannelIdentifier(), true);
  EXPECT_EQ(filesystemIdentifier.find_first_of("()|"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief One- and two-qubit compositions match direct ordered PTM and state evolution.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, JointCompositionMatchesOrderedChildChannels) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimCompositionDirectConstruction");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 9};
  JointComposition composition("2|AmplitudeDamping|1|Unitary(X)", noiseRange);
  AmplitudeDamping amplitudeDamping("", noiseRange);
  Unitary unitaryX("X", noiseRange);
  ChannelBase& compositionBase = composition;
  constexpr double latentStrength = 1e-3;

  for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
    const auto dampingKraus = amplitudeDamping.GetKrausOperators(2.0 * latentStrength, numQubits);
    const auto unitaryKraus = unitaryX.GetKrausOperators(latentStrength, numQubits);
    EXPECT_NEAR(
        CalculateChannelInfidelity(dampingKraus), 2.0 * latentStrength, 2.0 * CHANNEL_TEST_CHILD_CALIBRATION_TOLERANCE);
    EXPECT_NEAR(CalculateChannelInfidelity(unitaryKraus), latentStrength, CHANNEL_TEST_CHILD_CALIBRATION_TOLERANCE);

    const auto composedKraus = compositionBase.GenerateKrausOperators(latentStrength, numQubits);
    ExpectKrausCompletenessIdentity(
        composedKraus, "JointComposition direct construction", CHANNEL_TEST_MATRIX_TOLERANCE);
    const Eigen::MatrixXd expectedPtm =
        ComputePauliTransferMatrix(dampingKraus) * ComputePauliTransferMatrix(unitaryKraus);
    const Eigen::MatrixXd actualPtm = ComputePauliTransferMatrix(composedKraus);
    EXPECT_TRUE(actualPtm.isApprox(expectedPtm, CHANNEL_TEST_REPRODUCED_SOLVE_TOLERANCE));

    const Eigen::MatrixXcd choi = ConstructChoiFromKraus(composedKraus);
    const Eigen::MatrixXcd hermitianChoi = 0.5 * (choi + choi.adjoint());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> choiSolver(hermitianChoi);
    ASSERT_EQ(choiSolver.info(), Eigen::Success);
    EXPECT_GE(choiSolver.eigenvalues().minCoeff(), -CHANNEL_TEST_MATRIX_TOLERANCE);

    const Eigen::Index dimension = static_cast<Eigen::Index>(std::size_t{1} << numQubits);
    Eigen::VectorXcd state = Eigen::VectorXcd::Zero(dimension);
    state(dimension - 1) = 1.0;
    const Eigen::MatrixXcd rho = state * state.adjoint();
    const Eigen::MatrixXcd expectedState = ApplyChannel(dampingKraus, ApplyChannel(unitaryKraus, rho));
    const Eigen::MatrixXcd actualState = ApplyChannel(composedKraus, rho);
    EXPECT_TRUE(actualState.isApprox(expectedState, CHANNEL_TEST_REPRODUCED_SOLVE_TOLERANCE));

    const double finalWrst = CalculateChannelInfidelity(composedKraus);
    const double finalAverage = CalculateAverageChannelInfidelity(composedKraus);
    const double independentWrst =
        ((numQubits == 1) ? IndependentOneQubitWrst(composedKraus) : IndependentTwoQubitWrst(composedKraus));
    EXPECT_NEAR(
        finalWrst,
        independentWrst,
        (numQubits == 1) ? std::max(
                               CHANNEL_TEST_ONE_QUBIT_WRST_ABSOLUTE_TOLERANCE,
                               finalWrst * CHANNEL_TEST_ONE_QUBIT_WRST_RELATIVE_TOLERANCE)
                         : std::max(
                               CHANNEL_TEST_TWO_QUBIT_WRST_ABSOLUTE_TOLERANCE,
                               finalWrst * CHANNEL_TEST_TWO_QUBIT_WRST_RELATIVE_TOLERANCE));
    EXPECT_NEAR(finalAverage, IndependentAverageInfidelity(composedKraus), CHANNEL_TEST_EXACT_TOLERANCE);

    const auto calibratedKraus = composition.GetKrausOperators(finalWrst, numQubits);
    EXPECT_NEAR(
        CalculateChannelInfidelity(calibratedKraus),
        finalWrst,
        std::max(CHANNEL_TEST_MATRIX_TOLERANCE, finalWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
    const double resolvedWrst = composition.ResolveChannelInfidelity(finalAverage, numQubits, "ChannelInfidelity(AVG)");
    EXPECT_NEAR(
        CalculateAverageChannelInfidelity(composition.GetKrausOperators(resolvedWrst, numQubits)),
        finalAverage,
        std::max(CHANNEL_TEST_MATRIX_TOLERANCE, finalAverage * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
  }
}

////////////////////////////////////////////////////////////
/// @brief JointComposition order is noncommutative and unitary products retain one Kraus operator.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, JointCompositionOrderUnitaryClassificationAndFirstCrossing) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimCompositionUnitaryOrder");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-1, 9};
  JointComposition zxComposition("1|Unitary(Z)|1|Unitary(X)", noiseRange);
  JointComposition xzComposition("1|Unitary(X)|1|Unitary(Z)", noiseRange);
  ChannelBase& zxBase = zxComposition;
  ChannelBase& xzBase = xzComposition;
  constexpr double latentStrength = 1e-2;

  ASSERT_TRUE(zxComposition.IsUnitary());
  ASSERT_TRUE(xzComposition.IsUnitary());
  const auto zxKraus = zxBase.GenerateKrausOperators(latentStrength, 1);
  const auto xzKraus = xzBase.GenerateKrausOperators(latentStrength, 1);
  ASSERT_EQ(zxKraus.size(), 1u);
  ASSERT_EQ(xzKraus.size(), 1u);

  Unitary unitaryZ("Z", noiseRange);
  Unitary unitaryX("X", noiseRange);
  const Eigen::MatrixXcd expectedZx =
      unitaryZ.GetKrausOperators(latentStrength, 1).front() * unitaryX.GetKrausOperators(latentStrength, 1).front();
  EXPECT_TRUE(zxKraus.front().isApprox(expectedZx, CHANNEL_TEST_MATRIX_TOLERANCE));
  EXPECT_FALSE(
      ComputePauliTransferMatrix(zxKraus).isApprox(ComputePauliTransferMatrix(xzKraus), CHANNEL_TEST_SOLVER_TOLERANCE));

  constexpr double targetWrst = 5e-2;
  const double resolvedStrength = zxComposition.GetStrength(targetWrst, 1);
  const auto resolvedKraus = zxBase.GenerateKrausOperators(resolvedStrength, 1);
  EXPECT_NEAR(
      CalculateChannelInfidelity(resolvedKraus), targetWrst, targetWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE);
  for (std::size_t probeIndex = 1; probeIndex < 128; ++probeIndex) {
    const double probeStrength = resolvedStrength * static_cast<double>(probeIndex) / 128.0;
    const double probeMetric = CalculateChannelInfidelity(zxBase.GenerateKrausOperators(probeStrength, 1));
    EXPECT_LT(probeMetric, targetWrst + targetWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief JointComposition integrates with direct simulators and inherited decompositions.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, JointCompositionBackendDecompositionAndNestedIntegration) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimCompositionBackends");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Noise unitaryNoise(
      "JointComposition(1|Unitary(Z)|1|Unitary(X))[CircuitLevel]", noiseRange, "ChannelInfidelity(WRST)");
  Noise nonunitaryNoise(
      "JointComposition(2|AmplitudeDamping|1|Unitary(Z))[CircuitLevel]", noiseRange, "ChannelInfidelity(WRST)");
  EXPECT_FALSE(unitaryNoise.ContainsNonunitaryEffects());
  EXPECT_TRUE(nonunitaryNoise.ContainsNonunitaryEffects());
  EXPECT_NO_THROW((void)unitaryNoise.GetChannel(0)().GetQuestCompMatr(1e-3, 1));
  EXPECT_NO_THROW((void)nonunitaryNoise.GetChannel(0)().GetQuestKrausMap(1e-3, 1));

  const auto quasiDistribution = nonunitaryNoise.GetChannel(0)().GetQuasiDistribution(1e-3, 1);
  const auto samplingDistribution = nonunitaryNoise.GetChannel(0)().GetSamplingDistribution(1e-3, 1);
  EXPECT_FALSE(quasiDistribution.empty());
  EXPECT_FALSE(samplingDistribution.empty());
  EXPECT_NO_THROW((void)nonunitaryNoise.GetChannel(0)().GetQuasiDistribution(1e-3, 1, 0.05));

  Channel nestedMixture("Mixture(1|JointComposition(2|AmplitudeDamping|1|Unitary(Z))|1|Depolarizing)", noiseRange);
  Channel twirledComposition("PauliTwirling(JointComposition(1|Unitary(Z)|1|Unitary(X)))", noiseRange);
  EXPECT_NO_THROW((void)nestedMixture().GetKrausOperators(1e-3, 1));
  EXPECT_NO_THROW((void)twirledComposition().GetKrausOperators(1e-3, 1));

  const CircuitLayout layout = {{{"H", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"JointCompositionBackend", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "JointCompositionBackend"}}}};

  for (const std::pair<std::string, std::string>& backendCase :
       {std::pair<std::string, std::string>{"StateVector", "JointComposition(1|Unitary(Z)|1|Unitary(X))[CircuitLevel]"},
        std::pair<std::string, std::string>{
            "DensityMatrix", "JointComposition(2|AmplitudeDamping|1|Unitary(Z))[CircuitLevel]"}}) {
    Noise backendNoise(backendCase.second, noiseRange, "ChannelInfidelity(WRST)");
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, backendNoise, false, false, backendCase.first);
    backendNoise.localization().Initialize(encoding, backendNoise);
    backendNoise.localization().UpdateNoiseParameter(1e-3, 0);
    backendNoise.localization().ConstructNoiseMap(encoding, backendNoise);
    Simulator simulator(backendCase.first, 1, std::mt19937(76001U));
    EXPECT_NO_THROW(simulator().Evolve({layout}, {}, backendNoise));
  }

  Noise trajectoryNoise(
      "JointComposition(2|AmplitudeDamping|1|Unitary(Z))[CircuitLevel]", noiseRange, "ChannelInfidelity(WRST)");
  Encoding trajectoryEncoding("None");
  trajectoryEncoding().Initialize(circuitLayouts, initObs, trajectoryNoise, false, false, "StateVector");
  trajectoryNoise.localization().Initialize(trajectoryEncoding, trajectoryNoise);
  trajectoryNoise.localization().UpdateNoiseParameter(1e-3, 0);
  trajectoryNoise.localization().ConstructNoiseMap(trajectoryEncoding, trajectoryNoise);
  Simulator trajectorySimulator("StateVector", 1, std::mt19937(76002U));
  EXPECT_NO_THROW(trajectorySimulator().Evolve({layout}, {}, trajectoryNoise));
  EXPECT_NEAR(trajectorySimulator().PeekPauliExpectation({false, {}}), 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Final direct metrics are calibrated across representative composition families.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, JointCompositionMetricVerificationAcrossComponentFamilies) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimCompositionMetricFamilies");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-1, 7};
  const std::vector<std::pair<std::string, bool>> cases = {
      {"JointComposition(2|AmplitudeDamping|1|Unitary(Z))", false},
      {"JointComposition(1|Depolarizing|2|Unitary(Z))", false},
      {"JointComposition(1|Nonunitary(2|0)|1|Unitary(Z))", false},
      {"JointComposition(1|Unitary(Z)|1|Unitary(X))", true},
      {"JointComposition(1|Mixture(1|AmplitudeDamping|1|Depolarizing)|1|Unitary(Y))", false}};

  constexpr double requestedWrst = 1e-3;
  for (const auto& [identifier, expectedUnitary] : cases) {
    SCOPED_TRACE(identifier);
    Channel composition(identifier, noiseRange);
    EXPECT_EQ(composition().IsUnitary(), expectedUnitary) << identifier;
    for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
      SCOPED_TRACE(::testing::Message() << "qubits=" << numQubits);
      const auto krausOperators = composition().GetKrausOperators(requestedWrst, numQubits);
      ExpectKrausCompletenessIdentity(krausOperators, identifier, CHANNEL_TEST_MATRIX_TOLERANCE);
      const double directWrst = CalculateChannelInfidelity(krausOperators);
      const double directAverage = CalculateAverageChannelInfidelity(krausOperators);
      EXPECT_NEAR(
          directWrst,
          requestedWrst,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, requestedWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
      EXPECT_NEAR(directAverage, IndependentAverageInfidelity(krausOperators), CHANNEL_TEST_EXACT_TOLERANCE);
      const double independentWrst =
          ((numQubits == 1) ? IndependentOneQubitWrst(krausOperators) : IndependentTwoQubitWrst(krausOperators));
      const double tolerance =
          ((numQubits == 1) ? std::max(2e-8, directWrst * 2e-3) : std::max(2e-6, directWrst * 2e-2));
      std::ostringstream diagnostic;
      if (!std::isfinite(directWrst) || !std::isfinite(independentWrst) ||
          std::abs(directWrst - independentWrst) > tolerance) {
        diagnostic << std::setprecision(17);
        for (std::size_t k = 0; k < krausOperators.size(); ++k) {
          diagnostic << "\nKraus " << k << ":\n" << krausOperators[k] << '\n';
        }
      }
      EXPECT_NEAR(directWrst, independentWrst, tolerance) << diagnostic.str();
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary identifiers normalize locally and register through the channel factory.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryArgumentNormalizationAndFactoryRegistration) {
  EXPECT_EQ(NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat(" 2 | 03 "), "2|3");
  EXPECT_EQ(NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|PI/2"), "2|3");
  EXPECT_EQ(NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|0.5pi"), "2|3");
  EXPECT_EQ(NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|1.5707963267948966"), "2|3");
  EXPECT_EQ(NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|PI/4"), "2|3|0.7853981633974483");
  EXPECT_EQ(NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|2PI/3"), "2|3|2.0943951023931953");

  for (const std::string& invalidArgs :
       {std::string("1|0"),
        std::string("0|0"),
        std::string("2.5|0"),
        std::string("2"),
        std::string("2|-1"),
        std::string("2|0|0"),
        std::string("2|0|-0.1"),
        std::string("2|0|3.2"),
        std::string("2|0|nan"),
        std::string("2|0|inf"),
        std::string("2|0|PI/0"),
        std::string("2|0|PI*0.5"),
        std::string("2|0|PI/2|0.9"),
        std::string("2,0,PI/2")}) {
    EXPECT_THROW(NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat(invalidArgs), std::invalid_argument)
        << invalidArgs;
  }

  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimDilutedUnitaryFactory");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-2, 7};
  Channel channel("NonunitaryWithDilutedUnitaryKraus(3|74001|PI/4)", noiseRange);
  EXPECT_EQ(channel().GetChannelIdentifier(), "NonunitaryWithDilutedUnitaryKraus(3|74001|0.7853981633974483)");
  EXPECT_EQ(channel().Clone()->GetChannelIdentifier(), channel().GetChannelIdentifier());

  Channel nestedMixture("Mixture(1|Depolarizing|1|NonunitaryWithDilutedUnitaryKraus(3|74001|PI/4))", noiseRange);
  EXPECT_NE(
      nestedMixture().GetChannelIdentifier().find("NonunitaryWithDilutedUnitaryKraus(3|74001|0.7853981633974483)"),
      std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary angle variants share the axes their count and index determine, another index gives other
/// axes, and clearing the base channel removes its variant caches and regenerates the same axes.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryAxesAreIndexedAndRegeneratedIdentically) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimDilutedUnitaryAxes");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-2, 7};
  const std::string baseArgs = "3|74002";
  constexpr std::size_t branchCount = 3;
  // At full dilution strength each Kraus operator is U_i / sqrt(n) with U_i = cos(a/2) I - i sin(a/2) n_i.sigma.
  const auto ExtractAxes = [](const ChannelBase& channel, double angle) {
    const auto kraus = channel.GenerateKrausOperators(1.0, 1);
    const std::array<Eigen::MatrixXcd, 3> paulis = {X, Y, Z};
    std::vector<Eigen::Vector3d> axes;
    for (std::size_t index = 0; index < branchCount; ++index) {
      const Eigen::MatrixXcd unitary = kraus.at(index) * std::sqrt(static_cast<double>(branchCount));
      Eigen::Vector3d axis;
      for (std::size_t component = 0; component < paulis.size(); ++component) {
        axis(static_cast<Eigen::Index>(component)) =
            (std::complex<double>(0.0, 1.0) * (paulis[component] * unitary).trace()).real() /
            (2.0 * std::sin(angle / 2.0));
      }
      axes.push_back(axis);
    }
    return axes;
  };

  NonunitaryWithDilutedUnitaryKraus defaultAngle(baseArgs, noiseRange);
  const auto originalAxes = ExtractAxes(defaultAngle, M_PI / 2.0);
  for (const auto& axis : originalAxes) {
    EXPECT_NEAR(axis.norm(), 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
  }

  NonunitaryWithDilutedUnitaryKraus quarterTurn("3|74002|PI/4", noiseRange);
  const auto quarterTurnAxes = ExtractAxes(quarterTurn, M_PI / 4.0);
  for (std::size_t index = 0; index < branchCount; ++index) {
    EXPECT_TRUE(quarterTurnAxes[index].isApprox(originalAxes[index], CHANNEL_TEST_EXACT_TOLERANCE)) << index;
  }
  ChannelBase& quarterTurnBase = quarterTurn;
  const auto lowGamma = quarterTurnBase.GenerateKrausOperators(0.25, 1);
  const auto highGamma = quarterTurnBase.GenerateKrausOperators(0.81, 1);
  ASSERT_EQ(lowGamma.size(), 4u);
  ASSERT_EQ(highGamma.size(), 4u);
  for (std::size_t index = 0; index < 3; ++index) {
    EXPECT_TRUE(
        (lowGamma[index] / std::sqrt(0.25)).isApprox(highGamma[index] / std::sqrt(0.81), CHANNEL_TEST_EXACT_TOLERANCE));
  }

  NonunitaryWithDilutedUnitaryKraus reloaded("3|74002|PI/3", noiseRange);
  const auto reloadedAxes = ExtractAxes(reloaded, M_PI / 3.0);
  for (std::size_t index = 0; index < branchCount; ++index) {
    EXPECT_TRUE(reloadedAxes[index].isApprox(originalAxes[index], CHANNEL_TEST_EXACT_TOLERANCE)) << index;
  }

  const std::string otherArgs = "3|74003";
  NonunitaryWithDilutedUnitaryKraus otherIndex(otherArgs, noiseRange);
  const auto otherAxes = ExtractAxes(otherIndex, M_PI / 2.0);
  double largestAxisDifference = 0.0;
  for (std::size_t index = 0; index < branchCount; ++index) {
    largestAxisDifference = std::max(largestAxisDifference, (otherAxes[index] - originalAxes[index]).norm());
  }
  EXPECT_GT(largestAxisDifference, CHANNEL_TEST_DISTINCT_DEFINITION_THRESHOLD)
      << "A different index should give different axes";

  const double cachedInfidelity = CalculateChannelInfidelity(lowGamma);
  EXPECT_NO_THROW((void)quarterTurn.GetKrausOperators(cachedInfidelity, 1));
  const std::filesystem::path thetaCacheDirectory = GetChannelDir() / quarterTurn.GetChannelIdentifier(true);
  const std::filesystem::path otherIndexDirectory = GetChannelDir() / otherIndex.GetChannelIdentifier(true);
  ASSERT_TRUE(std::filesystem::exists(thetaCacheDirectory));
  ASSERT_TRUE(std::filesystem::exists(otherIndexDirectory));

  const auto priorClearDataTargets = CLEAR_DATA_TARGETS;
  CLEAR_DATA_TARGETS = {defaultAngle.GetChannelIdentifier()};
  NonunitaryWithDilutedUnitaryKraus regenerated(baseArgs, noiseRange);
  CLEAR_DATA_TARGETS = priorClearDataTargets;

  const auto regeneratedAxes = ExtractAxes(regenerated, M_PI / 2.0);
  for (std::size_t index = 0; index < branchCount; ++index) {
    EXPECT_EQ((regeneratedAxes[index] - originalAxes[index]).norm(), 0.0) << index;
  }
  EXPECT_TRUE(std::filesystem::exists(otherIndexDirectory));
  EXPECT_FALSE(std::filesystem::exists(thetaCacheDirectory));
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary endpoint, CPTP, PTM, and fixed-branch properties hold for both arities.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryKrausConstructionMatchesIdentityDilution) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimDilutedUnitaryConstruction");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-2, 7};
  const std::vector<std::string> arguments = {"2|74004|PI/8", "3|74005|1", "5|74006", "2|74007|PI"};

  for (const std::string& args : arguments) {
    NonunitaryWithDilutedUnitaryKraus channel(args, noiseRange);
    ChannelBase& channelBase = channel;
    const std::size_t branchCount = static_cast<std::size_t>(std::stoull(args));
    for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
      const auto fullChannel = channelBase.GenerateKrausOperators(1.0, numQubits);
      ASSERT_EQ(fullChannel.size(), branchCount);
      const Eigen::MatrixXd fullPtm = ComputePauliTransferMatrix(fullChannel);
      const Eigen::Index ptmDimension = Eigen::Index{1} << (2 * numQubits);
      const Eigen::MatrixXd identityPtm = Eigen::MatrixXd::Identity(ptmDimension, ptmDimension);

      for (const double gamma : {0.0, 1e-8, 0.1, 0.5, 1.0}) {
        SCOPED_TRACE("args=" + args + " numQubits=" + std::to_string(numQubits) + " gamma=" + std::to_string(gamma));
        const auto krausOperators = channelBase.GenerateKrausOperators(gamma, numQubits);
        const std::size_t expectedCount = ((gamma == 0.0) ? 1u : (gamma == 1.0) ? branchCount : branchCount + 1);
        ASSERT_EQ(krausOperators.size(), expectedCount);
        ExpectKrausCompletenessIdentity(
            krausOperators, args + " gamma=" + std::to_string(gamma), CHANNEL_TEST_MATRIX_TOLERANCE);
        for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
          EXPECT_TRUE(krausOperator.allFinite());
          EXPECT_EQ(krausOperator.rows(), Eigen::Index{1} << numQubits);
          EXPECT_EQ(krausOperator.cols(), Eigen::Index{1} << numQubits);
        }

        const Eigen::MatrixXd expectedPtm = (1.0 - gamma) * identityPtm + gamma * fullPtm;
        const Eigen::MatrixXd actualPtm = ComputePauliTransferMatrix(krausOperators);
        EXPECT_LE((actualPtm - expectedPtm).cwiseAbs().maxCoeff(), CHANNEL_TEST_MATRIX_TOLERANCE);
        if (gamma > 0.0) {
          for (std::size_t index = 0; index < branchCount; ++index) {
            EXPECT_TRUE(
                (krausOperators[index] / std::sqrt(gamma)).isApprox(fullChannel[index], CHANNEL_TEST_EXACT_TOLERANCE));
          }
        }
      }
    }

    EXPECT_THROW(channelBase.GenerateKrausOperators(-0.1, 1), std::invalid_argument);
    EXPECT_THROW(channelBase.GenerateKrausOperators(1.1, 1), std::invalid_argument);
    EXPECT_THROW(channelBase.GenerateKrausOperators(0.5, 3), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Direct WRST/AVG metrics, gamma linearity, and API round trips agree independently.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryDirectMetricsAndResolverRoundTrips) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimDilutedUnitaryMetrics");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-10, 1.0, 13};
  const std::vector<std::pair<std::string, std::size_t>> cases = {
      {"2|74008|PI/8", 1}, {"3|74009", 1}, {"3|74010|1", 2}, {"5|74011|PI", 2}};

  for (const auto& [args, numQubits] : cases) {
    NonunitaryWithDilutedUnitaryKraus channel(args, noiseRange);
    ChannelBase& channelBase = channel;
    const auto fullKraus = channelBase.GenerateKrausOperators(1.0, numQubits);
    const double independentFullWrst =
        ((numQubits == 1) ? IndependentOneQubitWrst(fullKraus) : IndependentTwoQubitWrst(fullKraus));
    const double independentFullAverage = IndependentAverageInfidelity(fullKraus);

    for (const double gamma : {1e-8, 0.1, 0.5, 1.0}) {
      SCOPED_TRACE("args=" + args + " numQubits=" + std::to_string(numQubits) + " gamma=" + std::to_string(gamma));
      const auto rawKraus = channelBase.GenerateKrausOperators(gamma, numQubits);
      const double directWrst = CalculateChannelInfidelity(rawKraus);
      const double independentWrst =
          ((numQubits == 1) ? IndependentOneQubitWrst(rawKraus) : IndependentTwoQubitWrst(rawKraus));
      const double directAverage = CalculateAverageChannelInfidelity(rawKraus);
      const double independentAverage = IndependentAverageInfidelity(rawKraus);
      const double wrstTolerance =
          ((numQubits == 1) ? std::max(2e-8, directWrst * 2e-3) : std::max(2e-6, directWrst * 2e-2));

      EXPECT_NEAR(directWrst, independentWrst, wrstTolerance);
      EXPECT_NEAR(directAverage, independentAverage, CHANNEL_TEST_EXACT_TOLERANCE);
      EXPECT_NEAR(
          independentWrst,
          gamma * independentFullWrst,
          (numQubits == 1) ? CHANNEL_TEST_ONE_QUBIT_WRST_ABSOLUTE_TOLERANCE
                           : CHANNEL_TEST_TWO_QUBIT_WRST_ABSOLUTE_TOLERANCE);
      EXPECT_NEAR(independentAverage, gamma * independentFullAverage, CHANNEL_TEST_EXACT_TOLERANCE);

      const double recoveredGamma = channel.GetStrength(directWrst, numQubits);
      const auto recoveredKraus = channelBase.GenerateKrausOperators(recoveredGamma, numQubits);
      EXPECT_NEAR(
          CalculateChannelInfidelity(recoveredKraus),
          directWrst,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directWrst * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));

      const double resolvedWrst = channel.ResolveChannelInfidelity(directAverage, numQubits, "ChannelInfidelity(AVG)");
      EXPECT_NEAR(
          CalculateAverageChannelInfidelity(channel.GetKrausOperators(resolvedWrst, numQubits)),
          directAverage,
          std::max(CHANNEL_TEST_MATRIX_TOLERANCE, directAverage * CHANNEL_TEST_METRIC_RELATIVE_TOLERANCE));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The worst-case infidelity search reaches the lower bound a feasible witness state gives for a fixed CPTP map.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, FixedDifficultChannelWrstReachesWitnessBound) {
  using Complex = std::complex<double>;
  std::vector<Eigen::MatrixXcd> kraus(2, Eigen::MatrixXcd(4, 4));
  kraus[0] << Complex(0.99938841569848191, -0.019990433776219608),
      Complex(6.8709283789122365e-05, -0.00017298919560554122),
      Complex(-0.00028124532656649711, -2.0316453827757922e-05),
      Complex(-1.5267817998558843e-06, -4.7654980204345908e-05),
      Complex(6.8709283789111157e-05, 0.00017298919560557714), Complex(0.99954970470306459, 0.019993659986484114),
      Complex(3.628080002372521e-05, 9.3813465644059042e-05), Complex(0.00014672892255674538, 7.1958779259395934e-05),
      Complex(-0.00028020791884160711, 3.1547016184184155e-05),
      Complex(3.6280800023715743e-05, -9.3813465644097477e-05), Complex(0.9992945789005514, -0.019988556789989499),
      Complex(0.00018920231373926273, -1.3322422631401051e-05),
      Complex(-1.5267817998307431e-06, 4.7654980204319582e-05),
      Complex(0.00014948913874035006, -6.6033627992180348e-05), Complex(0.00018920231373918364, 1.3322422631390837e-05),
      Complex(0.9994671389430887, 0.019992008451074);
  kraus[1] << Complex(0.00075585365187698914, -0.022777849317273412),
      Complex(0.0057899934281861682, 0.0047784390757484932), Complex(-0.005336212529680316, -0.0048054655639839057),
      Complex(0.011887156206765042, -0.0036143544422882839), Complex(0.00065840018950440876, 0.0075043895795403812),
      Complex(0.0052398902271112106, -0.011046553665041446), Complex(-0.0031043396817239492, 0.019065014162308384),
      Complex(-0.0069951402216017504, 0.0023823731676675679), Complex(0.0003128792669823026, 0.0064512018847627797),
      Complex(-0.011308560681244664, 0.0013341631641885191), Complex(-0.0047479591691323361, -0.00076815458826910081),
      Complex(0.011861321971641128, 0.0085729690396237571), Complex(0.0015367715342489196, 0.014241911384791289),
      Complex(-0.012286764700454558, 0.0037551954981302842), Complex(-0.0052841656781467171, 0.023128805319150833),
      Complex(0.0093971541424376862, -0.012418688450941916);
  ExpectKrausCompletenessIdentity(kraus, "fixed_difficult_channel", CHANNEL_TEST_EXACT_TOLERANCE);
  const double calculated = CalculateChannelInfidelity(kraus);
  const double independent = IndependentTwoQubitWrst(kraus);
  Eigen::VectorXcd witness(4);
  witness << Complex(-0.37222207288645331, -0.31622870644381151), Complex(-0.3110863325122093, 0.37953193846482364),
      Complex(-0.58072843341284042, -0.26968902859677363), Complex(0.236661687638102, -0.23376162039758402);
  witness.normalize();
  // A feasible witness state gives a lower bound on the worst-case infidelity.
  const double witnessedInfidelity = PureStateInfidelity(kraus, witness);
  EXPECT_NEAR(witnessedInfidelity, 0.0018709053248309182, CHANNEL_TEST_WITNESS_TOLERANCE);
  EXPECT_GE(calculated + CHANNEL_TEST_WRST_EVALUATION_TOLERANCE, witnessedInfidelity);
  EXPECT_GE(calculated + CHANNEL_TEST_WRST_EVALUATION_TOLERANCE, independent);
  EXPECT_NEAR(calculated, independent, CHANNEL_TEST_TWO_QUBIT_WRST_ABSOLUTE_TOLERANCE);
  EXPECT_NEAR(
      CalculateChannelInfidelity(ComputePauliTransferMatrix(kraus)),
      calculated,
      CHANNEL_TEST_WRST_EVALUATION_TOLERANCE);
  EXPECT_DOUBLE_EQ(CalculateChannelInfidelity(kraus), calculated);
}

////////////////////////////////////////////////////////////
/// @brief Fixed one- and two-qubit channel maps agree with independent WRST evaluation.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, FixedChannelCorpusMatchesIndependentWrst) {
  const Eigen::MatrixXcd identity1 = Eigen::MatrixXcd::Identity(2, 2);
  const Eigen::MatrixXcd pauliX = (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 1.0, 0.0).finished();
  const Eigen::MatrixXcd pauliY =
      (Eigen::MatrixXcd(2, 2) << 0.0, std::complex<double>(0.0, -1.0), std::complex<double>(0.0, 1.0), 0.0).finished();
  const Eigen::MatrixXcd pauliZ = (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, -1.0).finished();
  const Eigen::MatrixXcd identity2 = Eigen::MatrixXcd::Identity(4, 4);

  const auto BuildRotation = [](const Eigen::MatrixXcd& generator, double angle) {
    return std::cos(angle / 2.0) * Eigen::MatrixXcd::Identity(generator.rows(), generator.cols()) -
        std::complex<double>(0.0, 1.0) * std::sin(angle / 2.0) * generator;
  };

  const Eigen::MatrixXcd oneQubitAxis = (pauliX + 2.0 * pauliY + 3.0 * pauliZ) / std::sqrt(14.0);
  const Eigen::MatrixXcd correlatedXX = Eigen::kroneckerProduct(pauliX, pauliX).eval();
  const Eigen::MatrixXcd correlatedYZ = Eigen::kroneckerProduct(pauliY, pauliZ).eval();

  const double damping = 0.1;
  const std::vector<Eigen::MatrixXcd> amplitudeDamping = {
      (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, std::sqrt(1.0 - damping)).finished(),
      (Eigen::MatrixXcd(2, 2) << 0.0, std::sqrt(damping), 0.0, 0.0).finished()};
  const std::vector<Eigen::MatrixXcd> twoQubitAmplitudeDamping = ExtendChannel(amplitudeDamping, 2);

  std::vector<Eigen::MatrixXcd> dampedUnitaryMixture;
  for (const Eigen::MatrixXcd& krausOperator : twoQubitAmplitudeDamping) {
    dampedUnitaryMixture.push_back(std::sqrt(0.7) * krausOperator);
  }
  dampedUnitaryMixture.push_back(std::sqrt(0.3) * BuildRotation(correlatedYZ, 0.4));

  const std::vector<std::pair<std::string, std::vector<Eigen::MatrixXcd>>> cases = {
      {"one_qubit_unitary", {BuildRotation(oneQubitAxis, 0.3)}},
      {"one_qubit_depolarizing",
       {std::sqrt(0.9) * identity1,
        std::sqrt(0.1 / 3.0) * pauliX,
        std::sqrt(0.1 / 3.0) * pauliY,
        std::sqrt(0.1 / 3.0) * pauliZ}},
      {"one_qubit_amplitude_damping", amplitudeDamping},
      {"two_qubit_correlated_unitary", {BuildRotation(correlatedXX, 0.3)}},
      {"two_qubit_amplitude_damping", twoQubitAmplitudeDamping},
      {"two_qubit_random_unitary",
       {std::sqrt(0.7) * BuildRotation(correlatedXX, 0.7), std::sqrt(0.3) * BuildRotation(correlatedYZ, 0.2)}},
      {"two_qubit_diluted_unitary",
       {std::sqrt(0.9) * identity2,
        std::sqrt(0.05) * BuildRotation(correlatedXX, M_PI),
        std::sqrt(0.05) * BuildRotation(correlatedYZ, M_PI / 2.0)}},
      {"two_qubit_damped_unitary_mixture", dampedUnitaryMixture}};

  for (const auto& [label, krausOperators] : cases) {
    SCOPED_TRACE(label);
    const double directInfidelity = CalculateChannelInfidelity(krausOperators);
    for (std::size_t repetition = 0; repetition < 5; ++repetition) {
      EXPECT_NEAR(CalculateChannelInfidelity(krausOperators), directInfidelity, CHANNEL_TEST_EXACT_TOLERANCE)
          << "repetition=" << repetition;
    }
    const double independentInfidelity =
        ((krausOperators.front().rows() == 2) ? IndependentOneQubitWrst(krausOperators)
                                              : IndependentTwoQubitWrst(krausOperators));
    const double tolerance =
        ((krausOperators.front().rows() == 2) ? std::max(2e-8, directInfidelity * 2e-3)
                                              : std::max(2e-6, directInfidelity * 2e-2));

    EXPECT_NEAR(directInfidelity, independentInfidelity, tolerance);
  }
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary channels support density-matrix evolution and normalized statevector trajectories.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryBackendIntegration) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimDilutedUnitaryBackends");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  const std::string noiseIdentifier = "NonunitaryWithDilutedUnitaryKraus(2|74012|PI/4)[CircuitLevel]";
  Noise noise(noiseIdentifier, noiseRange, "ChannelInfidelity(WRST)");
  ASSERT_TRUE(noise.ContainsNonunitaryEffects());
  ASSERT_EQ(noise.GetChannelCount(), 1u);
  EXPECT_NO_THROW((void)noise.GetChannel(0)().GetQuestKrausMap(1e-3, 1));

  const CircuitLayout layout = {{{"H", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"DilutedBackend", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "DilutedBackend"}}}};

  for (const std::string& simulatorIdentifier : {std::string("DensityMatrix"), std::string("StateVector")}) {
    Noise backendNoise(noiseIdentifier, noiseRange, "ChannelInfidelity(WRST)");
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, backendNoise, false, false, simulatorIdentifier);
    backendNoise.localization().Initialize(encoding, backendNoise);
    backendNoise.localization().UpdateNoiseParameter(1e-3, 0);
    backendNoise.localization().ConstructNoiseMap(encoding, backendNoise);

    Simulator simulator(simulatorIdentifier, 1, std::mt19937(74012U));
    ASSERT_NO_THROW(simulator().Evolve({layout}, {}, backendNoise));
    EXPECT_NEAR(simulator().PeekPauliExpectation({false, {}}), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE);
    const double expectation = simulator().PeekPauliExpectation({false, {{{0}, 'Z'}}});
    EXPECT_TRUE(std::isfinite(expectation));
    EXPECT_LE(std::abs(expectation), 1.0 + CHANNEL_TEST_MATRIX_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Stochastic stabilizer identifiers normalize and construct through the factory, twirling, and mixture
/// wrappers.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, NormalizationFactoryCloneAndWrappers) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimStochasticStabilizerFactory");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-2, 5};

  EXPECT_EQ(StochasticStabilizer::NormalizeArgumentFormat(" 1 | 0 "), "1|0");
  EXPECT_EQ(StochasticStabilizer::NormalizeArgumentFormat("2|4|2|2|2"), "2|4");
  EXPECT_EQ(StochasticStabilizer::NormalizeArgumentFormat("2|4|4|2|10"), "2|4|2|1|5");
  EXPECT_EQ(Channel::ConstructChannelIdentifier("StochasticStabilizer(2|4|4|2|10)"), "StochasticStabilizer(2|4|2|1|5)");
  EXPECT_EQ(
      Channel::ConstructChannelIdentifier("StochasticStabilizer(2|4|4|2|10)", true), "StochasticStabilizer_2_4_2_1_5_");

  for (const std::string& invalidArgs :
       {std::string(""),
        std::string("0|0"),
        std::string("30|0"),
        std::string("1|-1"),
        std::string("one|0"),
        std::string("1|0|0|0|0"),
        std::string("1|0|1|1"),
        std::string("1|0|1|1|1|1"),
        std::string("1,0")}) {
    EXPECT_THROW(StochasticStabilizer::NormalizeArgumentFormat(invalidArgs), std::invalid_argument) << invalidArgs;
  }

  Channel channel("StochasticStabilizer(1|95000)", noiseRange);
  EXPECT_EQ(channel().GetChannelIdentifier(), "StochasticStabilizer(1|95000)");
  EXPECT_EQ(channel().Clone()->GetChannelIdentifier(), channel().GetChannelIdentifier());
  EXPECT_FALSE(channel().IsUnitary());
  EXPECT_TRUE(channel().HasParameterIndependentConditionalDistribution(1));
  EXPECT_TRUE(channel().HasParameterIndependentConditionalDistribution(2));

  Channel twirled("PauliTwirling(StochasticStabilizer(1|95000))", noiseRange);
  Channel mixture("Mixture(1|Depolarizing|1|StochasticStabilizer(1|95000))", noiseRange);
  EXPECT_NO_THROW((void)twirled().GetKrausOperators(1e-3, 1));
  EXPECT_NO_THROW((void)mixture().GetKrausOperators(1e-3, 1));
}

////////////////////////////////////////////////////////////
/// @brief Indexed ensembles have positive simplex weights shared across ratio variants, another index gives another
/// ensemble, and clearing the base channel removes its variant caches and regenerates the same ensemble.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, IndexedEnsemblesAndTargetedInvalidation) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimStochasticStabilizerEnsembles");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-9, 1e-2, 5};

  for (const std::size_t count : {std::size_t{1}, std::size_t{2}, std::size_t{29}}) {
    const std::size_t index = 95010 + count;
    StochasticStabilizer channel(std::to_string(count) + "|" + std::to_string(index), noiseRange);
    const auto ratios = TestChannelImplementationsConditionalRatios(channel, 1);
    ASSERT_EQ(ratios.size(), count);
    double sum = 0.0;
    for (const auto& [label, weight] : ratios) {
      EXPECT_NE(label, "I");
      EXPECT_TRUE(GetStabilizerChannelPTMs(1).contains(label));
      EXPECT_GT(weight, 0.0);
      EXPECT_TRUE(std::isfinite(weight));
      sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
  }

  const std::string baseArgs = "3|95040";
  StochasticStabilizer baseChannel(baseArgs, noiseRange);
  const auto originalRatios = TestChannelImplementationsConditionalRatios(baseChannel, 1);

  StochasticStabilizer weightedChannel(baseArgs + "|2|1|5", noiseRange);
  const std::filesystem::path weightedDirectory = GetChannelDir() / weightedChannel.GetChannelIdentifier(true);
  ASSERT_TRUE(std::filesystem::exists(weightedDirectory));
  EXPECT_EQ(TestChannelImplementationsConditionalRatios(weightedChannel, 1), originalRatios);
  StochasticStabilizer proportionalChannel(baseArgs + "|4|2|10", noiseRange);
  EXPECT_EQ(proportionalChannel.GetChannelIdentifier(), weightedChannel.GetChannelIdentifier());
  EXPECT_EQ(TestChannelImplementationsConditionalRatios(proportionalChannel, 1), originalRatios);

  StochasticStabilizer differentIndexChannel("3|95041", noiseRange);
  const std::filesystem::path differentIndexDirectory =
      GetChannelDir() / differentIndexChannel.GetChannelIdentifier(true);
  EXPECT_NE(TestChannelImplementationsConditionalRatios(differentIndexChannel, 1), originalRatios);

  const auto priorClearDataTargets = CLEAR_DATA_TARGETS;
  CLEAR_DATA_TARGETS = {"StochasticStabilizer(3|95040)"};
  StochasticStabilizer regeneratedVariant(baseArgs + "|2|1|5", noiseRange);
  CLEAR_DATA_TARGETS = priorClearDataTargets;
  EXPECT_FALSE(std::filesystem::exists(weightedDirectory));
  EXPECT_TRUE(std::filesystem::exists(differentIndexDirectory));
  EXPECT_EQ(TestChannelImplementationsConditionalRatios(regeneratedVariant, 1), originalRatios);
}

////////////////////////////////////////////////////////////
/// @brief Direct one- and two-qubit distributions are CPTP, nonnegative, and metric-correct.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, QuasiDistributionsKrausAndMetricResolution) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimStochasticStabilizerMathematics");
  const std::vector<double> targets = {1e-12, 1e-6, 1e-2};
  const std::tuple<double, double, std::size_t> noiseRange = {targets.front(), targets.back(), targets.size()};
  StochasticStabilizer channel("3|95050|2|1|5", noiseRange);

  for (const std::size_t numQubits : {std::size_t{1}, std::size_t{2}}) {
    std::unordered_map<std::string, double> referenceConditionalDistribution;
    for (const double target : targets) {
      SCOPED_TRACE("arity=" + std::to_string(numQubits) + ", target=" + ToScientificString(target));
      const auto quasiDistribution = channel.GetQuasiDistribution(target, numQubits);
      const auto& samplingDistribution = channel.GetSamplingDistribution(target, numQubits);
      EXPECT_EQ(samplingDistribution, quasiDistribution);

      double probabilitySum = 0.0;
      double negativity = 0.0;
      for (const auto& [label, probability] : quasiDistribution) {
        EXPECT_TRUE(GetStabilizerChannelPTMs(numQubits).contains(label));
        EXPECT_TRUE(std::isfinite(probability));
        EXPECT_GE(probability, 0.0);
        probabilitySum += probability;
        if (probability < 0.0) {
          negativity += -probability;
        }
      }
      EXPECT_NEAR(probabilitySum, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
      EXPECT_DOUBLE_EQ(negativity, 0.0);

      double nonidentityProbability = 0.0;
      for (const auto& [label, probability] : quasiDistribution) {
        if (label != "I") {
          nonidentityProbability += probability;
        }
      }
      ASSERT_GT(nonidentityProbability, 0.0);
      std::unordered_map<std::string, double> conditionalDistribution;
      for (const auto& [label, probability] : quasiDistribution) {
        if (label != "I") {
          conditionalDistribution[label] = probability / nonidentityProbability;
        }
      }
      if (referenceConditionalDistribution.empty()) {
        referenceConditionalDistribution = conditionalDistribution;
      } else {
        ASSERT_EQ(conditionalDistribution.size(), referenceConditionalDistribution.size());
        for (const auto& [label, probability] : conditionalDistribution) {
          ASSERT_TRUE(referenceConditionalDistribution.contains(label));
          EXPECT_NEAR(
              probability, referenceConditionalDistribution.at(label), CHANNEL_TEST_CONDITIONAL_DISTRIBUTION_TOLERANCE);
        }
      }

      const auto krausOperators = channel.GetKrausOperators(target, numQubits);
      ASSERT_FALSE(krausOperators.empty());
      const Eigen::Index krausDimension = krausOperators.front().rows();
      Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(krausDimension, krausDimension);
      for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
        ASSERT_EQ(krausOperator.rows(), krausDimension);
        ASSERT_EQ(krausOperator.cols(), krausDimension);
        ASSERT_TRUE(krausOperator.allFinite());
        completeness += krausOperator.adjoint() * krausOperator;
      }
      EXPECT_TRUE(completeness.isApprox(
          Eigen::MatrixXcd::Identity(krausDimension, krausDimension), CHANNEL_TEST_MATRIX_TOLERANCE));
      Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(
          static_cast<Eigen::Index>(std::pow(4, numQubits)), static_cast<Eigen::Index>(std::pow(4, numQubits)));
      for (const auto& [label, probability] : quasiDistribution) {
        reconstructedPTM += probability * GetStabilizerChannelPTMs(numQubits).at(label);
      }
      EXPECT_TRUE(reconstructedPTM.isApprox(ComputePauliTransferMatrix(krausOperators), CHANNEL_TEST_MATRIX_TOLERANCE));

      const double achievedWrst = CalculateChannelInfidelity(krausOperators);
      const double wrstTolerance =
          std::max(4096.0 * std::numeric_limits<double>::epsilon(), target * ((numQubits == 1) ? 2e-3 : 2e-2));
      EXPECT_NEAR(achievedWrst, target, wrstTolerance);

      const double resolvedWrst = channel.ResolveChannelInfidelity(target, numQubits, "ChannelInfidelity(AVG)");
      const double achievedAverage =
          CalculateAverageChannelInfidelity(channel.GetKrausOperators(resolvedWrst, numQubits));
      EXPECT_NEAR(
          achievedAverage,
          target,
          std::max(CHANNEL_TEST_RESOLUTION_ABSOLUTE_FLOOR, target * CHANNEL_TEST_RESOLUTION_RELATIVE_TOLERANCE));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Optional two-qubit ratios omit zero-valued families and retain direct probabilities.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, TwoQubitFamilyRatiosAndZeroFamilies) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimStochasticStabilizerFamilies");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-2, 4};
  constexpr double target = 1e-3;
  constexpr std::size_t count = 3;
  const std::string baseArgs = "3|95060";
  StochasticStabilizer baseChannel(baseArgs, noiseRange);
  const auto ratios = TestChannelImplementationsConditionalRatios(baseChannel, 1);
  ASSERT_EQ(ratios.size(), count);

  const auto BuildLocalLabel = [](const std::string& label, bool left) {
    if (!label.empty() && label.front() == 'R') {
      const char axis = label.back();
      const bool negative = (label.size() > 1 && label[1] == '_');
      if (left) {
        return std::string(negative ? "R_" : "R") + axis + "I";
      }
      return std::string(negative ? "R_I" : "RI") + axis;
    }
    return left ? label + "|I" : "I|" + label;
  };

  StochasticStabilizer rightOnly(baseArgs + "|0|1|0", noiseRange);
  const auto rightDistribution = rightOnly.GetQuasiDistribution(target, 2);
  ASSERT_EQ(rightDistribution.size(), count + 1);
  for (const auto& [label, ratio] : ratios) {
    (void)ratio;
    EXPECT_TRUE(rightDistribution.contains(BuildLocalLabel(label, false)));
    EXPECT_FALSE(rightDistribution.contains(BuildLocalLabel(label, true)));
  }

  // Each selected label maps to one correlated label containing it, so the correlated-only conditional ratios are
  // the selected ratios summed over shared correlated labels.
  StochasticStabilizer correlatedOnly(baseArgs + "|0|0|1", noiseRange);
  const auto correlatedRatios = TestChannelImplementationsConditionalRatios(correlatedOnly, 2);
  ASSERT_FALSE(correlatedRatios.empty());
  ASSERT_LE(correlatedRatios.size(), count);
  const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
  double correlatedRatioSum = 0.0;
  for (const auto& [twoQubitLabel, ratio] : correlatedRatios) {
    ASSERT_TRUE(layouts.contains(twoQubitLabel)) << twoQubitLabel;
    bool containsSelectedLabel = false;
    for (const auto& cycle : layouts.at(twoQubitLabel)) {
      for (const auto& [operation, qubits] : cycle) {
        (void)qubits;
        containsSelectedLabel = (containsSelectedLabel || ratios.contains(operation));
      }
    }
    EXPECT_TRUE(containsSelectedLabel) << twoQubitLabel;
    correlatedRatioSum += ratio;
  }
  EXPECT_NEAR(correlatedRatioSum, 1.0, CHANNEL_TEST_EXACT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Stochastic stabilizer noise supports all backends, including normalized Kraus trajectories.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, BackendIntegration) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimStochasticStabilizerBackends");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  const std::string noiseIdentifier = "StochasticStabilizer(2|95070)[CircuitLevel]";
  Noise noise(noiseIdentifier, noiseRange, "ChannelInfidelity(WRST)");
  EXPECT_TRUE(noise.ContainsNonunitaryEffects());
  EXPECT_NO_THROW((void)noise.GetChannel(0)().GetQuestKrausMap(1e-3, 1));

  const CircuitLayout layout = {{{"H", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"StochasticStabilizerBackend", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "StochasticStabilizerBackend"}}}};

  for (const std::string& simulatorIdentifier :
       {std::string("StabilizerState"), std::string("DensityMatrix"), std::string("StateVector")}) {
    Noise backendNoise(noiseIdentifier, noiseRange, "ChannelInfidelity(WRST)");
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, backendNoise, false, false, simulatorIdentifier);
    backendNoise.localization().Initialize(encoding, backendNoise);
    backendNoise.localization().UpdateNoiseParameter(1e-3, 0);
    backendNoise.localization().ConstructNoiseMap(encoding, backendNoise);

    Simulator simulator(simulatorIdentifier, 1, std::mt19937(95070U));
    ASSERT_NO_THROW(simulator().Evolve({layout}, {}, backendNoise));
    EXPECT_NEAR(simulator().PeekPauliExpectation({false, {}}), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE);
    const double expectation = simulator().PeekPauliExpectation({false, {{{0}, 'Z'}}});
    EXPECT_TRUE(std::isfinite(expectation));
    EXPECT_LE(std::abs(expectation), 1.0 + CHANNEL_TEST_MATRIX_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Nonunitary and fixed-ratio channels return a finite strength at zero target infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ZeroTargetInfidelityOptimizationStability) {
  const std::size_t numQubits = 1;
  const double zeroTargetInfidelity = 0.0;

  const double nonunitaryStrength = nonunitary2->GetStrength(zeroTargetInfidelity, numQubits);
  EXPECT_TRUE(std::isfinite(nonunitaryStrength)) << "Nonunitary zero-target strength should be finite";

  const double fixedRatiosStrength = fixedRatios3->GetStrength(zeroTargetInfidelity, numQubits);
  EXPECT_TRUE(std::isfinite(fixedRatiosStrength)) << "NonunitaryWithFixedRatios zero-target strength should be finite";
}

////////////////////////////////////////////////////////////
/// @brief Nonunitary and fixed-ratio normalization reject a count of one.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryNormalizationRejectsSingleOperator) {
  EXPECT_THROW(Nonunitary::NormalizeArgumentFormat("1|0"), std::invalid_argument);
  EXPECT_THROW(NonunitaryWithFixedRatios::NormalizeArgumentFormat("1|0"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Balanced depolarizing Kraus operators stay finite and preserve trace at infidelities 1e-10 and 0.6.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NumericalStability) {
  double smallInfidelity = 1e-10;
  auto smallKraus = balancedDepolarizing->GetKrausOperators(smallInfidelity, 1);
  EXPECT_FALSE(smallKraus.empty()) << "Should handle very small target infidelities";

  for (const auto& op : smallKraus) {
    EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for small target infidelity";
  }

  double largeReachableInfidelity = 0.6;
  auto largeKraus = balancedDepolarizing->GetKrausOperators(largeReachableInfidelity, 1);
  EXPECT_FALSE(largeKraus.empty()) << "Should handle large reachable target infidelities";

  for (const auto& op : largeKraus) {
    EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for large reachable target infidelity";
  }

  Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
  auto smallResult = ApplyChannel(smallKraus, testState);
  auto largeResult = ApplyChannel(largeKraus, testState);

  EXPECT_NEAR(smallResult.trace().real(), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE)
      << "Channel should preserve trace for small strength";
  EXPECT_NEAR(largeResult.trace().real(), 1.0, CHANNEL_TEST_MATRIX_TOLERANCE)
      << "Channel should preserve trace for large strength";
}

////////////////////////////////////////////////////////////
/// @brief Balanced depolarizing rejects a target infidelity above its reachable maximum.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, BalancedDepolarizingRejectsUnreachableTargetInfidelity) {
  EXPECT_THROW(balancedDepolarizing->GetKrausOperators(0.99, 1), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Every concrete channel fixture gives complete single-qubit Kraus operators, a trace-preserving (TP) Pauli
/// transfer matrix (PTM) first row, and a PTM that matches its Kraus operators.
///
/// Uses one moderate target infidelity and the same tolerances for every fixture.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelConstructionValiditySingleQubitAllTypes) {
  const double infidelity = 0.047293847291;
  const std::size_t numQubits = 1;

  const std::vector<std::pair<std::string, ChannelBase*>> cases = {
      {"Depolarizing_balanced_X1Y1Z1", balancedDepolarizing.get()},
      {"Depolarizing_unbalanced_X2Y1Z1", unbalancedDepolarizing.get()},
      {"Depolarizing_X_only", xOnlyDepolarizing.get()},
      {"Depolarizing_Y_only", yOnlyDepolarizing.get()},
      {"Depolarizing_Z_only", zOnlyDepolarizing.get()},
      {"Depolarizing_default", defaultDepolarizing.get()},
      {"AmplitudeDamping", amplitudeDamping.get()},
      {"Unitary_X", xRotation.get()},
      {"Unitary_Y", yRotation.get()},
      {"Unitary_Z", zRotation.get()},
      {"Nonunitary_2_0", nonunitary2.get()},
      {"Nonunitary_5_1", nonunitary5.get()},
      {"NonunitaryWithFixedRatios_3_1", fixedRatios3.get()},
      {"NonunitaryWithFixedRatios_10_0", fixedRatios10.get()},
  };

  for (const auto& [label, ptr] : cases) {
    ExpectValidKrausAndPtmRepresentations(
        *ptr,
        label,
        infidelity,
        numQubits,
        /*krausTol*/ CHANNEL_TEST_ONE_QUBIT_COMPLETENESS_TOLERANCE,
        /*ptmTol*/ CHANNEL_TEST_ONE_QUBIT_FIRST_ROW_TOLERANCE,
        /*matchTol*/ CHANNEL_TEST_MATRIX_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Every concrete channel fixture's two-qubit construction passes the same completeness, first-row and
/// Kraus-agreement checks as its single-qubit construction.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelConstructionValidityTwoQubitsAllTypes) {
  const double infidelity = 0.047293847291;
  const std::size_t numQubits = 2;

  const std::vector<std::pair<std::string, ChannelBase*>> cases = {
      {"Depolarizing_balanced_X1Y1Z1", balancedDepolarizing.get()},
      {"Depolarizing_unbalanced_X2Y1Z1", unbalancedDepolarizing.get()},
      {"Depolarizing_X_only", xOnlyDepolarizing.get()},
      {"Depolarizing_Y_only", yOnlyDepolarizing.get()},
      {"Depolarizing_Z_only", zOnlyDepolarizing.get()},
      {"Depolarizing_default", defaultDepolarizing.get()},
      {"AmplitudeDamping", amplitudeDamping.get()},
      {"Unitary_X", xRotation.get()},
      {"Unitary_Y", yRotation.get()},
      {"Unitary_Z", zRotation.get()},
      {"Nonunitary_2_0", nonunitary2.get()},
      {"Nonunitary_5_1", nonunitary5.get()},
      {"NonunitaryWithFixedRatios_3_1", fixedRatios3.get()},
      {"NonunitaryWithFixedRatios_10_0", fixedRatios10.get()},
  };

  for (const auto& [label, ptr] : cases) {
    ExpectValidKrausAndPtmRepresentations(
        *ptr,
        label,
        infidelity,
        numQubits,
        /*krausTol*/ CHANNEL_TEST_TWO_QUBIT_STRUCTURE_TOLERANCE,
        /*ptmTol*/ CHANNEL_TEST_TWO_QUBIT_STRUCTURE_TOLERANCE,
        /*matchTol*/ CHANNEL_TEST_TWO_QUBIT_MATCH_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief For fixed single-qubit Kraus operators, the Kronecker-extended Pauli transfer matrix (PTM) equals the PTM
/// rebuilt from the tensor-extended Kraus operators.
///
/// If this fails, `ExtendChannel` for PTMs disagrees with tensor products of Kraus operators under
/// `ComputePauliTransferMatrix`.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, TensorExtensionPtmVsKrausPtmDiagnosticTwoQubits) {
  const double dampingStrength = 0.07;
  Eigen::MatrixXcd K0(2, 2);
  Eigen::MatrixXcd K1(2, 2);
  K0 << 1.0, 0.0, 0.0, std::sqrt(1.0 - dampingStrength);
  K1 << 0.0, std::sqrt(dampingStrength), 0.0, 0.0;
  const std::vector<Eigen::MatrixXcd> ampOneQ = {K0, K1};
  const Eigen::MatrixXd ptmAmp1 = ComputePauliTransferMatrix(ampOneQ);
  const Eigen::MatrixXd ptmAmpKron = ExtendChannel(ptmAmp1, 2);
  const std::vector<Eigen::MatrixXcd> ampTwoQ = ExtendChannel(ampOneQ, 2);
  const Eigen::MatrixXd ptmAmpFromKraus = ComputePauliTransferMatrix(ampTwoQ);
  EXPECT_TRUE(ptmAmpKron.isApprox(ptmAmpFromKraus, CHANNEL_TEST_MATRIX_TOLERANCE))
      << "Amplitude damping: ExtendChannel(PTM)^⊗2 should match ComputePauliTransferMatrix(ExtendChannel(Kraus))";

  const double p = 0.08;
  const std::vector<Eigen::MatrixXcd> depOneQ = {
      std::sqrt(1 - p) * I, std::sqrt(p / 3.0) * X, std::sqrt(p / 3.0) * Y, std::sqrt(p / 3.0) * Z};
  const Eigen::MatrixXd ptmDep1 = ComputePauliTransferMatrix(depOneQ);
  const Eigen::MatrixXd ptmDepKron = ExtendChannel(ptmDep1, 2);
  const std::vector<Eigen::MatrixXcd> depTwoQ = ExtendChannel(depOneQ, 2);
  const Eigen::MatrixXd ptmDepFromKraus = ComputePauliTransferMatrix(depTwoQ);
  EXPECT_TRUE(ptmDepKron.isApprox(ptmDepFromKraus, CHANNEL_TEST_MATRIX_TOLERANCE))
      << "Balanced depolarizing tensor check: Kronecker PTM vs Kraus-derived PTM";

  const Eigen::MatrixXcd phaseGate = (-std::complex<double>(0, 1) * Z / 4.0).exp();
  const std::vector<Eigen::MatrixXcd> uniOneQ = {phaseGate};
  const Eigen::MatrixXd ptmUni1 = ComputePauliTransferMatrix(uniOneQ);
  const Eigen::MatrixXd ptmUniKron = ExtendChannel(ptmUni1, 2);
  const std::vector<Eigen::MatrixXcd> uniTwoQ = ExtendChannel(uniOneQ, 2);
  const Eigen::MatrixXd ptmUniFromKraus = ComputePauliTransferMatrix(uniTwoQ);
  EXPECT_TRUE(ptmUniKron.isApprox(ptmUniFromKraus, CHANNEL_TEST_MATRIX_TOLERANCE))
      << "Unitary tensor check: Kronecker PTM vs Kraus-derived PTM";
}

////////////////////////////////////////////////////////////
/// @brief Average-infidelity (AVG) calibration resolves the inner channel before Pauli twirling, so the twirled
/// channel reaches the requested average infidelity, and the resolution is repeatable.
////////////////////////////////////////////////////////////
TEST(ChannelConfiguration, TwirledChannelPreservesRequestedAverageMetric) {
  RESOURCES_PATH /= "TwirledChannelPreservesRequestedAverageMetric";
  for (const std::string identifier : {"AmplitudeDamping", "PauliTwirling(AmplitudeDamping)"}) {
    SCOPED_TRACE(identifier);
    Channel channel(identifier, {0.001, 0.1, 4});
    for (const double requested : {0.01, 0.05}) {
      for (std::size_t qubits : {1U, 2U}) {
        const double resolved = channel().ResolveChannelInfidelity(requested, qubits, "ChannelInfidelity(AVG)");
        const double actual = CalculateAverageChannelInfidelity(channel().GetKrausOperators(resolved, qubits));
        std::cout << identifier << " requested AVG=" << requested << " resolved=" << resolved
                  << " actual AVG=" << actual << '\n';
        EXPECT_NEAR(actual, requested, requested * CHANNEL_TEST_TWIRLED_AVERAGE_RELATIVE_TOLERANCE);
        Channel warm(identifier, {0.001, 0.1, 4});
        EXPECT_NEAR(
            warm().ResolveChannelInfidelity(requested, qubits, "ChannelInfidelity(AVG)"),
            resolved,
            CHANNEL_TEST_EXACT_TOLERANCE);
        EXPECT_DOUBLE_EQ(warm().ResolveChannelInfidelity(requested, qubits, "ChannelInfidelity(WRST)"), requested);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Damping rates written in scientific notation keep their value through normalization.
////////////////////////////////////////////////////////////
TEST(ChannelConfiguration, DampingScientificNotationPreservesValue) {
  for (const std::string input : {"1.2e-10", "1.2e-20", "1.23456789"}) {
    const auto normalized = AmplitudeDamping::NormalizeArgumentFormat(input);
    std::cout << "damping input=" << input << " normalized=" << normalized << '\n';
    EXPECT_NEAR(std::stod(normalized), std::stod(input), std::stod(input) * CHANNEL_TEST_EXACT_TOLERANCE);
  }
  const auto normalizedRates = AmplitudeDamping::NormalizeArgumentFormat("1|1.2e-10|0|0|0");
  std::cout << "rates=" << normalizedRates << '\n';
  EXPECT_EQ(normalizedRates, "1|1.2e-10|0|0|0");
}

////////////////////////////////////////////////////////////
/// @brief A small damping rate keeps its physical transition probability in the generated Kraus operators.
////////////////////////////////////////////////////////////
TEST(ChannelConfiguration, DampingScientificNotationChangesPhysicalMap) {
  RESOURCES_PATH /= "DampingScientificNotationChangesPhysicalMap";
  Channel channel("AmplitudeDamping(1.2e-10)", {0.001, 0.1, 2});
  const auto kraus = channel().GenerateKrausOperators(0.1, 2);
  Eigen::MatrixXcd rho = Eigen::MatrixXcd::Zero(4, 4);
  rho(1, 1) = 1;
  Eigen::MatrixXcd output = Eigen::MatrixXcd::Zero(4, 4);
  for (const auto& k : kraus) {
    output += k * rho * k.adjoint();
  }
  std::cout << "damping canonical=" << channel().GetChannelIdentifier() << " |01> decay=" << output(0, 0) << '\n';
  EXPECT_NEAR(output(0, 0).real(), 1.2e-11, CHANNEL_TEST_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief A variant clear removes that variant's wrapper caches and a base clear removes sibling caches, unrelated
/// indices keep theirs, and every cleared channel regenerates the same Pauli transfer matrices from its identifier.
////////////////////////////////////////////////////////////
TEST(ChannelConfiguration, ChannelDataClearingRespectsFamilyAndVariantScope) {
  for (const std::string family : {"Nonunitary", "NonunitaryWithFixedRatios"}) {
    TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / (family + "DataClear"));
    const std::tuple<double, double, std::size_t> range{0.001, 0.05, 3};
    const std::string base = family + "(2|71991)";
    const std::string variant = family + "(2|71991|2|1|4)";
    Channel original(base, range);
    Channel sibling(variant, range);
    Channel unrelated(family + "(2|71992)", range);
    const auto unrelatedDirectory = GetChannelDir() / unrelated().GetChannelIdentifier(true);
    const auto oldPtm = ComputePauliTransferMatrix(original().GetKrausOperators(0.02, 1));
    const auto oldVariantPtm = ComputePauliTransferMatrix(sibling().GetKrausOperators(0.02, 2));
    const auto wrapperPath = GetChannelDir() / SanitizeFilenameToken("PauliTwirling(" + variant + ")");
    std::filesystem::create_directories(wrapperPath);
    std::ofstream(wrapperPath / "stale-marker") << "stale";
    const auto previous = CLEAR_DATA_TARGETS;
    CLEAR_DATA_TARGETS = {variant};
    EXPECT_NO_THROW({
      Channel cleared(variant, range);
      EXPECT_LT(
          (ComputePauliTransferMatrix(cleared().GetKrausOperators(0.02, 2)) - oldVariantPtm).norm(),
          CHANNEL_TEST_MATRIX_TOLERANCE);
      const double strength = cleared().ComputeChannelStrengthAtTargetInfidelity(0.02, 2);
      EXPECT_LT(
          (ComputePauliTransferMatrix(cleared().GetKrausOperators(0.02, 2)) -
           ComputePauliTransferMatrix(cleared().GenerateKrausOperators(strength, 2)))
              .norm(),
          CHANNEL_TEST_SOLVER_TOLERANCE);
    });
    CLEAR_DATA_TARGETS = previous;
    EXPECT_FALSE(std::filesystem::exists(wrapperPath / "stale-marker"));
    Channel reloaded(base, range);
    EXPECT_LT(
        (ComputePauliTransferMatrix(reloaded().GetKrausOperators(0.02, 1)) - oldPtm).norm(),
        CHANNEL_TEST_MATRIX_TOLERANCE);
    const std::string resetBase = family + "(2|71993)";
    const std::string resetVariant = family + "(2|71993|2|1|4)";
    Channel resetOriginal(resetBase, range);
    Channel resetSibling(resetVariant, range);
    const auto resetPtm = ComputePauliTransferMatrix(resetOriginal().GetKrausOperators(0.02, 1));
    const auto siblingPath = GetChannelDir() / resetSibling().GetChannelIdentifier(true);
    std::filesystem::create_directories(siblingPath);
    std::ofstream(siblingPath / "stale-marker") << "stale";
    CLEAR_DATA_TARGETS = {resetBase};
    EXPECT_NO_THROW({
      Channel cleared(resetBase, range);
      EXPECT_LT(
          (ComputePauliTransferMatrix(cleared().GetKrausOperators(0.02, 1)) - resetPtm).norm(),
          CHANNEL_TEST_MATRIX_TOLERANCE);
    });
    EXPECT_NO_THROW({ Channel another(resetBase, range); });
    CLEAR_DATA_TARGETS = previous;
    EXPECT_TRUE(std::filesystem::exists(unrelatedDirectory));
    EXPECT_FALSE(std::filesystem::exists(siblingPath / "stale-marker"));
    Channel fresh(resetVariant, range);
    const double strength = fresh().ComputeChannelStrengthAtTargetInfidelity(0.02, 1);
    EXPECT_LT(
        (ComputePauliTransferMatrix(fresh().GetKrausOperators(0.02, 1)) -
         ComputePauliTransferMatrix(fresh().GenerateKrausOperators(strength, 1)))
            .norm(),
        CHANNEL_TEST_SOLVER_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief A Kraus file cut inside its last matrix and a half-length PTM (Pauli transfer matrix) file are
/// recomputed to the original operators and matrix rather than returned, and each file is restored to full size.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, TruncatedKrausAndPtmFilesAreRecomputed) {
  TestChannelImplementationsScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_truncated_payloads");
  constexpr double infidelity = 0.01;
  const std::string fileName = "1q_" + std::to_string(QuantizeDouble(infidelity)) + ".bin";
  TestChannelImplementationsChannelCacheProbe writer;
  const auto expectedKraus = writer.GetKrausOperators(infidelity, 1);
  const Eigen::MatrixXd expectedPtm = writer.GetPauliTransferMatrix(infidelity, 1);
  ASSERT_GT(expectedKraus.size(), 1U);
  const auto directory = GetChannelDir() / writer.GetChannelIdentifier(true);
  const auto krausPath = directory / "Kraus" / fileName;
  const auto ptmPath = directory / "PTM" / fileName;
  const auto krausSize = std::filesystem::file_size(krausPath);
  const auto ptmSize = std::filesystem::file_size(ptmPath);
  std::filesystem::resize_file(krausPath, krausSize - sizeof(double));
  std::filesystem::resize_file(ptmPath, ptmSize / 2);

  TestChannelImplementationsChannelCacheProbe reader;
  using Index = TestChannelImplementationsChannelCacheProbe::CacheIndex;
  ASSERT_TRUE(reader.HasCachedIndex(Index::KRAUS, 1, QuantizeDouble(infidelity)));
  ASSERT_TRUE(reader.HasCachedIndex(Index::PTM, 1, QuantizeDouble(infidelity)));
  const auto recomputedKraus = reader.GetKrausOperators(infidelity, 1);
  ASSERT_EQ(recomputedKraus.size(), expectedKraus.size());
  for (std::size_t index = 0; index < expectedKraus.size(); ++index) {
    EXPECT_TRUE(recomputedKraus[index].isApprox(expectedKraus[index], CHANNEL_TEST_EXACT_TOLERANCE)) << index;
  }
  EXPECT_TRUE(reader.GetPauliTransferMatrix(infidelity, 1).isApprox(expectedPtm, CHANNEL_TEST_EXACT_TOLERANCE));
  EXPECT_EQ(std::filesystem::file_size(krausPath), krausSize);
  EXPECT_EQ(std::filesystem::file_size(ptmPath), ptmSize);
}

////////////////////////////////////////////////////////////
/// @brief Lists every generated channel family, with a two-qubit weight variant for the families whose two-qubit
/// definition is generated separately.
///
/// @param index Index shared by every returned identifier.
/// @return Pairs of a canonical channel identifier built from @p index and the base identifier it shares its
///         definition with.
////////////////////////////////////////////////////////////
static std::vector<std::pair<std::string, std::string>> TestChannelImplementationsGeneratedChannels(
    const std::string& index) {
  const std::string nonunitary = "Nonunitary(2|" + index + ")";
  const std::string unitary = "Unitary(" + index + ")";
  const std::string fixedRatios = "NonunitaryWithFixedRatios(2|" + index + ")";
  const std::string stabilizer = "StochasticStabilizer(2|" + index + ")";
  const std::string unitaryKraus = "NonunitaryWithUnitaryKraus(2|" + index + ")";
  const std::string dilutedUnitaryKraus = "NonunitaryWithDilutedUnitaryKraus(2|" + index + ")";
  return {
      {nonunitary, nonunitary},
      {"Nonunitary(2|" + index + "|2|1|5)", nonunitary},
      {unitary, unitary},
      {fixedRatios, fixedRatios},
      {"NonunitaryWithFixedRatios(2|" + index + "|2|1|5)", fixedRatios},
      {stabilizer, stabilizer},
      {"StochasticStabilizer(2|" + index + "|2|1|5)", stabilizer},
      {unitaryKraus, unitaryKraus},
      {dilutedUnitaryKraus, dilutedUnitaryKraus}};
}

////////////////////////////////////////////////////////////
/// @brief Builds a channel's one- and two-qubit Kraus operators at fixed strengths.
///
/// Strengths are well inside every family's physical range, so the operators describe the generated definition
/// directly without strength calibration.
///
/// @param channel Channel to evaluate.
/// @return One-qubit operators followed by two-qubit operators.
////////////////////////////////////////////////////////////
static std::vector<Eigen::MatrixXcd> TestChannelImplementationsDefinitionKraus(const ChannelBase& channel) {
  constexpr double probeStrength = 0.01;
  auto kraus = channel.GenerateKrausOperators(probeStrength, 1);
  const auto twoQubitKraus = channel.GenerateKrausOperators(probeStrength, 2);
  kraus.insert(kraus.end(), twoQubitKraus.begin(), twoQubitKraus.end());
  return kraus;
}

////////////////////////////////////////////////////////////
/// @brief Two constructions of the same identifier give identical Kraus operators for every generated family,
/// including two-qubit weight variants, and so do constructions after `ClearData` removes the family's caches.
////////////////////////////////////////////////////////////
TEST(ChannelDefinitionTest, SameIdentifierGivesIdenticalChannel) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimChannelDefinitions");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  for (const auto& [identifier, baseIdentifier] : TestChannelImplementationsGeneratedChannels("97101")) {
    SCOPED_TRACE(identifier);
    const auto first = TestChannelImplementationsDefinitionKraus(Channel(identifier, noiseRange)());
    const auto second = TestChannelImplementationsDefinitionKraus(Channel(identifier, noiseRange)());
    ASSERT_EQ(first.size(), second.size());
    for (std::size_t index = 0; index < first.size(); ++index) {
      EXPECT_EQ((first[index] - second[index]).norm(), 0.0) << index;
    }

    const auto priorClearDataTargets = CLEAR_DATA_TARGETS;
    CLEAR_DATA_TARGETS = {baseIdentifier};
    std::vector<Eigen::MatrixXcd> afterClear;
    EXPECT_NO_THROW(afterClear = TestChannelImplementationsDefinitionKraus(Channel(identifier, noiseRange)()));
    CLEAR_DATA_TARGETS = priorClearDataTargets;
    ASSERT_EQ(afterClear.size(), first.size());
    for (std::size_t index = 0; index < first.size(); ++index) {
      EXPECT_EQ((afterClear[index] - first[index]).norm(), 0.0) << index;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Identifiers that differ only in their index give channels with different Kraus operators for every
/// generated family.
////////////////////////////////////////////////////////////
TEST(ChannelDefinitionTest, DifferentIndicesGiveDifferentChannels) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimChannelDefinitionIndices");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const auto firstIdentifiers = TestChannelImplementationsGeneratedChannels("97111");
  const auto secondIdentifiers = TestChannelImplementationsGeneratedChannels("97112");
  for (std::size_t family = 0; family < firstIdentifiers.size(); ++family) {
    const std::string& firstIdentifier = firstIdentifiers[family].first;
    const std::string& secondIdentifier = secondIdentifiers[family].first;
    SCOPED_TRACE(firstIdentifier + " and " + secondIdentifier);
    const auto first = TestChannelImplementationsDefinitionKraus(Channel(firstIdentifier, noiseRange)());
    const auto second = TestChannelImplementationsDefinitionKraus(Channel(secondIdentifier, noiseRange)());
    double largestDifference = ((first.size() == second.size()) ? 0.0 : 1.0);
    for (std::size_t index = 0; index < std::min(first.size(), second.size()); ++index) {
      if (first[index].rows() == second[index].rows()) {
        largestDifference = std::max(largestDifference, (first[index] - second[index]).norm());
      }
    }
    EXPECT_GT(largestDifference, CHANNEL_TEST_DISTINCT_DEFINITION_THRESHOLD);
  }
}

////////////////////////////////////////////////////////////
/// @brief Constructing every generated family and using its two-qubit definition writes, anywhere under the resource
/// root, only channel folders holding the regenerable index files and payload folders, and at least one channel
/// folder for each generated identifier.
////////////////////////////////////////////////////////////
TEST(ChannelDefinitionTest, WritesOnlyRegenerableChannelCaches) {
  TestChannelImplementationsScopedResourcesPath scopedResources(
      GetTestScratchPath() / "FaultSimChannelDefinitionFiles");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const auto generatedChannels = TestChannelImplementationsGeneratedChannels("97121");
  for (const auto& [identifier, baseIdentifier] : generatedChannels) {
    (void)baseIdentifier;
    Channel channel(identifier, noiseRange);
    (void)TestChannelImplementationsDefinitionKraus(channel());
    (void)channel().GetKrausOperators(1e-3, 2);
  }
  const std::set<std::string> cacheFiles = {
      "kraus_cache.bin",
      "ptm_cache.bin",
      "quasi_dist_cache.bin",
      "sampling_dist_cache.bin",
      "channel_strength_cache.bin"};
  const std::set<std::string> cacheFolders = {
      "Kraus",
      "PTM",
      "QuasiDistributions",
      "ApproximateQuasiDistributions",
      "SamplingDistributions",
      "ApproximateSamplingDistributions",
      "StableDistributionRegions",
      "PhysicalMetrics"};
  const std::filesystem::path channelDirectory = GetChannelDir().lexically_normal();
  const std::filesystem::path resourcesRoot = RESOURCES_PATH.lexically_normal();
  const auto IsChannelDirectoryOrAncestor = [&](const std::filesystem::path& path) {
    const std::filesystem::path relative = channelDirectory.lexically_relative(path);
    return (!relative.empty() && *relative.begin() != "..");
  };
  std::size_t channelFolderCount = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(resourcesRoot)) {
    const std::filesystem::path path = entry.path().lexically_normal();
    if (entry.is_directory() && IsChannelDirectoryOrAncestor(path)) {
      continue;
    }
    // Below the channel directory come the channel folder, then an index file or payload folder, then payload files.
    const std::filesystem::path relative = path.lexically_relative(channelDirectory);
    ASSERT_FALSE(relative.empty() || *relative.begin() == "..") << "Written outside the channel directory: " << path;
    const std::vector<std::filesystem::path> parts(relative.begin(), relative.end());
    if (parts.size() == 1) {
      EXPECT_TRUE(entry.is_directory()) << path;
      ++channelFolderCount;
    } else if (parts.size() == 2) {
      const std::string name = parts[1].string();
      EXPECT_TRUE(entry.is_directory() ? cacheFolders.contains(name) : cacheFiles.contains(name)) << path;
    } else {
      EXPECT_TRUE(cacheFolders.contains(parts[1].string())) << path;
      EXPECT_TRUE(entry.is_directory() || path.extension() == ".bin") << path;
    }
  }
  EXPECT_GE(channelFolderCount, generatedChannels.size());
}

////////////////////////////////////////////////////////////
/// @brief Largest allowed difference from a pinned transfer-matrix value.
///
/// Platforms differ only in last-digit rounding after the portable draws, about 1e-15 here, while a different
/// accepted candidate definition changes these values by about the probe strength, 1e-2.
////////////////////////////////////////////////////////////
static constexpr double CHANNEL_DEFINITION_PIN_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @struct TestChannelImplementationsPinnedDefinition
/// @brief Pinned transfer-matrix values of one generated channel at the probe strength.
////////////////////////////////////////////////////////////
struct TestChannelImplementationsPinnedDefinition {
    ////////////////////////////////////////////////////////////
    /// @brief Canonical channel identifier.
    ////////////////////////////////////////////////////////////
    std::string identifier;

    ////////////////////////////////////////////////////////////
    /// @brief One-qubit Pauli transfer matrix (PTM) entries in row-major order.
    ////////////////////////////////////////////////////////////
    std::array<double, 16> oneQubitTransferMatrix;

    ////////////////////////////////////////////////////////////
    /// @brief Squared norm of each row of the two-qubit Pauli transfer matrix.
    ////////////////////////////////////////////////////////////
    std::array<double, 16> twoQubitRowSquaredNorms;
};

////////////////////////////////////////////////////////////
/// @brief Every generated channel family, including two-qubit weight variants, gives its pinned one- and two-qubit
/// Pauli transfer matrix (PTM) values, so every platform generates the same channel from the same identifier.
///
/// The PTM does not depend on which Kraus representation a platform's linear algebra returns, and a platform that
/// accepted a different candidate definition would miss the pins by far more than CHANNEL_DEFINITION_PIN_TOLERANCE.
////////////////////////////////////////////////////////////
TEST(ChannelDefinitionTest, GeneratedChannelsMatchPinnedValues) {
  TestChannelImplementationsScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimChannelPins");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  constexpr double probeStrength = 0.01;
  const std::vector<TestChannelImplementationsPinnedDefinition> pinnedDefinitions = {
      {"Nonunitary(2|97131)",
       {0x1.0000000000002p+0,
        0x1.2p-61,
        0x1.95p-54,
        0x0p+0,
        0x1.7c8dc2a44ab9p-10,
        0x1.fd5c24d099fe2p-1,
        -0x1.1300ef86c7c2ep-11,
        -0x1.b81907e7b8f4ap-13,
        0x1.47349199bd298p-10,
        0x1.dea627b5897p-12,
        0x1.fd8f9d0295b4ep-1,
        -0x1.323febed263e1p-10,
        0x1.ba665ea028cp-12,
        -0x1.ea0355c2b7026p-13,
        -0x1.825a90d428871p-10,
        0x1.ffb3d7eb12b44p-1},
       {0x1.ffffffffffff6p-1,
        0x1.f6e4a37d095ebp-1,
        0x1.f59ef57d81ae5p-1,
        0x1.fb11c38819113p-1,
        0x1.f6dd42eb676a1p-1,
        0x1.f24193e384f35p-1,
        0x1.f03d31b6d2e05p-1,
        0x1.f55a391b09f2bp-1,
        0x1.f6828654ac5ffp-1,
        0x1.f15ba983c8769p-1,
        0x1.f486ec3cc5264p-1,
        0x1.f75e0184b5739p-1,
        0x1.fae086221029cp-1,
        0x1.f4dc840a4f21cp-1,
        0x1.f60aba5a0b7f2p-1,
        0x1.fb9bb8b47c065p-1}},
      {"Nonunitary(2|97131|2|1|5)",
       {0x1.0000000000002p+0,
        0x1.2p-61,
        0x1.95p-54,
        0x0p+0,
        0x1.7c8dc2a44ab9p-10,
        0x1.fd5c24d099fe2p-1,
        -0x1.1300ef86c7c2ep-11,
        -0x1.b81907e7b8f4ap-13,
        0x1.47349199bd298p-10,
        0x1.dea627b5897p-12,
        0x1.fd8f9d0295b4ep-1,
        -0x1.323febed263e1p-10,
        0x1.ba665ea028cp-12,
        -0x1.ea0355c2b7026p-13,
        -0x1.825a90d428871p-10,
        0x1.ffb3d7eb12b44p-1},
       {0x1.000000000000cp+0,
        0x1.f902868d6a1bcp-1,
        0x1.f7f4b9482f18bp-1,
        0x1.fa1ac6f8f13e7p-1,
        0x1.f393f33db8396p-1,
        0x1.f35049733fb4p-1,
        0x1.f2e644770433ep-1,
        0x1.f61c5dae2c89p-1,
        0x1.f62dcd38efd2fp-1,
        0x1.f581d1479d0dfp-1,
        0x1.f32628fb945dep-1,
        0x1.f527d930c8c58p-1,
        0x1.f7916f60d5406p-1,
        0x1.f55fcdcab2c1p-1,
        0x1.f6a12e0ea9045p-1,
        0x1.f5b927e00bd54p-1}},
      {"Unitary(97131)",
       {0x1.0000000000001p+0,
        0x1p-65,
        -0x1p-61,
        -0x1p-52,
        -0x1p-64,
        0x1.fffac79786dbcp-1,
        0x1.245172724b68ep-7,
        0x1.1b8b311e9c0dcp-12,
        0x1p-61,
        -0x1.2446746dc3786p-7,
        0x1.fff973b55fe32p-1,
        -0x1.27ab801107c1ep-8,
        -0x1p-52,
        -0x1.45bb46bc4fd16p-12,
        0x1.278005378f6acp-8,
        0x1.fffea948cc36cp-1},
       {0x1.ffffffffffffep-1,
        0x1p+0,
        0x1p+0,
        0x1p+0,
        0x1p+0,
        0x1.ffffffffffffbp-1,
        0x1p+0,
        0x1.0000000000001p+0,
        0x1p+0,
        0x1p+0,
        0x1.fffffffffffffp-1,
        0x1.0000000000001p+0,
        0x1p+0,
        0x1p+0,
        0x1.0000000000001p+0,
        0x1.ffffffffffffcp-1}},
      {"NonunitaryWithFixedRatios(2|97131)",
       {0x1.0000000000002p+0,
        -0x1.3368p-51,
        -0x1.d6p-54,
        0x1.cp-51,
        -0x1.761a67c7a44ecp-54,
        0x1.fae147ae147b5p-1,
        0x1.4d1ac09ba00a1p-59,
        0x1.223ad86192d34p-11,
        -0x1.59d1c200fa748p-7,
        0x1.e29cd4c4b51bcp-60,
        0x1.fa98b8f7fc169p-1,
        -0x1.0bap-59,
        0x1.2p-50,
        -0x1.223ad86191ceep-11,
        -0x1.ep-58,
        0x1.fae147ae147b4p-1},
       {0x1.0000000000006p+0,
        0x1.f90228946da63p-1,
        0x1.f8d89b43c75e1p-1,
        0x1.f90228946da65p-1,
        0x1.fcc7e0309b218p-1,
        0x1.f5cfb0840111fp-1,
        0x1.f5a64a3158f7fp-1,
        0x1.f5cfb0840111fp-1,
        0x1.fc690f239b34ap-1,
        0x1.f5718924b330ap-1,
        0x1.f5482763f3877p-1,
        0x1.f5718924b3308p-1,
        0x1.fcc7e0309b218p-1,
        0x1.f5cfb0840111dp-1,
        0x1.f5a64a3158f7dp-1,
        0x1.f5cfb0840111dp-1}},
      {"NonunitaryWithFixedRatios(2|97131|2|1|5)",
       {0x1.0000000000002p+0,
        -0x1.3368p-51,
        -0x1.d6p-54,
        0x1.cp-51,
        -0x1.761a67c7a44ecp-54,
        0x1.fae147ae147b5p-1,
        0x1.4d1ac09ba00a1p-59,
        0x1.223ad86192d34p-11,
        -0x1.59d1c200fa748p-7,
        0x1.e29cd4c4b51bcp-60,
        0x1.fa98b8f7fc169p-1,
        -0x1.0bap-59,
        0x1.2p-50,
        -0x1.223ad86191ceep-11,
        -0x1.ep-58,
        0x1.fae147ae147b4p-1},
       {0x1.000000000000cp+0,
        0x1.f7ff4ae1ff742p-1,
        0x1.f7f581d3490f9p-1,
        0x1.f7ff4ae1ff742p-1,
        0x1.fdcbf9c991eb6p-1,
        0x1.f5cfb2d6191bfp-1,
        0x1.f5c5f3c80b2c8p-1,
        0x1.f5cfb2d6191bep-1,
        0x1.fd4e2fa306d1cp-1,
        0x1.f552e7b9a7b67p-1,
        0x1.f5492aeb6a2eap-1,
        0x1.f552e7b9a7b65p-1,
        0x1.fdcbf9c991eb4p-1,
        0x1.f5cfb2d6191bfp-1,
        0x1.f5c5f3c80b2cap-1,
        0x1.f5cfb2d6191cp-1}},
      {"StochasticStabilizer(2|97131)",
       {0x1.ffffffffffffcp-1,
        -0x1.68p-52,
        0x0p+0,
        0x1.cp-52,
        0x1.d6071bff75b8p-56,
        0x1.fb631d64b4fe4p-1,
        0x0p+0,
        0x1.2738a6d2c0633p-7,
        0x0p+0,
        0x0p+0,
        0x1.fefc5492bef8ap-1,
        0x0p+0,
        0x1.4p-52,
        -0x1.2738a6d2c0575p-7,
        0x0p+0,
        0x1.fa5f71f773f72p-1},
       {0x1.0000000000008p+0,
        0x1.fc98d6e543dd6p-1,
        0x1.fefc7927ca584p-1,
        0x1.fbec5c4ce96fdp-1,
        0x1.f98cef71e5d74p-1,
        0x1.f6d6c7849a246p-1,
        0x1.f8e0f9f0a892dp-1,
        0x1.f5d5979467b55p-1,
        0x1.fefc7927ca584p-1,
        0x1.fbec5c4ce96fcp-1,
        0x1.fea600a110d2dp-1,
        0x1.fb3ffef8981a9p-1,
        0x1.f8e0f9f0a892dp-1,
        0x1.f5d5979467b59p-1,
        0x1.f83521b37466dp-1,
        0x1.f57fe6b059edfp-1}},
      {"StochasticStabilizer(2|97131|2|1|5)",
       {0x1.ffffffffffffcp-1,
        -0x1.68p-52,
        0x0p+0,
        0x1.cp-52,
        0x1.d6071bff75b8p-56,
        0x1.fb631d64b4fe4p-1,
        0x0p+0,
        0x1.2738a6d2c0633p-7,
        0x0p+0,
        0x0p+0,
        0x1.fefc5492bef8ap-1,
        0x0p+0,
        0x1.4p-52,
        -0x1.2738a6d2c0575p-7,
        0x0p+0,
        0x1.fa5f71f773f72p-1},
       {0x1.0000000000002p+0,
        0x1.fed91c7614808p-1,
        0x1.f30795044aaaap-1,
        0x1.f1e474e6e84d9p-1,
        0x1.f7fdbdf88023ep-1,
        0x1.f6d92e38e769ap-1,
        0x1.f674f2b748cb2p-1,
        0x1.f550d34330abap-1,
        0x1.ff7e3284820b8p-1,
        0x1.fe57746916bf6p-1,
        0x1.f2876f3c9e134p-1,
        0x1.f164748dbbe9cp-1,
        0x1.f77cf68283984p-1,
        0x1.f6588c316b11dp-1,
        0x1.f5f45ca41b98fp-1,
        0x1.f4d0629e83ad1p-1}},
      {"NonunitaryWithUnitaryKraus(2|97131)",
       {0x1.0000000000001p+0,
        0x0p+0,
        0x0p+0,
        0x0p+0,
        0x0p+0,
        0x1.fff98422aae36p-1,
        0x1.6ffbd5cb65ecp-13,
        -0x1.328f4ecd45984p-11,
        0x0p+0,
        -0x1.7361d434a704p-13,
        0x1.fff9c405859cep-1,
        -0x1.d9c92bad720d8p-11,
        0x0p+0,
        0x1.351894048a084p-11,
        0x1.cf05f20197c0cp-11,
        0x1.ffff9c6d82753p-1},
       {0x1p+0,
        0x1.ffffccb650fddp-1,
        0x1.ffffbf5ab8f98p-1,
        0x1.ffffd8363cb9p-1,
        0x1.ffffccb650fddp-1,
        0x1.ffffcb6c01967p-1,
        0x1.ffffdb78353cbp-1,
        0x1.fffff0ac18cep-1,
        0x1.ffffbf5ab8f98p-1,
        0x1.ffffdb78353ccp-1,
        0x1.ffffe9c25b2bap-1,
        0x1.ffffdfb1aab8ep-1,
        0x1.ffffd8363cb91p-1,
        0x1.fffff0ac18cep-1,
        0x1.ffffdfb1aab8ep-1,
        0x1.ffffbbb25880bp-1}},
      {"NonunitaryWithDilutedUnitaryKraus(2|97131)",
       {0x1p+0,
        0x0p+0,
        0x0p+0,
        0x0p+0,
        0x0p+0,
        0x1.fb2d33698a1fbp-1,
        0x1.fb23c28cdfb65p-8,
        0x1.d7c53a31e81a3p-9,
        0x0p+0,
        -0x1.0614337644ce6p-7,
        0x1.fc6e6637ec2ecp-1,
        -0x1.1c9a002c1022cp-8,
        0x0p+0,
        -0x1.7e8fa1d503154p-8,
        -0x1.2ae013aef7b36p-9,
        0x1.fe26f5bab2a75p-1},
       {0x1p+0,
        0x1.f66fcc6ab1de1p-1,
        0x1.f8ebc57e36958p-1,
        0x1.fc5414d830325p-1,
        0x1.f66fcc6ab1de1p-1,
        0x1.feed3fe1d53adp-1,
        0x1.fc71082ae0b21p-1,
        0x1.f9e07b2c97abap-1,
        0x1.f8ebc57e36958p-1,
        0x1.fc71082ae0b21p-1,
        0x1.fd28e42553d54p-1,
        0x1.f9275164f2014p-1,
        0x1.fc5414d830326p-1,
        0x1.f9e07b2c97abbp-1,
        0x1.f9275164f2015p-1,
        0x1.fc50f25d6ea6ep-1}}};
  const auto generated = TestChannelImplementationsGeneratedChannels("97131");
  ASSERT_EQ(generated.size(), pinnedDefinitions.size());
  for (std::size_t family = 0; family < pinnedDefinitions.size(); ++family) {
    const TestChannelImplementationsPinnedDefinition& pinned = pinnedDefinitions[family];
    ASSERT_EQ(generated[family].first, pinned.identifier);
    SCOPED_TRACE(pinned.identifier);
    Channel channel(pinned.identifier, noiseRange);
    const Eigen::MatrixXd oneQubit = ComputePauliTransferMatrix(channel().GenerateKrausOperators(probeStrength, 1));
    const Eigen::MatrixXd twoQubit = ComputePauliTransferMatrix(channel().GenerateKrausOperators(probeStrength, 2));
    ASSERT_EQ(oneQubit.size(), 16);
    ASSERT_EQ(twoQubit.rows(), 16);
    for (Eigen::Index entry = 0; entry < 16; ++entry) {
      EXPECT_NEAR(
          oneQubit(entry / 4, entry % 4), pinned.oneQubitTransferMatrix[entry], CHANNEL_DEFINITION_PIN_TOLERANCE)
          << "one-qubit entry " << entry;
      EXPECT_NEAR(
          twoQubit.row(entry).squaredNorm(), pinned.twoQubitRowSquaredNorms[entry], CHANNEL_DEFINITION_PIN_TOLERANCE)
          << "two-qubit row " << entry;
    }
  }
}
